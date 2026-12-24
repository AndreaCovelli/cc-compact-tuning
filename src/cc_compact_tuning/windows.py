"""Rebuild the 5-hour windows that ended in a usage-limit hit.

A window that hit the limit spans reset - 5h .. hit. Accounts are switched with /login (or
outside Claude Code transcripts via claude-account), and each account has its own windows, so a
window only counts requests after the last /login before the hit. When the status line's
rate-limit log shows multiple accounts active during a window, requests and compactions are
attributed by (session, timestamp) to the hitting (5h reset, 7d reset) account; single-account
windows keep all requests in the time span so unlogged headless (`claude -p`) runs are preserved.

A window is flagged when the transcripts cannot explain when it started (its account was used more
than 10 minutes before the first logged request), when two unattributed windows overlap, when a
multi-account window has too many unattributed tokens (>5%), when a large share of a model with a
factor of its own (Fable, Opus 5.6 or Sonnet 5.6) appears in fewer than MIN_FABLE_WINDOWS clean
windows, or when its account is on another plan than REFERENCE_PLAN (plans have different budgets,
and `fit` fits one).

Tokens used during a promotion (`pricing.PROMOTIONS`) are scaled to what counted toward the limit.

A 7d account's plan is the one most of its log lines carry (the status line logs the plan of the
latest login, which sessions started before a switch don't use), overridden by the user's plan map
(`plans.json` in the data directory, {7d reset: plan}) for lines logged before the plan column.
Accounts with neither are taken to be on REFERENCE_PLAN.
"""

import collections
import itertools
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .pricing import API_W, CATS, MODELS, OPUS_56, ROW_MODELS, SONNET_56, local, model_factor, promotion, row
from .store import Store

LENGTH = 5 * 3600  # a 5-hour window
WEEK = 7 * 86400
# A rate-limit log line: (t, session8, model, pct5, reset5, pct7, acct7), pct7 NaN when not logged.
# Lines logged since the plan column have an eighth field, the plan; `account_plans` reads it.
Row = tuple[float, str, str, float, int, float, str]
REFERENCE_PLAN = "pro/default_claude_ai"  # subscriptionType/rateLimitTier; budgets are relative to it
SLACK = 600
# A window with at least this share of Fable (at API prices) identifies its factor, once there are
# MIN_FABLE_WINDOWS of them. The same thresholds hold for the 5.6 models.
FABLE_SHARE = 0.1
MIN_FABLE_WINDOWS = 3
FACTOR_ROWS = {2: "Fable", OPUS_56: "Opus 5.6", SONNET_56: "Sonnet 5.6"}  # token rows guarded that way
UNATTR_SHARE_LIMIT = 0.05
JUMP_MIN_DP = 8.0  # a log jump at least this many points ...
JUMP_MIN_API_PER_PP = 25e3  # ... with fewer API-weighted tokens per point is external usage


def log_fields(line: str) -> list[str]:
    """Columns of a rate-limit log line. A power cut can leave NULs (and a partial line before
    them) where unflushed lines were, and the next line is appended after them, so only the text
    after the last NUL is a line."""
    return line.rstrip("\n").rpartition("\0")[2].split("\t")


def parse_rate_log(lines: Iterable[str]) -> list[Row]:
    """Parse rate-limit TSV lines into sorted rows; lines without pct5, reset5 or acct7 are dropped."""
    rows = []
    for line in lines:
        p = log_fields(line)
        if len(p) < 7 or p[0] == "time" or not p[3] or not p[4] or not p[6]:
            continue
        try:
            pct7 = float(p[5]) if p[5] else float("nan")
            rows.append((float(p[0]), p[1], p[2], float(p[3]), int(float(p[4])), pct7, p[6]))
        except ValueError:
            continue
    return sorted(rows)


def load_plans(path: Path) -> dict[str, str]:
    """The user's plan map {7d reset: plan} from `path`, or {} when there is none."""
    return {str(k): str(v) for k, v in json.loads(path.read_text()).items()} if path.exists() else {}


def account_plans(lines: Iterable[str], overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Plan of each 7d account: `overrides` first, else the plan most of its log lines carry."""
    votes: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for line in lines:
        p = log_fields(line)
        if len(p) > 7 and p[0] != "time" and p[6] and p[7]:
            votes[p[6]][p[7]] += 1
    return {a: c.most_common(1)[0][0] for a, c in votes.items()} | (overrides or {})


def session_timeline(
    rows: Iterable[Row],
) -> dict[str, list[tuple[float, int, str]]]:
    """Map each 8-char session prefix to sorted (t, reset5, acct7) log observations."""
    tl: dict[str, list[tuple[float, int, str]]] = collections.defaultdict(list)
    for t, sess8, _, _, r5, _, a7 in rows:
        tl[sess8].append((t, r5, a7))
    for v in tl.values():
        v.sort()
    return dict(tl)


def attribute_event(
    t: float,
    session: str,
    timeline: dict[str, list[tuple[float, int, str]]],
) -> tuple[int, str] | None:
    """Attribute an event at `t` in `session` to its (reset5, acct7) via the session's timeline."""
    evs = timeline.get(session[:8])
    if not evs:
        return None
    cand = [e for e in evs if e[1] - LENGTH - 300 <= t <= e[1] + 120]
    if not cand:
        return None
    chosen = next((e for e in cand if e[0] >= t - 5), cand[-1])
    return chosen[1], chosen[2]


def attributed(
    evs: Iterable[dict[str, Any]],
    timeline: dict[str, list[tuple[float, int, str]]],
    reset: float,
    acct: str,
    tol: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split events into those attributed to `acct` with a 5h reset within `tol` seconds of
    `reset`, and those that cannot be attributed at all."""
    mine, unattr = [], []
    for e in evs:
        attr = attribute_event(e["t"], e["session"], timeline)
        if attr is None:
            unattr.append(e)
        elif attr[1] == acct and abs(attr[0] - reset) <= tol:
            mine.append(e)
    return mine, unattr


def has_unexplained_jump(
    mono: list[tuple[float, float]],
    R: list[dict[str, Any]],
    T: np.ndarray,
) -> tuple[float, float] | None:
    """Detect a >= JUMP_MIN_DP percentage jump without matching transcript tokens."""
    if not len(T):
        return None
    for (t0, p0), (t1, p1) in itertools.pairwise(mono):
        dp = p1 - p0
        if dp < JUMP_MIN_DP:
            continue
        sub = R[np.searchsorted(T, t0 - 60) : np.searchsorted(T, t1 + 5, side="right")]
        per_pp = api_total(sub) / dp
        if per_pp < JUMP_MIN_API_PER_PP:
            return dp, per_pp
    return None


def tokens(reqs: list[dict[str, Any]]) -> np.ndarray:
    """Opus-equivalent tokens per category at API prices, scaled by any promotion; one row per
    `pricing.row`."""
    X = np.zeros((len(ROW_MODELS), 5))
    for r in reqs:
        f, p = model_factor(r), promotion(r["t"])
        X[row(r)] += [r[c] * f[k] * p for k, c in enumerate(CATS)]
    return X


def api_total(reqs: list[dict[str, Any]]) -> float:
    """Opus-equivalent tokens of `reqs` weighed at API prices."""
    return float(tokens(reqs).sum(0) @ API_W)


def row_share(X: np.ndarray, k: int) -> float:
    """Share of row `k` in a matrix of Opus-equivalent tokens, at API prices."""
    tot = float(X.sum(0) @ API_W)
    return float(X[k] @ API_W / tot) if tot > 0 else 0.0


def fable_share(X: np.ndarray) -> float:
    """Fable's share of a token matrix at API prices."""
    return row_share(X, 2)


def rising[E: tuple](evs: Iterable[E]) -> list[E]:
    """The time-sorted entries whose percentage (second field) rises, strictly below 100%."""
    out: list[E] = []
    mx = -1.0
    for e in evs:
        if mx < e[1] < 100.0:
            out.append(e)
            mx = e[1]
    return out


def compaction_model(R: list[dict[str, Any]]) -> Callable[[dict[str, Any]], str]:
    """Model of a compaction, from the time-sorted requests `R`: its thread's last model, else its
    session's main thread's, else Opus."""
    thread_model: dict[tuple[str, str | None], str] = {}
    sess_model: dict[str, str] = {}
    for r in R:
        if r.get("model"):
            thread_model[(r["session"], r.get("agent"))] = r["model"]
            if not r.get("side"):
                sess_model[r["session"]] = r["model"]
    return lambda c: (
        thread_model.get((c["session"], c.get("agent"))) or sess_model.get(c["session"]) or MODELS["opus"]
    )


def build(store: Store, plan_overrides: dict[str, str] | None = None) -> list[dict[str, Any]]:
    R = sorted(store["requests"].values(), key=lambda r: r["t"])
    T = np.array([r["t"] for r in R])
    logins = sorted(lg["t"] for lg in store["logins"].values())
    log_rows = parse_rate_log(store["rate_limits"])
    plans = account_plans(store["rate_limits"], plan_overrides)
    timeline = session_timeline(log_rows)
    model_of = compaction_model(R)

    hits: dict[float, dict] = {}
    for h in sorted(store["hits"].values(), key=lambda h: h["t"]):
        if h["kind"] == "5h" and h["reset"]:
            hits.setdefault(h["reset"], h)  # retries repeat the hit; keep the first
    all_comps = sorted(store["compactions"].values(), key=lambda c: c["t"])

    out = []
    for reset, h in sorted(hits.items()):
        start = reset - LENGTH
        login = max((t for t in logins if t < h["t"]), default=None)
        eff = max(start, login) if login else start
        w = R[np.searchsorted(T, eff) : np.searchsorted(T, h["t"], side="right")]
        if not w:
            continue
        comps_w = [c for c in all_comps if eff <= c["t"] <= h["t"]]

        flags = []
        is_attr = False

        win_log = [row_l for row_l in log_rows if eff - 60 <= row_l[0] <= h["t"] + 60]
        active = {
            (r5, a7) for _, _, _, _, r5, _, a7 in win_log if r5 >= eff - 60 and r5 - LENGTH <= h["t"] + 60
        }
        accts = {a7 for _, a7 in active}
        other_r5 = [
            r5 for r5, _ in active if abs(r5 - reset) > 60 and min(h["t"], r5) - max(eff, r5 - LENGTH) > SLACK
        ]
        multi_active = len(accts) > 1 or bool(other_r5)
        single_acct_logged = bool(win_log) and not multi_active
        hit_acct = None

        if multi_active:
            hit_accts = collections.Counter(
                a7
                for t_l, _, _, _, r5, _, a7 in log_rows
                if eff - 60 <= t_l <= h["t"] + 300 and abs(r5 - reset) <= 60
            )
            hit_acct = hit_accts.most_common(1)[0][0] if hit_accts else None
            if hit_acct is not None:
                w, unattr = attributed(w, timeline, reset, hit_acct, 60)
                comps_w, _ = attributed(comps_w, timeline, reset, hit_acct, 60)
                mine_api, unattr_api = api_total(w), api_total(unattr)
                tot_api = mine_api + unattr_api
                unattr_share = unattr_api / tot_api if tot_api > 0 else 0.0
                is_attr = True
                if not w:
                    continue
                if unattr_share > UNATTR_SHARE_LIMIT:
                    flags.append(f"{unattr_share:.0%} unattributed during multi-account window")
            else:
                flags.append("multiple accounts active in rate-limit log")

        if is_attr:
            own_log = sorted(
                (r_l[0], r_l[3]) for r_l in win_log if r_l[6] == hit_acct and abs(r_l[4] - reset) <= 60
            )
        elif single_acct_logged:
            own_log = sorted((r_l[0], r_l[3]) for r_l in win_log)
        else:
            own_log = []
        jump = has_unexplained_jump(rising(own_log), R, T)
        if jump is not None:
            flags.append(f"unexplained +{jump[0]:.0f}% jump in rate-limit log (external usage)")
        acct = hit_acct if is_attr else next(iter(accts), None) if single_acct_logged else None
        plan = plans.get(acct, REFERENCE_PLAN) if acct is not None else REFERENCE_PLAN
        if plan != REFERENCE_PLAN:
            flags.append(f"{plan} account: its budget is not {REFERENCE_PLAN}'s")

        anchor = login if login and login >= start - SLACK else w[0]["t"]
        if anchor - start > SLACK:
            flags.append(f"started {int((anchor - start) / 60)}m before the first request")
        if login and start - SLACK <= login and w[0]["t"] - login > SLACK:
            flags.append("idle after /login")

        X = tokens(w)
        out.append(
            dict(
                hit=h["t"],
                reset=reset,
                eff=eff,
                n=len(w),
                X=X,
                fable=fable_share(X),
                compactions=sum(c["trigger"] == "auto" for c in comps_w),
                compaction_events=[dict(c, model=model_of(c)) for c in comps_w],
                attributed=is_attr,
                single_acct_logged=single_acct_logged,
                flags=flags,
                label=local(h["t"]),
            )
        )

    for a in out:
        if a["attributed"]:
            continue
        for b in out:
            if a is b or (a["single_acct_logged"] and b["attributed"]):
                continue
            if a["eff"] < b["hit"] and b["eff"] < a["hit"]:
                a["flags"].append(f"overlaps the window to {b['label']}: two accounts in use")
    # Flagging one model's windows can leave another with too few clean ones: repeat until none is.
    again = True
    while again:
        again = False
        for k, name in FACTOR_ROWS.items():
            ws = [w for w in out if row_share(w["X"], k) >= FABLE_SHARE and not w["flags"]]
            if len(ws) >= MIN_FABLE_WINDOWS:
                continue
            for w in ws:
                again = True
                w["flags"].append(
                    f"{row_share(w['X'], k):.0%} {name}: factor needs {MIN_FABLE_WINDOWS} such windows,"
                    f" {len(ws)} so far"
                )
    return out


def report(store: Store, plan_overrides: dict[str, str] | None = None) -> None:
    for w in build(store, plan_overrides):
        X = w["X"].sum(0)
        tag = " [attr]" if w["attributed"] else ""
        print(
            f"{w['label']}  from {local(w['eff'])[-5:]} n={w['n']:4d} c={w['compactions']}{tag}",
            " ".join(f"{c}={x / 1e6:5.2f}M" for c, x in zip(CATS[1:], X[1:], strict=True)),
            f"sonnet={w['X'][1] @ API_W / 1e6:4.1f}M fable={w['X'][2] @ API_W / 1e6:4.1f}M",
            *(
                f"{FACTOR_ROWS[k]}={w['X'][k] @ API_W / 1e6:4.1f}M"
                for k in (OPUS_56, SONNET_56)
                if w["X"][k].any()
            ),
            f"API={X @ API_W / 1e6:5.1f}M",
            "; ".join(w["flags"]),
        )
