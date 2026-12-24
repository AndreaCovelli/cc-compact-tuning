"""Fit the usage weights from the status line's rate-limit log instead of limit hits.

statusline/rate-limit-log.sh appends a line each time a session's rate limits change (the 5-hour
percentage has come in whole percent so far). Within one (5h reset, 7d reset) window, a
monotonic progression strictly below 100% measures the budget share consumed over that window.
When multiple accounts overlap in the log, requests and compaction summary requests are
attributed by (session, timestamp) to (5h reset, 7d reset); single-account windows keep all
requests in the span so unlogged headless (`claude -p`) runs are counted too.

Compared to `fit.py`, the log has enough data to free the 5-minute cache write (`cw5`) and
Fable's own `(write, read, output)` weights instead of tying them to API ratios.

Plans have different budgets (a Team Standard seat's is larger than Pro's). Each window carries its
7d account's plan (see `windows.account_plans`), and every plan other than REFERENCE_PLAN gets a free
budget factor relative to it, fitted with the shared weights; the weights stay per reference-plan
budget. The weekly ratio below is computed per plan.

Opus 5.6 and Sonnet 5.6 each get a free factor on their 5.5 version's weights once enough windows
have a large share of them (`fit.new_rows`); until then those windows are left out, and smaller
amounts count as 5.5.

Usage during a promotion (`pricing.PROMOTIONS`), summary requests included, is scaled to what counted
toward the limit, so the weights, factors and budgets are at the normal rate.

The log also carries the 7-day percentage, so the same whole windows (5h percentage rising by
at least 15 points, strictly below 100%) give how many 5h points one 7d point is worth: the
pooled 5h rise over the pooled 7d rise, bootstrapped by 7d account. Both limits see the same usage,
so attribution and unexplained jumps don't matter here; the 7d value is logged in whole percent,
so only the pooled ratio is reliable, not a single window's.

To tell whether a budget changed at a date, `--step DATE` refits with one more free factor: the
budget of windows starting on or after DATE (local midnight) relative to those before, shared by all
plans and fitted with the same weights and plan factors, bootstrapped by 7d account like the rest. It
also prints the weekly ratio before and from DATE. A factor below 1 means a smaller 5-hour budget.

    cc-compact-tuning fit-log [LOG]       fit from the log (default: the status line's, plus
                                          what collect has saved of it)
    cc-compact-tuning fit-log --step DATE also fit a budget step at DATE (YYYY-MM-DD)
    cc-compact-tuning fit-log --synthetic check the fit on a log made from known weights
"""

import collections
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import replay, store
from .collect import merge_rate_log
from .fit import LOG_F_BOUNDS, ROW_5_5, TIE, new_rows, resample_clusters, summary_tokens
from .pricing import (
    CATS,
    MODELS,
    OPUS_56,
    ROW_MODELS,
    SONNET_56,
    local,
    model_factor,
    price_ratio,
    promotion,
    row,
    speed,
)
from .store import Store
from .windows import (
    FABLE_SHARE,
    FACTOR_ROWS,
    LENGTH,
    REFERENCE_PLAN,
    UNATTR_SHARE_LIMIT,
    Row,
    account_plans,
    api_total,
    attributed,
    build,
    compaction_model,
    has_unexplained_jump,
    parse_rate_log,
    rising,
    row_share,
    session_timeline,
)

LOG_W_BOUNDS = (-23.0, -5.0)
LOG_R_BOUNDS = (-27.0, -5.0)
# API price ratios to Opus of each token row, to compare rows held in their models' own tokens.
ROW_RATIOS = np.array([price_ratio(m) for m in ROW_MODELS])
# Weights the synthetic log is made from: Opus per input token, Sonnet factor, Fable (1h write, read, output).
SYNTHETIC_W = dict(budget=9.5e6, cw5=1.9, read=0.036, out=7.0, sonnet=1.6, fable=(7.0, 0.108, 24.5))
SYNTHETIC_PLAN = ("synthetic/team", 1.25)  # the second synthetic account's plan and budget factor


def read_log(path: Path, S: Store, max_t: float | None = None) -> list[Row]:
    """Lines of the log merged into those collect.py saved in `S`, sorted and capped at `max_t`
    (default: a minute after the last collected request)."""
    merge_rate_log(path, S)
    if max_t is None and S["requests"]:
        max_t = max(r["t"] for r in S["requests"].values()) + 60.0
    return [r for r in parse_rate_log(S["rate_limits"]) if max_t is None or r[0] <= max_t]


def own_tokens(r: dict) -> np.ndarray:
    """Tokens of request `r` per category as fit-log weighs them: Opus and Haiku converted to Opus
    at API prices, the other rows in their models' own tokens (fast mode and promotions included)."""
    f = model_factor(r) if row(r) == 0 else [speed(r)] * len(CATS)
    return np.array([r[c] for c in CATS]) * f * promotion(r["t"])


def weekly_windows(rows: list[Row], min_dp: float = 15.0) -> list[tuple[str, float, float]]:
    """(acct7, 5h rise, 7d rise) per (reset5, acct7) window whose 5h percentage rose `>= min_dp`.

    Uses the rows of the monotonic 5h progression strictly below 100% (as `log_windows`) and the
    7d percentage on its first and last row; rows without a 7d percentage are left out.
    """
    by_win: dict[tuple[int, str], list[tuple[float, float, float]]] = collections.defaultdict(list)
    for t, _, _, p5, r5, p7, a7 in rows:
        if not np.isnan(p7):
            by_win[(r5, a7)].append((t, p5, p7))
    out = []
    for (_, a7), evs in sorted(by_win.items()):
        evs.sort()
        mono = rising(evs)
        if len(mono) < 2:
            continue
        d5, d7 = mono[-1][1] - mono[0][1], mono[-1][2] - mono[0][2]
        if d5 >= min_dp and d7 >= 0:
            out.append((a7, d5, d7))
    return out


def weekly_ratio(ws: list[tuple[str, float, float]]) -> dict:
    """5h points per 7d point, pooled over windows, with a 10/50/90% bootstrap by 7d account."""
    d5 = np.array([w[1] for w in ws], float)
    d7 = np.array([w[2] for w in ws], float)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(500):
        i = resample_clusters(rng, [w[0] for w in ws])
        if d7[i].sum() > 0:
            boot.append(d5[i].sum() / d7[i].sum())
    by_acct: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    for a7, x5, x7 in ws:
        by_acct[a7][0] += x5
        by_acct[a7][1] += x7
    return dict(
        ratio=float(d5.sum() / d7.sum()) if d7.sum() > 0 else float("nan"),
        q=tuple(np.percentile(boot, [10, 50, 90])) if boot else (float("nan"),) * 3,
        n=len(ws),
        by_acct={a: x5 / x7 for a, (x5, x7) in by_acct.items() if x7 > 0},
    )


def log_windows(
    rows: list[Row],
    S: Store,
    add_summaries: bool = True,
    min_dp: float = 15.0,
    plans: dict[str, str] | None = None,
) -> tuple[list[dict], float, int]:
    """Build whole-window (reset5, acct7) observations with raw per-model token matrices, the
    account's plan (from `plans`, default REFERENCE_PLAN) and the window's start; also return the
    unattributed token share in overlaps and the windows skipped for a jump."""
    timeline = session_timeline(rows)
    by_win: dict[tuple[int, str], list[tuple[float, float, str]]] = collections.defaultdict(list)
    for t, sess8, _, pct5, r5, _, a7 in rows:
        by_win[(r5, a7)].append((t, pct5, sess8))

    R = sorted(S["requests"].values(), key=lambda r: r["t"])
    T = np.array([r["t"] for r in R])
    model_of = compaction_model(R)

    meas = replay.measure_all(S) if add_summaries else {}
    comps = sorted(S["compactions"].values(), key=lambda c: c["t"])
    CT = np.array([c["t"] for c in comps])

    win_list = []
    tot_mine_api = 0.0
    tot_unattr_api = 0.0
    n_jumps = 0

    for (r5, a7), evs in sorted(by_win.items()):
        evs.sort()
        mono = [(t, p5) for t, p5, _ in rising(evs)]
        if len(mono) < 2:
            continue
        p0, p1 = mono[0][1], mono[-1][1]
        from_start = p0 <= 1.0
        t_start = (r5 - LENGTH) if from_start else mono[0][0]
        t_end = mono[-1][0]
        dp = p1 if from_start else (p1 - p0)
        if dp < min_dp:
            continue
        if has_unexplained_jump(mono, R, T) is not None:
            n_jumps += 1
            continue

        # Did any other (reset5, acct7) overlap [t_start - 60, t_end + 60]?
        other_active = any(
            (r5_o != r5 or a7_o != a7) and t_start - 60 <= t_o <= t_end + 60
            for t_o, _, _, _, r5_o, _, a7_o in rows
        )

        i_start = np.searchsorted(T, t_start, side="left" if from_start else "right")
        w_reqs = R[i_start : np.searchsorted(T, t_end, side="right")]
        c_start = np.searchsorted(CT, t_start, side="left" if from_start else "right")
        w_comps = comps[c_start : np.searchsorted(CT, t_end, side="right")]

        if other_active:
            mine_reqs, unattr_reqs = attributed(w_reqs, timeline, r5, a7, 0)
            mine_api, unattr_api = api_total(mine_reqs), api_total(unattr_reqs)
            tot_mine_api += mine_api
            tot_unattr_api += unattr_api
            denom = mine_api + unattr_api
            if denom > 0 and unattr_api / denom > UNATTR_SHARE_LIMIT:
                continue
            w_reqs = mine_reqs
            w_comps, _ = attributed(w_comps, timeline, r5, a7, 0)

        X = np.zeros((len(ROW_MODELS), 5))
        for r in w_reqs:
            X[row(r)] += own_tokens(r)

        if MODELS["opus"] in meas:
            for c in w_comps:
                m = model_of(c)
                vec = summary_tokens(c, m, meas)
                ri = row({"model": m})
                X[ri] += (vec * price_ratio(m, vec[:4].sum()) if ri == 0 else vec) * promotion(c["t"])

        if X.sum() <= 0:
            continue
        win_list.append(
            dict(acct=a7, plan=(plans or {}).get(a7, REFERENCE_PLAN), start=float(r5 - LENGTH), dp=dp, X=X)
        )

    tot_api = tot_mine_api + tot_unattr_api
    unattr_share = tot_unattr_api / tot_api if tot_api > 0 else 0.0
    return win_list, unattr_share, n_jumps


def uses(w: dict, k: int) -> bool:
    """Whether a large share of window `w` is the model of token row `k`."""
    return row_share(w["X"] * ROW_RATIOS, k) >= FABLE_SHARE


def without_unfitted(W: list[dict]) -> list[dict]:
    """`W` without the windows with a large share of a 5.6 model that has too few of them for its own
    factor: counted as 5.5 they would distort the other weights."""
    while True:
        free = new_rows([w["X"] * ROW_RATIOS for w in W])
        kept = [w for w in W if not any(uses(w, k) for k in ROW_5_5 if k not in free)]
        if len(kept) == len(W):
            return W
        W = kept


def fit(
    W: list[dict],
    free_cw5: bool = True,
    fable_mode: str = "free",
    step: float | None = None,
    free_new: tuple[int, ...] | None = None,
) -> dict:
    """Fit Opus weights (normalized to cw1 = 2), Sonnet factor, and Fable weights from `W`.

    `fable_mode`:
      - "api": single factor multiplying Fable's API ratio [2, 2, 2, 1, 2]
      - "flat": single factor multiplying Opus weights across all categories
      - "free": independent Fable (write, read, output) weights (downgraded to "flat" if <3 Fable windows)

    Windows on a plan other than the reference (REFERENCE_PLAN, else the most common one) divide
    their predicted share by a free budget factor for that plan, returned in `plans`. With `step`,
    windows starting at or after it also divide by a free factor shared by all plans, returned in
    `step` (NaN unless there are windows on both sides). `new` holds the fitted factor of each 5.6
    model's token row in `free_new` (None: those that `new_rows` finds) relative to its 5.5 version;
    a row left out counts as 5.5.
    """
    dp = np.array([w["dp"] for w in W], float)
    D = np.array([w["X"] for w in W], float)
    tot_cw1 = D[:, :, 2].sum()
    tot_cw5 = D[:, :, 1].sum()
    has_cw5 = free_cw5 and tot_cw1 > 0 and (tot_cw5 / tot_cw1 > 0.01)
    has_son = bool(D[:, [1, SONNET_56]].any())
    if free_new is None:
        free_new = new_rows(D * ROW_RATIOS)
    n_fab_wins = sum(1 for w in W if w["X"][2].any())
    has_fab = n_fab_wins > 0
    eff_mode = "flat" if (fable_mode == "free" and n_fab_wins < 3) else fable_mode
    plan_of = [w.get("plan", REFERENCE_PLAN) for w in W]
    present = sorted(set(plan_of))
    ref_plan = REFERENCE_PLAN if REFERENCE_PLAN in present else max(present, key=plan_of.count)
    other_plans = [p for p in present if p != ref_plan]
    plan_idx = np.array([other_plans.index(p) + 1 if p != ref_plan else 0 for p in plan_of], int)
    after = np.array([step is not None and w["start"] >= step for w in W], bool)
    has_step = bool(after.any() and not after.all())

    tie_in = np.array([0.5, 0.0, 1.0, 0.0, 0.0])  # inp tied to cw1

    def build_cols(row_idx: int) -> np.ndarray:
        X = D[:, row_idx]
        if has_cw5:
            return np.stack([X @ tie_in, X[:, 1], X[:, 3], X[:, 4]], 1)
        return np.stack([X @ TIE, X[:, 3], X[:, 4]], 1)

    A, B, C = build_cols(0), build_cols(1), build_cols(2)
    A6, B6 = build_cols(OPUS_56), build_cols(SONNET_56)
    n_base = 4 if has_cw5 else 3

    def unpack(q):
        v = np.exp(q[:n_base])
        idx = n_base
        s = float(np.exp(q[idx])) if has_son else 1.0
        idx += int(has_son)
        if not has_fab:
            return v, s, None
        if eff_mode == "free":
            lw1_f, lr_f, lo_f = q[idx : idx + 3]
            w1_f = float(np.exp(lw1_f))
            if has_cw5:
                w5_f = w1_f * float(v[1] / v[0])
                vf = np.array([w1_f, w5_f, float(np.exp(lr_f)), float(np.exp(lo_f))])
            else:
                vf = np.array([w1_f, float(np.exp(lr_f)), float(np.exp(lo_f))])
            return v, s, vf
        return v, s, float(np.exp(q[idx]))

    def res(q):
        bf = np.exp(np.concatenate([[0.0], q[n_q : n_q + len(other_plans)]]))[plan_idx]
        if has_step:
            bf = bf * np.where(after, np.exp(q[-1]), 1.0)
        v, s, fab = unpack(q[:n_q])
        new = dict(zip(free_new, np.exp(q[n_p : n_p + len(free_new)]), strict=True))
        base = A + new.get(OPUS_56, 1.0) * A6 + s * 0.5 * (B + new.get(SONNET_56, 1.0) * B6)
        if not has_fab:
            tot = base @ v
        elif eff_mode == "free":
            tot = base @ v + C @ fab
        elif eff_mode == "flat":
            tot = (base + fab * C) @ v
        else:
            api_scale = np.array([2.0, 2.0, 1.0, 2.0]) if has_cw5 else np.array([2.0, 1.0, 2.0])
            tot = (base + fab * (C * api_scale)) @ v
        return 100.0 * tot / bf - dp

    q0 = list(np.log([2e-7, 1.25e-7, 5e-9, 5e-7] if has_cw5 else [2e-7, 5e-9, 5e-7]))
    if has_cw5:
        lo_b = [LOG_W_BOUNDS[0], LOG_W_BOUNDS[0], LOG_R_BOUNDS[0], LOG_W_BOUNDS[0]]
        hi_b = [LOG_W_BOUNDS[1], LOG_W_BOUNDS[1], LOG_R_BOUNDS[1], LOG_W_BOUNDS[1]]
    else:
        lo_b = [LOG_W_BOUNDS[0], LOG_R_BOUNDS[0], LOG_W_BOUNDS[0]]
        hi_b = [LOG_W_BOUNDS[1], LOG_R_BOUNDS[1], LOG_W_BOUNDS[1]]
    if has_son:
        q0.append(0.0)
        lo_b.append(LOG_F_BOUNDS[0])
        hi_b.append(LOG_F_BOUNDS[1])
    if has_fab:
        if eff_mode == "free":
            q0.extend(np.log([6e-7, 2e-8, 2e-6]))
            lo_b.extend([LOG_W_BOUNDS[0], LOG_R_BOUNDS[0], LOG_W_BOUNDS[0]])
            hi_b.extend([LOG_W_BOUNDS[1], LOG_R_BOUNDS[1], LOG_W_BOUNDS[1]])
        else:
            q0.append(np.log(3.5 if eff_mode == "flat" else 1.8))
            lo_b.append(LOG_F_BOUNDS[0])
            hi_b.append(LOG_F_BOUNDS[1])
    n_q = len(q0)
    n_p = n_q + len(other_plans)
    n_f = len(other_plans) + len(free_new)
    q0.extend([0.0] * n_f)
    lo_b.extend([LOG_F_BOUNDS[0]] * n_f)
    hi_b.extend([LOG_F_BOUNDS[1]] * n_f)
    if has_step:
        q0.append(0.0)
        lo_b.append(LOG_F_BOUNDS[0])
        hi_b.append(LOG_F_BOUNDS[1])

    r = least_squares(res, q0, bounds=(lo_b, hi_b), loss="soft_l1", f_scale=1.0)
    v, s, fab = unpack(r.x[:n_q])
    k = 2.0 / float(v[0])
    cw5_w = float(k * v[1]) if has_cw5 else 1.25
    read_w = float(k * v[2 if has_cw5 else 1])
    out_w = float(k * v[3 if has_cw5 else 2])
    raw_err = res(r.x)

    out = dict(
        cw5=cw5_w,
        read=read_w,
        out=out_w,
        budget=k,
        sonnet=s if has_son else float("nan"),
        fable_mode=eff_mode,
        ref_plan=ref_plan,
        plans={p: float(np.exp(x)) for p, x in zip(other_plans, r.x[n_q:n_p], strict=True)},
        new={k: float(np.exp(x)) for k, x in zip(free_new, r.x[n_p : n_p + len(free_new)], strict=True)},
        step=float(np.exp(r.x[-1])) if has_step else float("nan"),
        rms=float(np.sqrt(np.mean(raw_err**2))),
        med_abs=float(np.median(np.abs(raw_err))),
    )
    if not has_fab:
        out |= dict(
            fable=float("nan"),
            fable_read=float("nan"),
            fable_out=float("nan"),
            fable_ratios=(float("nan"), float("nan"), float("nan")),
            fable_rw_vs_opus=float("nan"),
        )
    elif eff_mode == "free":
        kf = 2.0 / float(fab[0])
        r_idx, o_idx = (2, 3) if has_cw5 else (1, 2)
        f_read = float(kf * fab[r_idx])
        f_out = float(kf * fab[o_idx])
        fw = float(fab[0] / v[0])
        fr = float(fab[r_idx] / v[r_idx])
        fo = float(fab[o_idx] / v[o_idx])
        out |= dict(
            fable=fw,
            fable_read=f_read,
            fable_out=f_out,
            fable_ratios=(fw, fr, fo),
            fable_rw_vs_opus=(f_read / 2.0) / (read_w / 2.0),
        )
    elif eff_mode == "flat":
        out |= dict(
            fable=float(fab),
            fable_read=read_w,
            fable_out=out_w,
            fable_ratios=(float(fab), float(fab), float(fab)),
            fable_rw_vs_opus=1.0,
        )
    else:
        out |= dict(
            fable=float(fab),
            fable_read=read_w / 2.0,
            fable_out=out_w,
            fable_ratios=(2.0 * float(fab), float(fab), 2.0 * float(fab)),
            fable_rw_vs_opus=0.5,
        )
    return out


def synthetic(S: Store) -> tuple[list[Row], Store, dict[str, str]]:
    """Build a 2-account synthetic log, matching store and plan map from clean/Fable hit windows.

    Windows are placed onto clean non-colliding timestamps with two concurrent accounts (plus a
    mid-session account switch) and capped below 95% so no window saturates or bleeds across hits.
    The weights are SYNTHETIC_W, with 5.6 tokens counting as 5.5; the second account is on
    SYNTHETIC_PLAN, with a larger budget.
    """
    w_true = SYNTHETIC_W
    bud = w_true["budget"]
    v_opus = np.array([1.0, w_true["cw5"], 2.0, w_true["read"], w_true["out"]]) / bud
    fw, fr, fo = w_true["fable"]
    v_fab = np.array([0.5 * fw, fw * (w_true["cw5"] / 2.0), fw, fr, fo]) / bud
    v_son = w_true["sonnet"] * 0.5 * v_opus
    plan, plan_factor = SYNTHETIC_PLAN

    R = sorted(S["requests"].values(), key=lambda r: r["t"])
    rows: list[Row] = []
    S_syn = store.empty()
    req_id = 0
    ws = [w for w in build(S) if all("factor needs" in fl for fl in w["flags"])]
    for k, w in enumerate(ws):
        acct = "acct-a" if k % 2 == 0 else "acct-b"
        t_base = 100_000.0 + k * 10_000.0 + (1800.0 if k % 2 else 0.0)
        reset_int = int(t_base + 18_000.0)
        w_reqs = [r for r in R if w["eff"] <= r["t"] <= w["hit"]]
        dt_step = min(30.0, 15_000.0 / max(len(w_reqs), 1))
        pct = 0.0
        for j, r in enumerate(w_reqs):
            t_req = t_base + dt_step * (j + 1)
            sess = f"syn{k:02d}-{j % 3}-sess"
            r = dict(r, t=t_req, session=sess)
            v = (v_opus, v_son, v_fab, v_opus, v_son)[row(r)]
            delta = 100.0 * float(own_tokens(r) @ v) / (plan_factor if acct == "acct-b" else 1.0)
            if pct + delta >= 95.0:
                break
            pct += delta
            S_syn["requests"][str(req_id)] = r
            req_id += 1
            rows.append(
                (t_req + 1.0, sess[:8], r["model"] or "opus", round(pct), reset_int, float("nan"), acct)
            )
    if S_syn["requests"]:
        # Simulate a mid-session account switch on syn00-0-sess in a much later window.
        rows.append((10_000_000.0, "syn00-0-", "opus", 12.0, 10_018_000, float("nan"), "acct-other"))
    return sorted(rows), S_syn, {"acct-b": plan}


def _show_fit(label: str, f: dict) -> None:
    print(
        f"{label:28s} cw5={f['cw5']:.2f} read={f['read']:.4f} out={f['out']:.2f} "
        f"bud={f['budget'] / 1e6:.2f}M | son=x{f['sonnet']:.2f} | "
        f"fable: w={f['fable_ratios'][0]:.2f}x r={f['fable_ratios'][1]:.2f}x o={f['fable_ratios'][2]:.2f}x "
        f"(own read={f['fable_read']:.4f} out={f['fable_out']:.2f}, rw/opus={f['fable_rw_vs_opus']:.2f}) | "
        f"rms={f['rms']:.2f}pp med={f['med_abs']:.2f}pp"
        + "".join(f" | {p} budget x{x:.3f}" for p, x in f["plans"].items())
        + "".join(f" | {FACTOR_ROWS[k]} x{x:.2f} its 5.5" for k, x in f["new"].items())
    )


def report(
    S: Store,
    data_dir: Path,
    log: Path,
    synthetic_log: bool = False,
    plan_overrides: dict[str, str] | None = None,
    step: float | None = None,
) -> None:
    """Fit whole windows from the rate-limit log, bootstrap by 7d account, and save `bootstrap_log.npz`;
    with `step`, also fit and bootstrap a budget step there. A synthetic log's bootstrap is not saved:
    `replay` would take it for the real one."""
    if synthetic_log:
        rows, S_syn, plans = synthetic(S)
        w = SYNTHETIC_W
        fw, fr, fo = w["fable"]
        print(
            f"synthetic log (2 concurrent accounts): {len(rows)} lines; "
            f"true cw5={w['cw5']:.2f}, read={w['read']}, out={w['out']}, son=x{w['sonnet']}, "
            f"fable=(w={fw / 2:.1f}x, r={fr / w['read']:.1f}x, o={fo / w['out']:.1f}x, "
            f"own read={2 * fr / fw:.4f}, own out={2 * fo / fw:.1f}), bud={w['budget'] / 1e6}M, "
            f"{SYNTHETIC_PLAN[0]} budget x{SYNTHETIC_PLAN[1]}"
        )
        W, unattr, _ = log_windows(rows, S_syn, add_summaries=False, plans=plans)
    else:
        all_rows = read_log(log, S, max_t=np.inf)
        rows = read_log(log, S)
        skipped = len(all_rows) - len(rows)
        skip_note = f" ({skipped} lines after last collected request skipped)" if skipped else ""
        print(f"{log}: {len(rows)} lines from {local(rows[0][0]) if rows else '-'}{skip_note}")
        plans = account_plans(S["rate_limits"], plan_overrides)
        W, unattr, jumps = log_windows(rows, S, plans=plans)
        jump_note = f", {jumps} skipped (unexplained jump)" if jumps else ""
        print(
            f"{len(W)} whole windows (dp>=15%){jump_note}, "
            f"unattributed token share in overlaps: {100 * unattr:.2f}%"
        )
    n_all, W = len(W), without_unfitted(W)
    if len(W) < n_all:
        print(f"{n_all - len(W)} left out: >={100 * FABLE_SHARE:.0f}% a 5.6 model with <3 such windows")
    by_plan = collections.Counter(w["plan"] for w in W)
    print("windows per plan: " + ", ".join(f"{p} {n}" for p, n in sorted(by_plan.items())))

    if len(W) < 3:
        print("not enough data yet")
        return

    f_api = fit(W, free_cw5=False, fable_mode="api")
    f_flat = fit(W, free_cw5=True, fable_mode="flat")
    f_free = fit(W, free_cw5=True, fable_mode="free")
    _show_fit("API-ratio Fable (cw5 tied)", f_api)
    _show_fit("flat Fable + free cw5", f_flat)
    _show_fit("free Fable + free cw5", f_free)

    rng = np.random.default_rng(0)
    accts = [w["acct"] for w in W]
    B = []
    plan_b: dict[str, list[float]] = collections.defaultdict(list)
    new_b: dict[int, list[float]] = collections.defaultdict(list)
    for _ in range(500):
        ws = [W[i] for i in resample_clusters(rng, accts)]
        g = fit(ws, free_cw5=True, fable_mode="free", free_new=tuple(f_free["new"]))
        free = g["fable_mode"] == "free"  # fewer than 3 Fable windows in the resample: not a free fit
        fable = (*g["fable_ratios"], g["fable_read"], g["fable_out"]) if free else (np.nan,) * 5
        B.append((g["cw5"], g["read"], g["out"], g["sonnet"], *fable))
        if g["ref_plan"] == f_free["ref_plan"]:
            for p_, x in g["plans"].items():
                plan_b[p_].append(x)
        for k, x in g["new"].items():
            if any(uses(w, k) for w in ws):
                new_b[k].append(x)
    B = np.array(B, float)

    print(
        "\nbootstrap 10/50/90% by 7d account "
        f"({len(set(accts))} accounts; free Fable + free cw5, resamples missing a model excluded):"
    )
    cols = (
        ("cw5", ".2f"),
        ("read", ".4f"),
        ("out", ".2f"),
        ("sonnet", ".2f"),
        ("fable_w", ".2f"),
        ("fable_r", ".2f"),
        ("fable_o", ".2f"),
        ("fable_read", ".4f"),
        ("fable_out", ".2f"),
    )
    for (label_k, fmt), col in zip(cols, B.T, strict=True):
        valid = col[~np.isnan(col)]
        if len(valid) == 0:
            continue
        q = np.percentile(valid, [10, 50, 90])
        print(f"  {label_k:12s} " + " / ".join(f"{x:{fmt}}" for x in q))
    for p_, xs in sorted(plan_b.items()):
        q = np.percentile(xs, [10, 50, 90])
        print(
            f"  budget of {p_} / {f_free['ref_plan']}: "
            + " / ".join(f"{x:.3f}" for x in q)
            + f" ({len(xs)} resamples with both plans)"
        )
    for k in f_free["new"]:
        q = np.percentile(new_b[k], [10, 50, 90]) if new_b[k] else (float("nan"),) * 3
        print(
            f"  {FACTOR_ROWS[k]} / its 5.5: "
            + " / ".join(f"{x:.2f}" for x in q)
            + f" ({len(new_b[k])} resamples with such windows)"
        )

    if step is not None:
        _report_step(W, step, f_free["ref_plan"])

    if not synthetic_log:
        periods = [("", rows)]
        if step is not None:
            periods += [
                (f", before {local(step)}", [x for x in rows if x[4] - LENGTH < step]),
                (f", from {local(step)}", [x for x in rows if x[4] - LENGTH >= step]),
            ]
        for when, p_rows in periods:
            for p_ in sorted({plans.get(x[6], REFERENCE_PLAN) for x in p_rows}):
                ws = [x for x in weekly_windows(p_rows) if plans.get(x[0], REFERENCE_PLAN) == p_]
                if len(ws) < 3:
                    continue
                wr = weekly_ratio(ws)
                acc = sorted(wr["by_acct"].values())
                print(
                    f"\nweekly limit ({p_}{when}): 1% of 7d = {wr['ratio']:.2f}% of 5h "
                    f"(10/50/90%: {' / '.join(f'{x:.2f}' for x in wr['q'])}; {wr['n']} windows, "
                    f"{len(acc)} 7d accounts {acc[0]:.2f}-{acc[-1]:.2f}); "
                    f"a full 5h window = {100 / wr['ratio']:.1f}% of 7d"
                )

        data_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            data_dir / "bootstrap_log.npz",
            opus_w=B[:, :3],
            fable_w=B[~np.isnan(B[:, 7])][:, [0, 7, 8]],  # cw5 and Fable's own read and output
        )


def _report_step(W: list[dict], step: float, ref_plan: str) -> None:
    """Fit and bootstrap (by 7d account) the budget of windows starting at or after `step`."""
    n_after = sum(w["start"] >= step for w in W)
    print(f"\nbudget step at {local(step)}: {len(W) - n_after} windows before, {n_after} from then")
    if n_after in (0, len(W)):
        print("  needs windows on both sides")
        return
    g = fit(W, free_cw5=True, fable_mode="free", step=step)
    _show_fit("free Fable + budget step", g)
    rng = np.random.default_rng(0)
    accts = [w["acct"] for w in W]
    xs = []
    for _ in range(500):
        ws = [W[i] for i in resample_clusters(rng, accts)]
        h = fit(ws, free_cw5=True, fable_mode="free", step=step, free_new=tuple(g["new"]))
        if h["ref_plan"] == ref_plan and not np.isnan(h["step"]):
            xs.append(h["step"])
    q = np.percentile(xs, [10, 50, 90]) if xs else (float("nan"),) * 3
    print(
        f"  budget from {local(step)} / before: {g['step']:.3f} "
        f"(10/50/90%: {' / '.join(f'{x:.3f}' for x in q)}; {len(xs)} resamples with both sides)"
    )
