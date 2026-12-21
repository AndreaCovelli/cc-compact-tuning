"""Measure what a compaction costs and replay the threads of one model (Opus, Sonnet, Haiku or
Fable; 5.5 and 5.6 are separate models) since the switch to a 200K window at other trigger points:
main-thread sessions and subagent threads, each compacting on its own context.

The summary request that writes a compaction is not in the transcript; the session's cost-state
record counts it, so per-session cost-state minus transcript totals gives its tokens. Subagents
have no cost-state of their own, so their summary request is taken to cost what a main thread's does.

After a simulated compaction a session restarts at its own post-compaction context and cache write
(the first request after its real compactions), each session's median shrunk toward the median over
all sessions by k = within / between-session variance, so a session with one compaction is not
taken at face value. Sessions without a measured compaction use the overall medians. The context
left is not modelled as growing with the trigger. It tracks the triggering turn's overshoot (the
context compacted minus the request before it, correlation ~0.8), not the context before that turn
(~-0.1), and compactions at a ~268K trigger before the switch left less (median 40.6K) than at
~169K after it (47.6K). The apparent within-session slope comes from a few large overshoots.
Subagent threads get their own restart medians and growth, shrunk per thread the same way, or the
main-thread ones when fewer than MIN_COMPACTIONS subagent compactions are followed by a request.
Main threads write to the 1-hour cache and subagent threads to the 5-minute one, which they find
cold after 5 minutes. The report prints one curve over all threads and the best trigger for each
kind alone.

Tokens are weighed either with per-model fitted weights from `fit-log` (when available in
`FITTED_MODEL_W`, e.g. Fable) or at the model's API price ratios to Opus (Haiku costs 5x above a
100K prompt), times its fitted factor in `FITTED_FACTOR` (Sonnet), followed by Opus usage weights
(`FITTED_W`); the API comparison uses the API ratios alone. A model with fewer than MIN_COMPACTIONS
measured compactions is replayed on the Opus sessions instead. Opus 5.6 and Sonnet 5.6 use their 5.5
version's fitted weights until they have their own, and its sessions, if it has enough compactions,
before Opus's.

Idle compaction: about an hour after a session's last request, while the 1-hour cache is still warm,
Claude Code compacts an open session whose context has reached its idle threshold, so the next
message sends a summary instead of rewriting the cold context. A real idle compaction is one the
transcript marks `idle`, or, for records collected before that flag, one 50-60 minutes after the
session's previous request. The replay undoes real idle compactions like auto ones, and at each
idle threshold compacts after every idle gap (and session end) where the session was open: known
where the context reached the smallest real idle compaction (it fired, or the session was closed),
drawn elsewhere, with a fixed seed per session, at the open rate observed for gaps (followed by
another request) and for session ends. Subagent threads end with their task and never idle-compact.
A simulated idle compaction charges a summary request reading the context, and the next request
restarts at the post-compaction context and write.

The replay at the trigger actually in use does not reproduce the real usage exactly; that gap is
printed and bounds how finely triggers can be told apart. The bootstrap resamples the fitted weights
and the parent sessions (each with its subagent threads) together; it does not cover that gap or
extrapolation beyond observed triggers.
"""

import bisect
import collections
import datetime as dt
import itertools
import statistics as st
import zlib
from pathlib import Path

import numpy as np

from .pricing import API_W, LONG_PROMPT, MODELS, PREVIOUS, PRICES, ctx, price_ratio
from .store import Store
from .windows import WEEK

SWITCH = dt.datetime(2026, 10, 27, 6, 41, 1, tzinfo=dt.UTC).timestamp()
OPUS = MODELS["opus"]
SYSTEM = 14.3e3  # system prompt + tools: what a cold resume after compaction still reads
NAMES = {m: k.replace("-", " ").capitalize() for k, m in MODELS.items()}
MIN_COMPACTIONS = 10  # measured compactions a model needs for its own sessions to be replayed
IDLE_AFTER = 53 * 60  # idle time after which Claude Code compacts an open session (seen at 54-55 min)
IDLE_WINDOW = (50 * 60, 60 * 60)  # a compaction this long after the previous request, without a flag, is idle
IDLE_OFF = np.inf
IDLE_DEFAULT = 200e3  # Claude Code's default idle threshold
IDLE_GRID = (*(100e3 + 10e3 * i for i in range(11)), IDLE_OFF)  # 100K is Claude Code's lowest
CACHE_TTL = {False: 3600, True: 300}  # main threads write to the 1-hour cache, subagents to the 5-minute one

FITTED_W = [1, 2.00, 2, 0.0372, 8.03]  # input, 5m write, 1h write, read, output (per Opus token, fit-log)
FITTED_MODEL_W: dict[str, list[float]] = {
    MODELS["fable"]: [1, 2.00, 2, 0.0225, 5.71],
}  # per-model fitted weights in that model's own tokens (fit-log)
FITTED_FACTOR: dict[str, float] = {
    MODELS["sonnet"]: 1.38,
}  # fit-log: one factor on the model's API price ratios to Opus (Sonnet x1.38 = 0.69 Opus per token)


def thread(x) -> str:
    """Key of the thread a request or compaction belongs to: its session, or `session/agent` for a
    subagent."""
    return f"{x['session']}/{x['agent']}" if x.get("agent") else x["session"]


def is_sub(key: str) -> bool:
    """Whether a thread key is a subagent thread's."""
    return "/" in key


def sessions(S, model=OPUS, since=SWITCH):
    """`model`'s threads since `since`: main-thread sessions and subagent threads (keyed by `thread`)
    with their requests, the sidechain requests outside any subagent file, and each thread's auto
    compactions."""
    main, side = collections.defaultdict(list), []
    for r in S["requests"].values():
        if r["t"] < since or r["model"] != model:
            continue
        if r["side"] and not r.get("agent"):
            side.append(r)
        else:
            main[thread(r)].append(r)
    comps = collections.defaultdict(list)
    for c in S["compactions"].values():
        if c["t"] >= since and c["trigger"] == "auto" and thread(c) in main:
            comps[thread(c)].append(c)
    return (
        {k: sorted(v, key=lambda r: r["t"]) for k, v in main.items()},
        side,
        {k: sorted(v, key=lambda c: c["t"]) for k, v in comps.items()},
    )


def restarts(main, comps, all_bts):
    """Where `main`'s threads restart after a compaction (the first request after each one: its
    context and write, overall medians and each thread's shrunk median) and how their context grows
    per request outside compaction boundaries (`all_bts`: every compaction of each thread)."""
    post, postw, g = [], [], []
    by_post, by_postw = collections.defaultdict(list), collections.defaultdict(list)
    for sid, rs in main.items():
        ttl = CACHE_TTL[is_sub(sid)]
        for b in (c["t"] for c in comps.get(sid, [])):
            nxt = next((r for r in rs if r["t"] > b), None)
            if nxt and nxt["t"] - b < ttl:
                post.append(ctx(nxt))
                postw.append(nxt["cw5"] + nxt["cw1"])
                by_post[sid].append(post[-1])
                by_postw[sid].append(postw[-1])
        sbts = all_bts.get(sid, ())
        for a, b in itertools.pairwise(rs):
            if any(a["t"] < bt < b["t"] for bt in sbts):
                continue
            ca, cb = ctx(a), ctx(b)
            if ca > 40e3 and -200e3 < cb - ca < 200e3:
                g.append(cb - ca)
    if not post or not g:
        return None
    m = dict(
        post=st.median(post), postw=st.median(postw), g=st.mean(g), g_med=st.median(g), ncomp_post=len(post)
    )
    m["post_s"], m["post_k"] = shrink(by_post, m["post"])
    m["postw_s"], m["postw_k"] = shrink(by_postw, m["postw"])
    return m


def measure(S, model=OPUS):
    """Summary request and post-compaction context of `model`'s threads, or None when fewer than
    MIN_COMPACTIONS main-thread compactions can be measured. Subagent threads have no cost-state, so
    the summary request is measured on main threads only (skipping sessions that also compacted a
    subagent of the same model); their restart point and growth (`sub`) are measured on their own,
    or are the main-thread ones when they have fewer than MIN_COMPACTIONS post-compaction points."""
    threads, side, comps = sessions(S, model)
    main = {k: v for k, v in threads.items() if not is_sub(k)}
    sub = {k: v for k, v in threads.items() if is_sub(k)}
    allreq = collections.defaultdict(list)
    for r in S["requests"].values():
        if r["model"] == model:
            allreq[r["session"]].append(r)
    all_bts = collections.defaultdict(list)
    for c in S["compactions"].values():
        all_bts[thread(c)].append(c["t"])
    early = {c["session"] for c in S["compactions"].values() if c["t"] < SWITCH}
    # A session's cost-state also includes its same-model subagent summary requests.
    sub_comp = {c["session"] for c in S["compactions"].values() if c.get("agent") and thread(c) in sub}
    rows = []
    for sid, cs in comps.items():
        if is_sub(sid):
            continue
        st_ = S["cost_states"].get(sid)
        mu = st_ and st_["modelUsage"].get(model)
        if not mu or sid in early or sid in sub_comp:
            continue
        rs = allreq[sid]
        tr = [
            sum(r["inp"] for r in rs),
            sum(r["cw5"] + r["cw1"] for r in rs),
            sum(r["cr"] for r in rs),
            sum(r["out"] for r in rs),
        ]
        cv = [
            mu.get(k, 0)
            for k in ("inputTokens", "cacheCreationInputTokens", "cacheReadInputTokens", "outputTokens")
        ]
        d = [a - b for a, b in zip(cv, tr, strict=True)]
        pre = sum(c["pre"] for c in cs)
        if min(d) < -1000 or not 0.85 <= d[2] / pre <= 1.1:
            continue  # resumed or restarted sessions, whose cost-state does not cover the file
        rows.append((len(cs), pre, d))
    n = sum(r[0] for r in rows)
    if n < MIN_COMPACTIONS:
        return None
    pre = sum(r[1] for r in rows)
    tot = [sum(r[2][i] for r in rows) for i in range(4)]
    m = dict(
        sessions=len(rows),
        n=n,
        inp=tot[0] / n,
        cw=tot[1] / n,
        rf=tot[2] / pre,
        out=tot[3] / n,
        out_med=st.median(r[2][3] / r[0] for r in rows),
    )
    rm = restarts(main, comps, all_bts)
    if rm is None:
        return None
    m |= rm
    rs_ = restarts(sub, comps, all_bts)
    if rs_ is None or rs_["ncomp_post"] < MIN_COMPACTIONS:
        n_sub = rs_["ncomp_post"] if rs_ else 0
        rs_ = {k: rm[k] for k in ("post", "postw", "g", "g_med")} | dict(
            ncomp_post=n_sub, post_s={}, postw_s={}, fallback=True
        )
    m["sub"] = rs_
    return m


def shrink(by: dict[str, list[float]], center: float) -> tuple[dict[str, float], float]:
    """Each session's median pulled toward `center`: (n * median + k * center) / (n + k) for a
    session with n measurements, where k = within-session / between-session variance (one-way
    ANOVA moments). Returns ({}, inf) when there is no between-session variance to use."""
    multi = [v for v in by.values() if len(v) >= 2]
    dof = sum(len(v) - 1 for v in multi)
    if not dof or len(by) < 2:
        return {}, np.inf
    within = sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in multi) / dof
    means = [np.mean(v) for v in by.values()]
    between = np.var(means, ddof=1) - within * np.mean([1 / len(v) for v in by.values()])
    if between <= 0:
        return {}, np.inf
    k = within / between
    return {s: (len(v) * st.median(v) + k * center) / (len(v) + k) for s, v in by.items()}, float(k)


def measure_all(S: Store) -> dict[str, dict]:
    """Return compaction measurements for every model with at least MIN_COMPACTIONS compactions."""
    out = {}
    for m in MODELS.values():
        M = measure(S, m)
        if M is not None:
            out[m] = M
    return out


def end(r):
    return r.get("t_end", r["t"])


def is_idle(c, prev):
    """Whether compaction `c` was an idle one: its flag, else 50-60 minutes after request `prev`."""
    if "idle" in c:
        return bool(c["idle"])
    return prev is not None and IDLE_WINDOW[0] < c["t"] - end(prev) < IDLE_WINDOW[1]


def idle_open(main, comps, seed=0):
    """Whether each session was open (and the machine awake) through each idle gap and session end,
    as {session: {request index: open}}, and the counts behind it. Subagent threads are left out:
    they are never open. Known where the context after the
    request reached the smallest real idle compaction: open if one fired, closed if not. Elsewhere
    drawn at the open rate of the known gaps (or session ends), or open when none is known."""
    opps, idle_pre = {}, []
    for sid, rs in main.items():
        if is_sub(sid):
            continue  # a subagent ends with its task: it never sits idle
        ts = [r["t"] for r in rs]
        idle_t = []
        for c in comps.get(sid, []):
            i = bisect.bisect_left(ts, c["t"])
            if is_idle(c, rs[i - 1] if i else None):
                idle_t.append(c["t"])
                if c.get("pre"):
                    idle_pre.append(c["pre"])
        o = []
        for i, r in enumerate(rs):
            nxt = rs[i + 1]["t"] if i + 1 < len(rs) else np.inf
            if nxt - end(r) > IDLE_AFTER:
                fired = any(end(r) < t < nxt for t in idle_t)
                o.append((i, "gap" if nxt < np.inf else "end", ctx(r) + r["out"], fired))
        opps[sid] = o
    cmin = min(idle_pre, default=np.inf)
    n = {k: [0, 0] for k in ("gap", "end")}  # [fired, known]
    for o in opps.values():
        for _, kind, c, fired in o:
            if fired or c >= cmin:
                n[kind][0] += fired
                n[kind][1] += 1
    rate = {k: f / m if m else 1.0 for k, (f, m) in n.items()}
    open_ = {}
    for sid, o in opps.items():
        rng = np.random.default_rng([seed, zlib.crc32(sid.encode())])
        open_[sid] = {i: fired or (c < cmin and bool(rng.random() < rate[kind])) for i, kind, c, fired in o}
    unknown = sum(c < cmin and not fired for o in opps.values() for _, _, c, fired in o)
    return open_, dict(n_idle=len(idle_pre), cmin=cmin, n=n, rate=rate, unknown=unknown)


def simulate(main, comps, trigger, M, idle=IDLE_OFF, open_=None):
    """Replay each session with compaction at `trigger` instead of where it happened, and idle
    compaction at `idle` after the gaps where `open_` has the session open. After a compaction the
    context restarts at the session's own (shrunk) post-compaction context and write when measured,
    else at the medians over all sessions. Subagent threads take theirs from `M["sub"]`, write to the
    5-minute cache and find it cold after 5 minutes. Requests are (input, write, read, output,
    5-minute write) and compactions (context read, 5-minute write)."""
    reqs, done = [], []
    for sid, rs in main.items():
        five = is_sub(sid)
        grp = M.get("sub", M) if five else M
        g, ttl = grp["g"], CACHE_TTL[five]
        bts = [c["t"] for c in comps.get(sid, [])]
        so = (open_ or {}).get(sid, {})
        post = grp["post_s"].get(sid, grp["post"])
        postw = min(grp["postw_s"].get(sid, grp["postw"]), post)
        off, prev, prevcf, idled = 0.0, None, None, False
        for i, r in enumerate(rs):
            c = ctx(r)
            cw = r["cw5"] + r["cw1"]
            if prev is not None and any(prev["t"] < b < r["t"] for b in bts):
                off = prevcf + g - c  # the real compaction does not happen here
                cw = min(cw, g)
            cf = max(c + off, min(c, SYSTEM))
            if idled:  # compacted while idle: restart where a compaction leaves the session
                off = post - c
                cf, cw = post, postw
            elif cf > trigger:
                done.append((cf - g, five))
                off = post - c
                cf, cw = post, postw
            if not idled and prev is not None and r["t"] - prev["t"] > ttl and cw > 20e3:
                cw = max(cf - SYSTEM, 0.0)  # cold cache: rewrite all of it
            else:
                cw = min(cw, max(cf - r["inp"], 0.0))
            reqs.append((r["inp"], cw, max(cf - cw - r["inp"], 0.0), r["out"], five))
            idled = bool(so.get(i)) and cf + r["out"] >= idle
            if idled:
                done.append((cf + r["out"], five))
            prev, prevcf = r, cf
    return reqs, done


def ratios(model, prompt):
    """Per-request [input, 5m write, 1h write, read, output] price ratios to Opus for prompts of
    `prompt` tokens."""
    lo, hi = (np.array(price_ratio(model, p)) for p in (0, np.inf))
    return np.where((prompt > LONG_PROMPT.get(model, (np.inf,))[0])[:, None], hi, lo)


def totals(reqs, done, M, model=OPUS):
    """Opus-equivalent token totals [input, 5m write, 1h write, read, output] of `model`'s requests
    (input, write, read, output, 5-minute write), summary requests (context read, 5-minute write)
    included. Main threads write to the 1-hour cache, subagent threads to the 5-minute one."""
    a = np.array(reqs, float).reshape(-1, 5)
    s = np.array([(M["inp"], M["cw"], M["rf"] * p, M["out"], f) for p, f in done], float).reshape(-1, 5)
    a = np.vstack([a, s])
    five = a[:, 4:5]
    t = np.hstack([a[:, :1], a[:, 1:2] * five, a[:, 1:2] * (1 - five), a[:, 2:4]])
    return (t * ratios(model, a[:, :3].sum(1))).sum(0)


def weigh(t, w):
    """Usage units of totals `t` [input, 5m write, 1h write, read, output] at weights `w`."""
    return t @ np.asarray(w, float)


def optimum(M, w, model=OPUS, use_api_ratio=True, factor=1.0):
    """T* = R + sqrt(2 g (rf R + K0 / r)): K0 is everything a compaction costs except reading the
    context, including the first request after it writing ~34K instead of reading it. Uses the
    model's base prices times `factor` when `use_api_ratio` is True, so it ignores Haiku's dearer
    prompts above 100K."""
    scale = [factor * x for x in price_ratio(model)] if use_api_ratio else [1.0] * 5
    win, cw5, cw1, cr, out = (a * b for a, b in zip(w, scale, strict=True))
    K0 = M["inp"] * win + M["cw"] * cw1 + M["out"] * out + M["postw"] * (cw1 - cr)
    return M["post"] + np.sqrt(2 * M["g"] * (M["rf"] * M["post"] + K0 / cr)), K0


GRID = sorted([60e3 + 10e3 * i for i in range(25)] + [95e3, 168e3, 400e3, 1e12])  # 95K: below Haiku's step
SHOWN = (60e3, 80e3, 100e3, 120e3, 140e3, 150e3, 160e3, 168e3, 180e3, 190e3, 200e3, 220e3, 250e3, 270e3)
SHOWN += (300e3, 400e3, 1e12)


def session_curves(main_, comps, M, model=OPUS, idles=(IDLE_OFF,), open_=None):
    """Opus-equivalent token totals [input, 5m write, 1h write, read, output] of each thread at every
    idle threshold in `idles` and trigger in GRID, shape (threads, len(idles), len(GRID), 5), or
    (threads, len(GRID), 5) for a single idle threshold. Sessions replay independently, so the
    totals of any subset or resample of them just add up."""
    A = np.empty((len(main_), len(idles), len(GRID), 5))
    for i, (sid, rs) in enumerate(main_.items()):
        never_open = not any((open_ or {}).get(sid, {}).values())
        for k, idle in enumerate(idles):
            if never_open and k:
                A[i, k] = A[i, 0]  # idle compaction never fires: the same at every threshold
                continue
            for j, t in enumerate(GRID):
                A[i, k, j] = totals(*simulate({sid: rs}, comps, t, M, idle, open_), M, model)
    return A[:, 0] if len(idles) == 1 else A


def curve(A):
    return dict(zip(GRID, A.sum(0), strict=True))


def pct(x):
    return np.percentile(x, [10, 50, 90], method="nearest")


def label(t):
    return "never" if t > 1e9 else f"{t / 1e3:.0f}K"


def idle_label(t):
    return "off" if t == IDLE_OFF else f"{t / 1e3:.0f}K"


def workload(S: Store, model: str = OPUS):
    """The model whose sessions are replayed for `model`, with its compaction measurements: the
    model itself, or its previous version, then Opus, when it has fewer than MIN_COMPACTIONS measured
    compactions."""
    for m in dict.fromkeys((model, PREVIOUS.get(model, OPUS), OPUS)):
        M = measure(S, m)
        if M is not None:
            return m, M
    raise SystemExit(
        f"fewer than {MIN_COMPACTIONS} measured auto compactions, even on Opus: nothing to replay"
    )


def _boot_weights(data_dir: Path, model: str, use_model_w: bool) -> tuple[list[list[float]], bool] | None:
    npz = data_dir / "bootstrap_log.npz"
    if npz.exists():
        d = np.load(npz)
        if use_model_w and model == MODELS["fable"] and len(d["fable_w"]) > 0:
            return [[1.0, cw5, 2.0, rd, ot] for cw5, rd, ot in d["fable_w"]], False
        if len(d["opus_w"]) > 0:
            return [[1.0, cw5, 2.0, rd, ot] for cw5, rd, ot in d["opus_w"]], True
    path = data_dir / "bootstrap.npy"
    if path.exists():
        B = np.load(path)
        return [[1.0, 1.25, 2.0, rd, ot] for rd, ot in B[:, :2]], True
    return None


def report(
    S: Store, data_dir: Path, fitted: list[float] | None = None, model: str = OPUS, idle: float = IDLE_DEFAULT
) -> None:
    """Measure compactions, then replay at every trigger in GRID, with idle compaction at `idle`,
    under fitted and API weights, under every bootstrap sample of the fit (if `fit` or `fit-log` has
    saved one), and week by week; then sweep the idle threshold over IDLE_GRID."""
    source, M = workload(S, model)
    name, src = NAMES[model], NAMES[source]
    if source != model:
        print(
            f"{name}: fewer than {MIN_COMPACTIONS} measured auto compactions of its own, so the {src}"
            f" sessions are replayed as if they ran on {name}\n"
        )
    print(
        f"summary request, from {M['sessions']} sessions / {M['n']} compactions: input {M['inp'] / 1e3:.1f}K,"
        f" cache write {M['cw'] / 1e3:.1f}K, reads {100 * M['rf']:.0f}% of the context,"
        f" output {M['out'] / 1e3:.1f}K (session median {M['out_med'] / 1e3:.1f}K)"
    )
    print(
        f"first request after compaction (n={M['ncomp_post']}): context {M['post'] / 1e3:.1f}K,"
        f" writes {M['postw'] / 1e3:.1f}K; growth per request mean {M['g'] / 1e3:.2f}K"
        f" median {M['g_med'] / 1e3:.2f}K"
    )
    if M["post_s"]:
        p = np.percentile(list(M["post_s"].values()), [10, 90])
        print(
            f"per-session post-compaction context ({len(M['post_s'])} sessions, shrunk with"
            f" k={M['post_k']:.2f}, write k={M['postw_k']:.2f}):"
            f" 10/90% {p[0] / 1e3:.1f}K / {p[1] / 1e3:.1f}K;"
            f" sessions without a measured compaction use the median"
        )
    sm = M["sub"]
    if sm.get("fallback"):
        print(
            f"subagent threads: {sm['ncomp_post']} post-compaction points (<{MIN_COMPACTIONS}),"
            f" so they restart at the main-thread medians"
        )
    else:
        print(
            f"subagent threads, first request after compaction (n={sm['ncomp_post']}):"
            f" context {sm['post'] / 1e3:.1f}K, writes {sm['postw'] / 1e3:.1f}K;"
            f" growth per request mean {sm['g'] / 1e3:.2f}K median {sm['g_med'] / 1e3:.2f}K;"
            f" {len(sm['post_s'])} threads with their own (shrunk) value"
        )
    use_model_w = fitted is None and model in FITTED_MODEL_W
    borrowed = fitted is None and model in PREVIOUS and model not in FITTED_FACTOR and not use_model_w
    factor = 1.0
    if fitted is None and not use_model_w:
        factor = FITTED_FACTOR.get(PREVIOUS[model] if borrowed else model, 1.0)
    fitted_w = list(FITTED_MODEL_W[model] if use_model_w else (FITTED_W if fitted is None else fitted))

    main_, side, comps = sessions(S, source)
    open_, io = idle_open(main_, comps)
    mains = [k for k in main_ if not is_sub(k)]
    subs = [k for k in main_ if is_sub(k)]

    def count(keys):
        return sum(len(main_[k]) for k in keys), sum(len(comps.get(k, [])) for k in keys)

    (nm, cm), (ns, cs_) = count(mains), count(subs)
    print(
        f"\nmain-thread {src} requests {nm} in {len(mains)} sessions, {cm} auto compactions"
        f" ({io['n_idle']} idle); subagent requests {ns} in {len(subs)} threads, {cs_} auto compactions"
        + (f"; {len(side)} sidechain requests outside subagent files left out" if side else "")
    )
    (gf, gk), (ef, ek) = io["n"]["gap"], io["n"]["end"]
    known = f"from {label(io['cmin'])} context" if io["n_idle"] else "none known: assumed open"
    print(
        f"idle compaction at {idle_label(idle)}: sessions open through idle gaps {gf}/{gk} and session"
        f" ends {ef}/{ek} ({known}); {io['unknown']} below that drawn at those rates"
    )
    ratio = ", ".join(f"{x:.3g}" for x in price_ratio(model))
    long_ = ""
    if model in LONG_PROMPT:
        n, p = LONG_PROMPT[model]
        long_ = f"; x{p[0] / PRICES[model][0]:.0f} that above {n / 1e3:.0f}K prompts"
    if model != OPUS and not use_model_w:
        print(f"priced as {name}: {ratio} x Opus (input, 5m write, 1h write, read, output){long_}")
        if factor != 1.0:
            print(
                f"   fitted: x{factor:.2f} that (fit-log),"
                f" {factor * price_ratio(model)[0]:.3g} x Opus per input token"
            )
    elif use_model_w:
        print(f"fitted weights are per {name} token from fit-log (API comparison still uses {name} ratios)")

    if borrowed:
        print(
            f"note: {name} has no fitted weights of its own yet; the fitted scenario borrows"
            f" {NAMES[PREVIOUS[model]]} 5.5's"
        )

    actual = [
        (r["inp"], r["cw5"] + r["cw1"], r["cr"], r["out"], is_sub(k)) for k, rs in main_.items() for r in rs
    ]
    c_pres = [(c["pre"], is_sub(k)) for k, cs in comps.items() for c in cs]
    idles = sorted({*IDLE_GRID, idle})
    ki = idles.index(idle)
    A4_api = session_curves(main_, comps, M, model, idles, open_)
    A_api = A4_api[:, ki]
    C_api = curve(A_api)
    tact_api = totals(actual, c_pres, M, model)
    if use_model_w:
        A4_fit = session_curves(main_, comps, M, OPUS, idles, open_)
        A_fit = A4_fit[:, ki]
        C_fit, tact_fit = curve(A_fit), totals(actual, c_pres, M, OPUS)
    else:
        A4_fit, A_fit = A4_api, A_api  # a fitted factor scales every category alike: percentages stay put
        C_fit, tact_fit = {t: factor * v for t, v in C_api.items()}, factor * tact_api

    scenarios = [
        ("fitted", fitted_w, C_fit, tact_fit, not use_model_w, name if use_model_w else "Opus", factor),
        ("API", API_W, C_api, tact_api, True, "Opus", 1.0),
    ]
    for wname, w, C_use, tact_use, use_api, unit, f in scenarios:
        T, K0 = optimum(M, w, model, use_api_ratio=use_api, factor=f)
        cost = {t: weigh(v, w) for t, v in C_use.items()}
        best = min(cost, key=cost.get)
        print(f"\n{wname} weights per {unit} token (input, 5m write, 1h write, read, output) = {w}")
        print(
            f"   one compaction costs {K0 / 1e3:.0f}K units + reading the context;"
            f" analytic optimum {T / 1e3:.0f}K trigger = {(T + 33e3) / 1e3:.0f}K window"
            + (
                f" (at the price below {LONG_PROMPT[model][0] / 1e3:.0f}K)"
                if use_api and model in LONG_PROMPT
                else ""
            )
        )
        actual_units = weigh(tact_use, w)
        print(
            f"   actual {actual_units / 1e6:.1f}M units; replay at 168K {cost[168e3] / 1e6:.1f}M"
            f" ({100 * (cost[168e3] / actual_units - 1):+.1f}% vs actual, the simulator's error at the"
            f" trigger in use)"
        )
        for t in SHOWN:
            print(
                f"   trigger {label(t):>6s} (window {label(t + 33e3) if t < 1e9 else '-':>5s}):"
                f" {100 * (cost[t] / cost[best] - 1):+5.1f}% vs best ({label(best)})"
            )

    # Weight and session uncertainty: each bootstrap sample of the fit with its own resample of
    # parent sessions (each session drawn together with its subagent threads).
    boot = _boot_weights(data_dir, model, use_model_w) if fitted is None else None
    if boot is not None:
        ws_boot, boot_api = boot
        A_b = A4_api if boot_api and use_model_w else A4_fit
        flat = A_b.reshape(len(A_b), -1)
        by_sess: dict[str, list[int]] = collections.defaultdict(list)
        for i, k in enumerate(main_):
            by_sess[k.partition("/")[0]].append(i)
        sess_flat = np.array([flat[ix].sum(0) for ix in by_sess.values()])
        n = len(sess_flat)
        rng = np.random.default_rng(0)
        i168, i200, i270 = (GRID.index(t) for t in (168e3, 200e3, 270e3))
        opt, pen, opt_idle, pen_idle = [], [], [], []
        for w_b in ws_boot:
            tot = (np.bincount(rng.integers(0, n, n), minlength=n) @ sess_flat).reshape(
                len(idles), len(GRID), 5
            )
            cost4 = weigh(tot, w_b)
            cost = cost4[ki]
            b = int(np.argmin(cost))
            opt.append(GRID[b])
            pen.append([100 * (cost[i] / cost[b] - 1) for i in (i168, i200, i270)])
            bi, _ = np.unravel_index(np.argmin(cost4), cost4.shape)
            opt_idle.append(idles[bi])
            pen_idle.append(100 * (cost.min() / cost4.min() - 1))
        pen = np.array(pen)
        print(
            f"\nover {len(ws_boot)} bootstrap draws (fitted weights and sessions resampled together):"
            f" optimum trigger 10/50/90% = {' / '.join(label(x) for x in pct(opt))}"
        )
        for k, name in enumerate(("168K", "200K", "270K (300K window)")):
            print(f"   cost of {name} over the optimum: {' / '.join(f'{x:.1f}%' for x in pct(pen[:, k]))}")
        print(
            f"   best idle threshold (with the trigger) 10/50/90% ="
            f" {' / '.join(map(idle_label, pct(opt_idle)))};"
            f" cost of {idle_label(idle)} at its best trigger over that:"
            f" {' / '.join(f'{x:.1f}%' for x in pct(pen_idle))}"
        )

    def best_line(keys):
        """Best trigger of the threads `keys` under the fitted weights, and a few triggers against it."""
        keys = set(keys)
        cost = {
            t: weigh(v, fitted_w)
            for t, v in curve(A_fit[[i for i, k in enumerate(main_) if k in keys]]).items()
        }
        best = min(cost, key=cost.get)
        return f"best {label(best)}; " + "  ".join(
            f"{label(t)} {100 * (cost[t] / cost[best] - 1):+.1f}%"
            for t in (130e3, 150e3, 168e3, 200e3, 270e3)
        )

    # Main threads and subagent threads apart: one setting per model covers both.
    print("\nby thread kind, fitted weights:")
    for kind, keys in (("main", mains), ("subagent", subs)):
        if keys:
            print(f"   {kind} ({len(keys)} threads): {best_line(keys)}")

    # Stability: threads grouped by the week they started.
    print("\nby week the thread started, fitted weights:")
    max_t = max((rs[0]["t"] for rs in main_.values()), default=SWITCH)
    k = 0
    while SWITCH + k * WEEK <= max_t:
        a, b = SWITCH + k * WEEK, SWITCH + (k + 1) * WEEK
        k += 1
        week = [s for s, rs in main_.items() if a <= rs[0]["t"] < b]
        if week:
            print(f"   {dt.datetime.fromtimestamp(a):%m-%d} ({len(week)} threads): {best_line(week)}")

    # Idle threshold: every threshold in IDLE_GRID against the triggers, relative to the joint best.
    cols = (150e3, 168e3, 180e3, 200e3, 220e3)
    for wname, w, A4 in (("fitted", fitted_w, A4_fit), ("API", API_W, A4_api)):
        cost4 = weigh(A4.sum(0), w)
        bi, bj = np.unravel_index(np.argmin(cost4), cost4.shape)
        print(
            f"\nidle threshold, {wname} weights:"
            f" best {idle_label(idles[bi])} with a {label(GRID[bj])} trigger"
        )
        if wname == "API":
            continue
        print("   idle    " + "".join(f"{label(t):>8s}" for t in cols) + "   best trigger")
        for k, t_idle in enumerate(idles):
            row = 100 * (cost4[k] / cost4[bi, bj] - 1)
            print(
                f"   {idle_label(t_idle):>5s}  "
                + "".join(f"{row[GRID.index(t)]:+7.1f}%" for t in cols)
                + f"   {label(GRID[int(np.argmin(row))])} ({row.min():+.1f}%)"
            )
