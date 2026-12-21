import itertools
import re

import numpy as np
import pytest
from conftest import request

from cc_compact_tuning import replay, store

M = dict(g=2e3, post=40e3, postw=30e3, inp=3.5e3, cw=1e3, rf=0.97, out=6e3, post_s={}, postw_s={})


def growing_session(n=100, start=20e3):
    """One session whose context grows 2K per request, cache hits all the way."""
    return {"s": [request(60.0 * i, cr=start + 2e3 * i, cw1=2e3, out=500) for i in range(n)]}


def test_replay_compacts_when_the_context_crosses_the_trigger():
    reqs, done = replay.simulate(growing_session(), {}, 100e3, M)
    assert len(done) == 2
    assert max(cw + cr for _, cw, cr, _, _ in reqs) <= 100e3 + M["g"]


def test_never_compacting_matches_the_transcript():
    s = growing_session()
    reqs, done = replay.simulate(s, {}, 1e12, M)
    assert done == [] and [(cw, cr) for _, cw, cr, _, _ in reqs] == [(r["cw1"], r["cr"]) for r in s["s"]]


def test_real_compactions_are_replaced_by_continued_growth():
    s = {"s": [request(0, cr=150e3, cw1=2e3), request(120, cr=40e3, cw1=30e3)]}
    comps = {"s": [dict(t=60)]}
    reqs, done = replay.simulate(s, comps, 1e12, M)
    assert done == [] and reqs[1][1] + reqs[1][2] == 152e3 + M["g"]


def test_optimum_trigger_falls_as_cache_reads_get_dearer():
    cheap, _ = replay.optimum(M, [1, 1.25, 2, 0.01, 5])
    dear, _ = replay.optimum(M, [1, 1.25, 2, 0.1, 5])
    assert M["post"] < dear < cheap


HAIKU, FABLE = "claude-haiku-5-5", "claude-fable-5-2"


def test_haiku_prompts_above_100k_cost_five_times_as_much():
    small = replay.totals([(0, 0, 90e3, 0, 0)], [], M, HAIKU)
    big = replay.totals([(0, 0, 110e3, 0, 0)], [], M, HAIKU)
    assert small[3] == pytest.approx(90e3 * 0.05) and big[3] == pytest.approx(110e3 * 0.25)


def test_summary_requests_are_priced_by_the_context_they_read():
    t = replay.totals([], [(150e3, False)], M, HAIKU)  # reads 145.5K: the long rate
    assert t == pytest.approx([M["inp"] * 0.125, 0, M["cw"] * 0.125, 0.97 * 150e3 * 0.25, M["out"] * 0.125])


def test_fable_compacts_later_than_opus_as_its_reads_are_relatively_cheaper():
    w = [1, 1.25, 2, 0.05, 5]
    opus, _ = replay.optimum(M, w)
    fable, _ = replay.optimum(M, w, FABLE)
    assert fable > opus


def compacting_store(model, n=3):
    """`n` sessions of `model` that grow to 150K, compact and go on, with matching cost-state."""
    S = store.empty()
    for k in range(n):
        sid, t0 = f"s{k}", replay.SWITCH + 3600 * k
        rs = [request(t0 + 60 * i, model, cr=50e3 + 2e3 * i, cw1=2e3, out=500) for i in range(51)]
        rs.append(request(t0 + 60 * 51, model, cr=10e3, cw1=35e3, out=500))
        for i, r in enumerate(rs):
            S["requests"][f"{sid}-{i}"] = r | dict(session=sid)
        pre = 152e3
        S["compactions"][sid] = dict(t=t0 + 60 * 50 + 30, session=sid, agent=None, trigger="auto", pre=pre)
        S["cost_states"][sid] = dict(
            modelUsage={
                model: dict(
                    inputTokens=sum(r["inp"] for r in rs) + 3500,
                    cacheCreationInputTokens=sum(r["cw1"] for r in rs) + 1000,
                    cacheReadInputTokens=sum(r["cr"] for r in rs) + 0.97 * pre,
                    outputTokens=sum(r["out"] for r in rs) + 6000,
                )
            }
        )
    return S


def test_a_model_with_enough_compactions_replays_its_own_sessions(monkeypatch):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    S = compacting_store(FABLE)
    source, m = replay.workload(S, FABLE)
    assert source == FABLE and m["n"] == 3 and m["inp"] == pytest.approx(3500)
    assert m["rf"] == pytest.approx(0.97) and m["post"] == 45e3


def test_a_model_without_compactions_falls_back_to_the_opus_sessions(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    S = compacting_store(replay.OPUS)
    assert replay.workload(S, HAIKU)[0] == replay.OPUS
    replay.report(S, tmp_path, model=HAIKU)
    out = capsys.readouterr().out
    assert "Opus sessions are replayed as if they ran on Haiku" in out and "x5 that above 100K" in out


def test_nothing_to_replay_without_compactions():
    with pytest.raises(SystemExit):
        replay.workload(store.empty(), FABLE)


def test_exact_optimum_formula_multiplies_rf_by_post():
    w = [1, 1.25, 2, 0.05, 5]
    T, K0 = replay.optimum(M, w)
    expected = M["post"] + (2 * M["g"] * (M["rf"] * M["post"] + K0 / 0.05)) ** 0.5
    assert T == pytest.approx(expected)


def test_simulate_clamps_negative_cf_and_shrinks_cold_cache_cw():
    # Simulate a large manual compaction / rewind making c + off < 0, plus a 2h gap triggering cold cache
    s = {
        "s": [
            request(0, cr=150e3, cw1=2e3),
            request(
                100, cr=10e3, cw1=35e3
            ),  # triggers counterfactual compaction at >100K -> off = post - 45K
            request(200, cr=5e3, cw1=1e3),  # c + off = 6K + (40K - 45K) = 1K < SYSTEM
            request(5000, cr=10e3, cw1=30e3),  # gap > 3600 & cw > 20e3: cold cache, cf must stay >= SYSTEM
        ]
    }
    reqs, _ = replay.simulate(s, {}, 100e3, M)
    for inp, cw, cr, _, _ in reqs:
        assert inp + cw + cr >= 0
        assert cw >= 0 and cr >= 0


def test_measure_includes_negative_non_compaction_deltas_in_g(monkeypatch):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    S = compacting_store(replay.OPUS, n=3)
    # Add a microcompaction drop of -10K inside s0 (no compaction boundary between idx 10 and 11)
    for i in range(11, 51):
        S["requests"][f"s0-{i}"]["cr"] -= 10_000
    S["cost_states"]["s0"]["modelUsage"][replay.OPUS]["cacheReadInputTokens"] -= 40 * 10_000
    m = replay.measure(S, replay.OPUS)
    assert m is not None and m["g"] < 2000


def test_discrete_pct_does_not_interpolate_never():
    vals = [180e3] * 85 + [1e12] * 15
    assert replay.pct(vals)[2] == 1e12


def test_report_uses_fitted_model_weights_when_configured(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    monkeypatch.setitem(replay.FITTED_MODEL_W, FABLE, [1.0, 1.9, 2.0, 0.04, 7.0])
    S = compacting_store(FABLE)
    replay.report(S, tmp_path, fitted=None, model=FABLE)
    out = capsys.readouterr().out
    assert "fitted weights are per Fable token from fit-log" in out
    assert "fitted weights per Fable token" in out


def test_weekly_loop_covers_more_than_three_weeks(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    S = compacting_store(replay.OPUS, n=3)
    # Add a session 4 weeks after SWITCH
    t_late = replay.SWITCH + 29 * 86400
    S["requests"]["late-0"] = request(t_late, cr=50e3, cw1=2e3, out=500) | dict(session="late")
    S["requests"]["late-1"] = request(t_late + 60, cr=52e3, cw1=2e3, out=500) | dict(session="late")
    replay.report(S, tmp_path, fitted=[1, 1.25, 2, 0.03, 5], model=replay.OPUS)
    out = capsys.readouterr().out
    assert len(re.findall(r"^ +\d\d-\d\d \(\d+ threads\): best", out, re.M)) >= 2


def test_shrink_pulls_sessions_with_few_compactions_toward_the_center():
    by = {"a": [60e3, 62e3, 58e3, 61e3], "b": [40e3, 41e3, 39e3, 40e3], "one": [80e3], "c": [50e3, 51e3]}
    s, k = replay.shrink(by, 50e3)
    assert 0 < k < 1
    assert abs(s["a"] - 60.5e3) < abs(s["one"] - 80e3)  # four compactions are trusted more than one
    assert 50e3 < s["one"] < 80e3 and 40e3 <= s["b"] < 41e3


def test_shrink_falls_back_to_the_center_without_between_session_variance():
    assert replay.shrink({"a": [40e3, 50e3], "b": [50e3, 40e3]}, 45e3) == ({}, np.inf)
    assert replay.shrink({"a": [40e3]}, 40e3) == ({}, np.inf)


def test_simulate_restarts_each_session_at_its_own_post_compaction_context():
    s = growing_session() | {"t": growing_session()["s"]}
    m = M | dict(post_s={"s": 70e3}, postw_s={"s": 90e3})  # a write above the context is capped by it
    reqs, _ = replay.simulate(s, {}, 100e3, m)

    def restarts(rr):  # (context, write) of each request right after a simulated compaction
        return [(b[1] + b[2], b[1]) for a, b in itertools.pairwise(rr) if b[1] + b[2] < a[1] + a[2]]

    own, other = restarts(reqs[:100]), restarts(reqs[100:])
    assert set(own) == {(70e3, 70e3)} and set(other) == {(M["post"], M["postw"])}
    assert len(own) > len(other)  # restarting higher, it reaches the trigger again sooner


def test_measure_skips_per_session_values_without_repeat_compactions(monkeypatch):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    S = compacting_store(replay.OPUS, n=4)
    for k, after in enumerate((20e3, 30e3, 60e3, 70e3)):
        S["requests"][f"s{k}-51"]["cr"] = after - 35e3 if after > 35e3 else 0
        S["requests"][f"s{k}-51"]["cw1"] = min(after, 35e3)
    m = replay.measure(S, replay.OPUS)
    assert m["post"] == pytest.approx(45e3)
    assert m["post_s"] == {} and m["post_k"] == np.inf  # one compaction per session: no within variance


SONNET = "claude-sonnet-5-5"


def test_a_fitted_factor_scales_the_compaction_cost_but_not_the_optimum():
    w = [1, 1.25, 2, 0.05, 5]
    T1, K1 = replay.optimum(M, w, SONNET)
    T2, K2 = replay.optimum(M, w, SONNET, factor=1.5)
    assert T2 == pytest.approx(T1) and K2 == pytest.approx(1.5 * K1)


def test_report_prices_sonnet_with_its_fitted_factor_in_the_fitted_scenario(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    monkeypatch.setattr(replay, "FITTED_W", list(replay.API_W))  # same weights in both scenarios
    monkeypatch.setitem(replay.FITTED_FACTOR, SONNET, 2.0)
    replay.report(compacting_store(replay.OPUS), tmp_path, model=SONNET)
    out = capsys.readouterr().out
    assert "fitted: x2.00 that (fit-log), 1 x Opus per input token" in out
    fit, api = (float(x) for x in re.findall(r"one compaction costs (\d+)K", out))
    assert fit == pytest.approx(2 * api, abs=1)
    fit_best, api_best = re.findall(r"vs best \((\w+)\)", out)[:: len(replay.SHOWN)]
    assert fit_best == api_best


def test_explicit_weights_do_not_apply_the_fitted_factor(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    replay.report(compacting_store(replay.OPUS), tmp_path, fitted=list(replay.API_W), model=SONNET)
    out = capsys.readouterr().out
    assert "fitted: x" not in out
    fit, api = (float(x) for x in re.findall(r"one compaction costs (\d+)K", out))
    assert fit == api


def test_session_totals_add_up_to_the_whole_replay():
    main_ = growing_session(100) | {
        "t": [request(7200 + 60.0 * i, cr=20e3 + 2e3 * i, cw1=2e3) for i in range(80)]
    }
    A = replay.session_curves(main_, {}, M)
    assert A.shape == (2, len(replay.GRID), 5)
    for j, t in enumerate(replay.GRID):
        assert A.sum(0)[j] == pytest.approx(replay.totals(*replay.simulate(main_, {}, t, M), M))


def test_report_bootstraps_weights_and_sessions_together_and_prints_the_simulator_gap(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    np.savez(
        tmp_path / "bootstrap_log.npz",
        opus_w=np.array([[2.0, 0.036, 7.0], [2.2, 0.04, 8.0]]),
        fable_w=np.empty((0, 3)),
    )
    replay.report(compacting_store(replay.OPUS), tmp_path, model=replay.OPUS)
    out = capsys.readouterr().out
    assert "over 2 bootstrap draws (fitted weights and sessions resampled together)" in out
    assert "cost of 200K over the optimum" in out
    assert re.search(r"% vs actual, the simulator's error", out)


def idle_session():
    """Grows to 152K, idles 2 hours, then goes on: one idle gap and a session end."""
    rs = [request(60.0 * i, cr=130e3 + 2e3 * i, cw1=2e3, out=500) for i in range(11)]
    rs.append(request(600 + 7200, cr=10e3, cw1=142e3, out=500))  # cold cache: rewrites it all
    return {"s": rs}


def test_a_compaction_is_idle_by_its_flag_else_by_the_time_since_the_last_request():
    prev = request(0)
    assert replay.is_idle(dict(t=10, idle=True), prev) and not replay.is_idle(dict(t=3300, idle=False), prev)
    assert replay.is_idle(dict(t=3300), prev) and not replay.is_idle(dict(t=600), prev)
    assert not replay.is_idle(dict(t=3300), None)


def test_an_open_session_compacts_while_idle_instead_of_rewriting_the_cold_cache():
    s = idle_session()
    cold, done = replay.simulate(s, {}, 1e12, M, idle=100e3, open_={"s": {10: False}})
    assert done == [] and cold[11][1] == pytest.approx(152e3 - replay.SYSTEM)
    warm, done = replay.simulate(s, {}, 1e12, M, idle=100e3, open_={"s": {10: True}})
    assert done == [(152e3 + 500, False)]  # the summary reads the context the idle session was left with
    assert (warm[11][1], warm[11][1] + warm[11][2]) == (M["postw"], M["post"])
    below, done = replay.simulate(s, {}, 1e12, M, idle=160e3, open_={"s": {10: True}})
    assert done == [] and below == cold


def test_an_idle_compaction_at_a_session_end_only_costs_its_summary():
    s = {"s": idle_session()["s"][:11]}
    reqs, done = replay.simulate(s, {}, 1e12, M, idle=100e3, open_={"s": {10: True}})
    assert done == [(152e3 + 500, False)] and reqs == replay.simulate(s, {}, 1e12, M)[0]


def test_open_state_is_known_from_real_idle_compactions_and_drawn_below_them():
    fired = idle_session()["s"]  # idle compaction at 150.5K fires in its gap
    closed = [request(r["t"], cr=r["cr"] + 10e3, cw1=r["cw1"], out=500) for r in fired]  # 160K, no compaction
    low = [request(60.0 * i, cr=50e3, out=500) for i in range(3)]  # ends at 50K: unknown
    main_ = {"a": fired, "b": closed, "c": low}
    comps = {"a": [dict(t=600 + 3300, pre=150_500, idle=True)]}
    open_, io = replay.idle_open(main_, comps)
    assert io["cmin"] == 150_500 and io["n"] == {"gap": [1, 2], "end": [0, 2]} and io["unknown"] == 1
    assert open_["a"] == {10: True, 11: False} and open_["b"] == {10: False, 11: False}
    assert open_["c"] == {2: False}  # drawn at the session-end rate, 0/2
    assert replay.idle_open(main_, comps)[0] == open_  # the same draws every run


def test_without_real_idle_compactions_every_session_is_assumed_open():
    open_, io = replay.idle_open(idle_session(), {})
    assert (
        io["n_idle"] == 0 and io["rate"] == {"gap": 1.0, "end": 1.0} and open_ == {"s": {10: True, 11: True}}
    )


def test_session_curves_sweep_idle_thresholds():
    main_ = idle_session() | {"t": [request(0, cr=50e3)]}
    open_ = {"s": {10: True, 11: True}, "t": {0: False}}
    idles = (120e3, 160e3, replay.IDLE_OFF)
    A = replay.session_curves(main_, {}, M, idles=idles, open_=open_)
    assert A.shape == (2, 3, len(replay.GRID), 5)
    assert (A[1, 0] == A[1, 2]).all() and not (A[0, 0] == A[0, 2]).all()
    for k, idle in enumerate(idles):
        assert A[:, k].sum(0)[-1] == pytest.approx(
            replay.totals(*replay.simulate(main_, {}, 1e12, M, idle, open_), M)
        )


def test_report_sweeps_the_idle_threshold(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    replay.report(compacting_store(replay.OPUS), tmp_path, fitted=list(replay.API_W), idle=130e3)
    out = capsys.readouterr().out
    assert "idle compaction at 130K: sessions open through idle gaps" in out
    assert re.search(r"idle threshold, fitted weights: best \w+ with a \w+ trigger", out)
    assert re.search(r"^ +off +[+-]", out, re.M) and re.search(r"^ +130K +[+-]", out, re.M)


def subagent_store(model=replay.OPUS, n_sub=3, parent="s_sub"):
    """`compacting_store` plus `n_sub` subagent threads of `parent` that grow to 150K, compact and
    restart at 30K with a 20K write."""
    S = compacting_store(model)
    for k in range(n_sub):
        aid, t0 = f"a{k}", replay.SWITCH + 600 * k
        rs = [request(t0 + 10 * i, model, cr=50e3 + 2e3 * i, cw5=2e3, out=500) for i in range(51)]
        rs.append(request(t0 + 10 * 51, model, cr=10e3, cw5=20e3, out=500))
        for i, r in enumerate(rs):
            S["requests"][f"{aid}-{i}"] = r | dict(session=parent, agent=aid, side=True)
        c = dict(t=t0 + 10 * 50 + 5, session=parent, agent=aid, trigger="auto", pre=152e3)
        S["compactions"][aid] = c
    return S


def test_sessions_key_subagent_threads_by_session_and_agent():
    main_, side, comps = replay.sessions(subagent_store(n_sub=2))
    assert set(main_) == {"s0", "s1", "s2", "s_sub/a0", "s_sub/a1"} and side == []
    assert len(main_["s0"]) == len(main_["s_sub/a0"]) == 52 and [c["agent"] for c in comps["s_sub/a1"]] == [
        "a1"
    ]
    assert replay.is_sub("s_sub/a0") and not replay.is_sub("s0")


def test_subagent_writes_are_priced_as_5_minute_writes():
    t = replay.totals([(0, 1e3, 0, 0, False), (0, 3e3, 0, 0, True)], [(0, True)], M)
    assert t[1] == pytest.approx(3e3 + M["cw"]) and t[2] == pytest.approx(1e3)


def test_a_subagent_cache_goes_cold_after_5_minutes():
    rs = [request(0, cr=50e3, cw1=2e3), request(400, cr=30e3, cw1=22e3)]
    for key, cold in (("s", False), ("s/a", True)):
        reqs, _ = replay.simulate({key: rs}, {}, 1e12, M)
        assert reqs[1][1] == pytest.approx(52e3 - replay.SYSTEM if cold else 22e3) and reqs[1][4] == cold


def test_subagent_threads_restart_at_their_own_medians_when_measured(monkeypatch):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    m = replay.measure(subagent_store(), replay.OPUS)
    assert m["n"] == 3 and m["post"] == 45e3  # the summary request is measured on main threads only
    assert m["sub"]["post"] == 30e3 and m["sub"]["postw"] == 20e3 and "fallback" not in m["sub"]
    reqs, done = replay.simulate(
        {"s0/a0": [request(10 * i, cr=50e3 + 2e3 * i, cw5=2e3) for i in range(51)]}, {}, 100e3, m
    )
    assert done and all(five for _, five in done)
    assert (30e3, 20e3) in {(r[1] + r[2], r[1]) for r in reqs}


def test_subagent_threads_fall_back_to_main_thread_medians_with_few_compactions(monkeypatch):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    m = replay.measure(subagent_store(n_sub=2), replay.OPUS)
    sub = m["sub"]
    assert sub["fallback"] and sub["ncomp_post"] == 2 and sub["post_s"] == {}
    assert (sub["post"], sub["postw"], sub["g"]) == (m["post"], m["postw"], m["g"])


def test_subagent_threads_never_compact_while_idle():
    open_, io = replay.idle_open({"s/a": idle_session()["s"]}, {})
    assert open_ == {} and io["unknown"] == 0


def test_report_splits_the_best_trigger_by_thread_kind(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    replay.report(subagent_store(), tmp_path, fitted=list(replay.API_W))
    out = capsys.readouterr().out
    assert "subagent threads, first request after compaction (n=3)" in out
    assert "requests 156 in 3 sessions, 3 auto compactions" in out
    assert "in 3 threads, 3 auto compactions" in out
    assert re.search(r"^ +main \(3 threads\): best \w+", out, re.M)
    assert re.search(r"^ +subagent \(3 threads\): best \w+", out, re.M)


def test_restarts_uses_cache_ttl_per_thread_kind():
    def thread_reqs(gap):
        return [
            request(0, cr=50e3, cw1=2e3),
            request(60, cr=52e3, cw1=2e3),
            request(100 + gap, cr=10e3, cw1=20e3),
        ]

    comps = {"s": [dict(t=100)], "s/a": [dict(t=100)], "s/b": [dict(t=100)]}
    bts = {k: [100] for k in comps}
    # A 400s gap is warm for a main thread (1h cache) but cold for a subagent (5m cache).
    assert replay.restarts({"s": thread_reqs(400)}, comps, bts)["ncomp_post"] == 1
    assert replay.restarts({"s/a": thread_reqs(400)}, comps, bts) is None
    assert replay.restarts({"s/b": thread_reqs(250)}, comps, bts)["ncomp_post"] == 1


def test_measure_skips_sessions_with_same_model_subagent_compactions(monkeypatch):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    S = compacting_store(replay.OPUS, n=4)
    # Attach a same-model subagent compaction to s0 and pollute s0's cost-state with its summary.
    t0 = replay.SWITCH + 600
    sub0_rs = [
        request(t0, cr=148e3, cw5=2e3),
        request(t0 + 5, cr=150e3, cw5=2e3),
        request(t0 + 20, cr=10e3, cw5=20e3),
    ]
    for i, r in enumerate(sub0_rs):
        S["requests"][f"sub0-{i}"] = r | dict(session="s0", agent="a0", side=True)
    S["compactions"]["sub0"] = dict(t=t0 + 10, session="s0", agent="a0", trigger="auto", pre=152e3)
    mu = S["cost_states"]["s0"]["modelUsage"][replay.OPUS]
    mu["inputTokens"] += sum(r["inp"] for r in sub0_rs) + 50_000
    mu["cacheCreationInputTokens"] += sum(r["cw5"] for r in sub0_rs)
    mu["cacheReadInputTokens"] += sum(r["cr"] for r in sub0_rs) + 10_000
    mu["outputTokens"] += sum(r["out"] for r in sub0_rs) + 50_000
    # A different-model subagent compaction on s1 does not affect Opus's modelUsage, so s1 stays.
    for i, r in enumerate(
        [request(t0, FABLE, cr=150e3, cw5=2e3), request(t0 + 20, FABLE, cr=10e3, cw5=20e3)]
    ):
        S["requests"][f"sub1-{i}"] = r | dict(session="s1", agent="a1", side=True)
    S["compactions"]["sub1"] = dict(t=t0 + 10, session="s1", agent="a1", trigger="auto", pre=152e3)

    m = replay.measure(S, replay.OPUS)
    assert m["sessions"] == 3 and m["n"] == 3
    assert m["inp"] == pytest.approx(3500) and m["out"] == pytest.approx(6000)
    assert m["ncomp_post"] == 4 and m["sub"]["ncomp_post"] == 1


def test_report_bootstrap_clusters_subagent_threads_with_parent_session(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 1)
    S = compacting_store(replay.OPUS, n=1)
    # Add a long subagent thread to s0 whose preferred trigger differs from s0's main thread.
    t0 = replay.SWITCH + 100
    mu = S["cost_states"]["s0"]["modelUsage"][replay.OPUS]
    for i in range(150):
        r = request(t0 + 10 * i, cr=50e3 + 2e3 * i, cw5=2e3, out=500)
        S["requests"][f"sub-{i}"] = r | dict(session="s0", agent="a0", side=True)
        mu["inputTokens"] += r["inp"]
        mu["cacheCreationInputTokens"] += r["cw5"]
        mu["cacheReadInputTokens"] += r["cr"]
        mu["outputTokens"] += r["out"]
    np.savez(
        tmp_path / "bootstrap_log.npz",
        opus_w=np.tile([2.0, 0.036, 7.0], (20, 1)),
        fable_w=np.empty((0, 3)),
    )
    replay.report(S, tmp_path, model=replay.OPUS)
    out = capsys.readouterr().out
    # Main and subagent threads prefer different triggers, yet all 20 draws share one parent session.
    kinds = dict(re.findall(r"^ +(main|subagent) \(\d+ threads\): best (\w+)", out, re.M))
    assert kinds["main"] != kinds["subagent"]
    m = re.search(r"optimum trigger 10/50/90% = (\w+) / (\w+) / (\w+)", out)
    assert m and len(set(m.groups())) == 1


def test_5_6_replays_apart_from_5_5_and_borrows_its_weights_until_fitted(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "MIN_COMPACTIONS", 3)
    new = "claude-sonnet-5-6"
    S = compacting_store(SONNET)
    assert replay.workload(S, new)[0] == SONNET  # no sessions of its own: its 5.5 version's
    monkeypatch.setitem(replay.FITTED_FACTOR, SONNET, 1.5)
    replay.report(S, tmp_path, model=new)
    out = capsys.readouterr().out
    assert "so the Sonnet sessions are replayed as if they ran on Sonnet 5.6" in out
    assert "Sonnet 5.6 has no fitted weights of its own yet" in out and "fitted: x1.50" in out

    own = compacting_store(new)
    assert replay.workload(own, new)[0] == new
    assert replay.sessions(own, SONNET)[0] == {}
    monkeypatch.setitem(replay.FITTED_FACTOR, new, 1.2)
    replay.report(own, tmp_path, model=new)
    out = capsys.readouterr().out
    assert "no fitted weights" not in out and "fitted: x1.20" in out
