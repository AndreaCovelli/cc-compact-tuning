import datetime as dt

import pytest
from conftest import T0, assistant, request, write_jsonl

from cc_compact_tuning import cli, fit_log, replay, store, windows


def test_collect_reads_its_paths_from_the_environment(tmp_path, monkeypatch, capsys):
    write_jsonl(tmp_path / "projects" / "p" / "s.jsonl", [assistant("m1", T0, out=7)])
    monkeypatch.setenv("CC_TUNING_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("CC_TUNING_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CC_TUNING_RATE_LOG", str(tmp_path / "missing.tsv"))

    cli.main(["collect"])

    assert "requests: 1 (+1)" in capsys.readouterr().out
    assert store.load(tmp_path / "data" / "store.json.gz")["requests"]["m1"]["out"] == 7


def test_replay_takes_the_model_by_its_short_name(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        replay, "report", lambda st, d, w, model, idle: seen.update(model=model, w=w, idle=idle)
    )
    monkeypatch.setenv("CC_TUNING_DATA_DIR", "/nonexistent")
    cli.main(["replay", "--model", "fable"])
    assert seen["model"] == "claude-fable-5-2" and seen["w"] is None and seen["idle"] == 200_000


@pytest.mark.parametrize(("arg", "idle"), [("130000", 130_000), ("50000", 100_000), ("0", replay.IDLE_OFF)])
def test_replay_idle_threshold_follows_claude_code(monkeypatch, arg, idle):
    seen = {}
    monkeypatch.setattr(replay, "report", lambda st, d, w, model, idle: seen.update(idle=idle))
    monkeypatch.setenv("CC_TUNING_DATA_DIR", "/nonexistent")
    cli.main(["replay", "--idle-threshold", arg])
    assert seen["idle"] == idle


def test_fit_log_step_is_local_midnight_of_the_date(monkeypatch):
    seen = {}
    monkeypatch.setattr(fit_log, "report", lambda *a: seen.update(step=a[-1]))
    monkeypatch.setenv("CC_TUNING_DATA_DIR", "/nonexistent")
    cli.main(["fit-log", "--step", "2026-12-11"])
    assert seen["step"] == dt.datetime(2026, 12, 11).timestamp()
    cli.main(["fit-log"])
    assert seen["step"] is None


def test_models_without_prices_are_reported(tmp_path, empty_store, monkeypatch, capsys):
    models = ["claude-opus-5-7", "claude-opus-5-7", "claude-opus-5-6", "claude-sonnet-5-5-20261101", None]
    empty_store["requests"] = {str(i): request(T0 + i, m) for i, m in enumerate(models)}
    store.save(empty_store, tmp_path / "store.json.gz")
    monkeypatch.setenv("CC_TUNING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CC_TUNING_PROJECTS_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("CC_TUNING_RATE_LOG", str(tmp_path / "missing.tsv"))
    monkeypatch.setattr(windows, "report", lambda *a: None)
    for cmd in ("windows", "collect"):
        cli.main([cmd])
        err = capsys.readouterr().err
        assert err.count("warning:") == 1 and "claude-opus-5-7 (2 requests)" in err
