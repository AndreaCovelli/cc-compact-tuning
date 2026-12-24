import pytest
from conftest import request

from cc_compact_tuning.pricing import PROMOTIONS, model_factor, promotion, row


def test_opus_is_the_unit():
    assert model_factor(request(0)) == [1.0] * 5


def test_other_models_at_their_list_price_ratio():
    assert model_factor(request(0, "claude-sonnet-5-5")) == [0.5] * 5
    assert model_factor(request(0, "claude-fable-5-2")) == [2.0, 2.0, 2.0, 1.0, 2.0]  # same read price


def test_5_6_models_cost_what_5_5_does_but_count_in_their_own_rows():
    models = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5-6", "claude-sonnet-5-6")
    assert [model_factor(request(0, m))[0] for m in models] == [1.0, 0.5, 1.0, 0.5]
    assert [row(request(0, m)) for m in models] == [0, 1, 3, 4]


def test_haiku_long_prompts_use_the_long_rate():
    short = model_factor(request(0, "claude-haiku-5-5", cr=90_000))
    long = model_factor(request(0, "claude-haiku-5-5", cr=120_000))
    assert short[0] == pytest.approx(0.025) and long[0] == pytest.approx(0.125)


def test_fast_mode_doubles_and_unknown_models_fall_back():
    assert model_factor(request(0) | dict(speed="fast")) == [2.0] * 5
    assert model_factor(request(0, "claude-sonnet-5-5-20261101")) == [0.5] * 5
    assert model_factor(request(0, "something-else")) == [1.0] * 5


def test_usage_counts_half_only_during_the_holiday_promotion():
    start, end, _ = PROMOTIONS[0]
    assert [promotion(t) for t in (start - 1, start, end - 1, end)] == [1.0, 0.5, 0.5, 1.0]
