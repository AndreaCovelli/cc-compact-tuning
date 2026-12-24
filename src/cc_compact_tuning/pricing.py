"""API list prices, conversion of any model's tokens into Opus-equivalent tokens, and the promotions
during which usage counts less toward the limits."""

import datetime as dt
from collections import Counter
from collections.abc import Iterable
from typing import Any

CATS = ["inp", "cw5", "cw1", "cr", "out"]

# Per MTok (claude-api skill, models.md / model-migration.md):
# input, 5m write, 1h write, cache read, output.
PRICES = {
    "claude-opus-5-5": (4.0, 5.0, 8.0, 0.20, 20.0),
    "claude-opus-5-6": (4.0, 5.0, 8.0, 0.20, 20.0),
    "claude-fable-5-2": (8.0, 10.0, 16.0, 0.20, 40.0),
    "claude-sonnet-5-5": (2.0, 2.5, 4.0, 0.10, 10.0),
    "claude-sonnet-5-6": (2.0, 2.5, 4.0, 0.10, 10.0),
    "claude-haiku-5-5": (0.10, 0.125, 0.20, 0.01, 0.50),  # prompts <= 100K tokens
}
HAIKU_LONG = (0.50, 0.625, 1.00, 0.05, 2.50)  # prompts > 100K tokens
# Models priced higher above a prompt size: model -> (prompt tokens, prices above them).
LONG_PROMPT = {"claude-haiku-5-5": (100_000, HAIKU_LONG)}
OPUS = PRICES["claude-opus-5-5"]
API_W = [p / OPUS[0] for p in OPUS]  # [1, 1.25, 2, 0.05, 5]
# Short name -> model id. 5.5 and 5.6 are separate models; the bare names stay on 5.5.
MODELS = {
    "opus": "claude-opus-5-5",
    "fable": "claude-fable-5-2",
    "sonnet": "claude-sonnet-5-5",
    "haiku": "claude-haiku-5-5",
    "opus-5.6": "claude-opus-5-6",
    "sonnet-5.6": "claude-sonnet-5-6",
}
# The model whose measurements and fitted weights stand in for a newer one until it has its own.
PREVIOUS = {MODELS["opus-5.6"]: MODELS["opus"], MODELS["sonnet-5.6"]: MODELS["sonnet"]}
# Token rows of the fits (see `row`), each named by a model whose tokens it holds.
ROW_MODELS = [MODELS[m] for m in ("opus", "sonnet", "fable", "opus-5.6", "sonnet-5.6")]
OPUS_56, SONNET_56 = 3, 4
# Periods when plan usage counts at a fraction of its normal rate toward the 5-hour and weekly limits,
# on every model: (start, end, fraction).
PROMOTIONS = [
    # https://support.claude.com/en/articles/19096155-holiday-2026-usage-promotion
    (
        dt.datetime(2026, 12, 21, 19, tzinfo=dt.UTC).timestamp(),  # 11:00 PT
        dt.datetime(2027, 1, 4, 0, tzinfo=dt.UTC).timestamp(),  # Jan 3, 16:00 PT
        0.5,
    ),
]


def listed(model: str) -> str | None:
    """The model in `PRICES` that `model` is priced as: itself, or the one its id starts with."""
    return model if model in PRICES else next((k for k in PRICES if model.startswith(k)), None)


def unlisted(requests: Iterable[dict[str, Any]]) -> Counter[str]:
    """Requests per model id that `PRICES` does not cover, which `price_ratio` prices as Opus 5.5."""
    return Counter(r["model"] for r in requests if r["model"] and not listed(r["model"]))


def price_ratio(model: str, prompt: float = 0) -> list[float]:
    """Per-category price of `model` relative to Opus, for a prompt of `prompt` tokens. Unknown
    models are priced as the listed model their id starts with, else as Opus."""
    m = listed(model)
    p = PRICES[m] if m else OPUS
    if m in LONG_PROMPT and prompt > LONG_PROMPT[m][0]:
        p = LONG_PROMPT[m][1]
    return [a / b for a, b in zip(p, OPUS, strict=True)]


def speed(r: dict[str, Any]) -> float:
    """Price multiplier of the request's speed: fast mode bills 2x."""
    return 2.0 if r.get("speed") == "fast" else 1.0


def promotion(t: float) -> float:
    """Fraction of its normal rate at which usage at time `t` counts toward the limits."""
    return next((f for start, end, f in PROMOTIONS if start <= t < end), 1.0)


def ctx(r: dict[str, Any]) -> float:
    """Prompt tokens of a request: its context."""
    return r["inp"] + r["cw5"] + r["cw1"] + r["cr"]


def model_factor(r: dict[str, Any]) -> list[float]:
    """Per-category price of this request's model relative to Opus, fast mode included."""
    return [speed(r) * x for x in price_ratio(r["model"] or "", ctx(r))]


def row(r: dict[str, Any]) -> int:
    """Token row a request counts in: 0 Opus and Haiku, 1 Sonnet, 2 Fable, 3 Opus 5.6, 4 Sonnet 5.6.
    All but the first get their own rows because the fits measure how they count against the limit."""
    m = r["model"] or ""
    for k in (OPUS_56, SONNET_56):
        if m.startswith(ROW_MODELS[k]):
            return k
    return 1 if m.startswith("claude-sonnet") else 2 if m.startswith("claude-fable") else 0


def local(t: float) -> str:
    return dt.datetime.fromtimestamp(t).astimezone().strftime("%a %m-%d %H:%M")
