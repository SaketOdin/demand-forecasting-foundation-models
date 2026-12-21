from types import SimpleNamespace

import pandas as pd

from dff.llm.narrative import (
    FALLBACK_BETA,
    ClaudeNarrativeWriter,
    TemplateNarrativeWriter,
    extract_drivers,
)


def _inputs():
    days = pd.date_range("2025-10-01", periods=14)
    hist = pd.DataFrame({"ds": pd.date_range("2025-09-01", periods=30), "y": 10.0, "price": 100.0})
    fut = pd.DataFrame({"ds": days, "promo": [0] * 10 + [1] * 4, "discount": [0.0] * 10 + [0.25] * 4,
                        "price": [100.0] * 10 + [75.0] * 4, "festival_window": [0] * 9 + [1] * 5,
                        "is_holiday": 0})
    fc = pd.DataFrame({"ds": days, "point": [10.0] * 10 + [20.0] * 4, "q0.1": 5.0, "q0.5": 10.0, "q0.9": 30.0})
    return hist, fut, fc


def test_extract_drivers():
    hist, fut, fc = _inputs()
    d = extract_drivers("S0/grocery/SKU00", hist, fut, fc, feature_importance={"lmean_28": 0.5, "promo": 0.2})
    assert d["promo_days"] == 4 and d["avg_discount_pct"] == 25.0
    assert d["promo_uplift_pct"] == 100.0
    assert d["festival_days"] == 5
    assert d["forecast_units"] == 180.0 and d["recent_units_same_length"] == 140.0
    assert d["top_model_features"][0] == "lmean_28"


def test_template_writer_mentions_drivers():
    d = extract_drivers("S0/grocery/SKU00", *_inputs())
    text = TemplateNarrativeWriter().write(d).text
    assert "promo" in text and "Diwali" in text and "180" in text


class FakeMessages:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return self.response


def _client(messages):
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def _msg(text, stop="end_turn"):
    return SimpleNamespace(stop_reason=stop, model="claude-opus-5-5",
                           content=[SimpleNamespace(type="thinking", thinking="..."),
                                    SimpleNamespace(type="text", text=text)])


def test_claude_writer_request_conventions():
    fake = FakeMessages(_msg("Expect about 180 units."))
    note = ClaudeNarrativeWriter(client=_client(fake), effort="low").write({"series_id": "x"})
    assert note.provider == "claude" and not note.degraded and note.text == "Expect about 180 units."
    kw = fake.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {"effort": "low"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    for banned in ("temperature", "top_p", "top_k", "tool_choice"):
        assert banned not in kw
    assert kw["messages"][-1]["role"] == "user"


def test_claude_writer_degrades_on_refusal_error_and_flags_truncation():
    d = extract_drivers("S0/grocery/SKU00", *_inputs())
    refused = ClaudeNarrativeWriter(client=_client(FakeMessages(_msg("", stop="refusal")))).write(d)
    assert refused.degraded and refused.provider == "template" and refused.stop_reason == "refusal"
    paused = ClaudeNarrativeWriter(client=_client(FakeMessages(_msg("x", stop="pause_turn")))).write(d)
    assert paused.degraded and paused.provider == "template"
    broken = ClaudeNarrativeWriter(client=_client(FakeMessages(exc=RuntimeError("down")))).write(d)
    assert broken.degraded and broken.stop_reason == "error:RuntimeError"
    cut = ClaudeNarrativeWriter(client=_client(FakeMessages(_msg("Partial", stop="max_tokens")))).write(d)
    assert cut.text.endswith("[truncated]") and cut.degraded and cut.provider == "claude"
