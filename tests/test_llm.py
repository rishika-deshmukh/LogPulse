"""M5: PII masking, grounding validator, provider fallback, cache, no-LLM mode. No network."""
from logpulse.config import Settings
from logpulse.llm import LLMClient, check_grounding, mask_obj, mask_pii, narrate


def test_mask_pii_covers_ips_emails_secrets_tokens():
    raw = ("user bob@corp.com from 10.0.0.12:8080 password=hunter2 api_key: sk_live_abc "
           "Authorization: Bearer abcdefghijklmnop12345 token=" + "A" * 48)
    out, mp = mask_pii(raw)
    for secret in ("bob@corp.com", "10.0.0.12", "hunter2", "sk_live_abc", "abcdefghijklmnop12345", "A" * 48):
        assert secret not in out, secret
    assert "<EMAIL_1>" in out and "<IP_1>" in out
    assert set(mp.values()) >= {"bob@corp.com", "10.0.0.12:8080", "hunter2"}


def test_mask_is_stable_and_keeps_log_ids():
    out, _ = mask_pii("from 1.2.3.4 then 1.2.3.4 again; instance 544fd51c-4edc-4780-baae-ba1d80a0acfc")
    assert out.count("<IP_1>") == 2 and "<IP_2>" not in out
    assert "544fd51c-4edc-4780-baae-ba1d80a0acfc" in out  # entity ids are evidence, not PII


def test_mask_obj_recurses():
    obj, _ = mask_obj({"a": ["x 192.168.1.1"], "b": {"c": "mail a@b.io"}, "n": 5})
    assert "192.168.1.1" not in str(obj) and "a@b.io" not in str(obj) and obj["n"] == 5


FACTS = {"lines": 4747963, "f1": 0.4060, "precision": 0.4589, "window_start": "2005-08-05 00:30:00+00:00",
         "entity": "544fd51c-4edc-4780-baae-ba1d80a0acfc", "summary": "error_count=1136 (z=25.18)"}


def test_grounding_accepts_rounded_and_percent_values():
    txt = ("BGL has 4,747,963 lines. The hybrid scored F1 0.41 with 46% precision; the spike on 2005-08-05 "
           "had error_count 1136 (z=25.2) for VM 544fd51c.")
    rep = check_grounding(txt, FACTS)
    assert rep.passed, rep.unsupported


def test_grounding_rejects_invented_numbers_dates_ids():
    for bad in ("F1 was 0.93.", "It started on 2005-09-01.", "Node deadbeef7 failed.", "About 812 errors."):
        assert not check_grounding(bad, FACTS).passed, bad


class FakeClient(LLMClient):
    def __init__(self, tmp_path, replies: dict[str, list]):
        super().__init__(Settings(groq_api_key="x", gemini_api_key="y", llm_cache_dir=tmp_path), no_llm=False)
        self.replies = replies

    def _call(self, provider, system, prompt):
        r = self.replies[provider].pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_fallback_to_second_provider_and_cache(tmp_path):
    c = FakeClient(tmp_path, {"groq": [RuntimeError("429 rate limit")], "gemini": ["F1 was 0.41."]})
    r = narrate(c, "explain", FACTS)
    assert r.text == "F1 was 0.41." and r.provider == "gemini" and r.grounded
    assert any("429" in a for a in r.attempts)
    # second identical call is served from disk cache even if groq is still failing
    c2 = FakeClient(tmp_path, {"groq": [RuntimeError("429")], "gemini": []})
    r2 = narrate(c2, "explain", FACTS)
    assert r2.cached and r2.text == "F1 was 0.41."


def test_ungrounded_answer_is_retried_then_rejected(tmp_path):
    c = FakeClient(tmp_path, {"groq": ["F1 was 0.97.", "Still 0.97."], "gemini": []})
    r = narrate(c, "explain", FACTS)
    assert r.text is None and r.grounded is False and "0.97" in r.unsupported


def test_ungrounded_then_fixed_on_retry(tmp_path):
    c = FakeClient(tmp_path, {"groq": ["F1 was 0.97.", "F1 was 0.41."], "gemini": []})
    r = narrate(c, "explain", FACTS)
    assert r.text == "F1 was 0.41." and r.grounded


def test_pii_never_reaches_provider(tmp_path):
    seen = []

    class Spy(FakeClient):
        def _call(self, provider, system, prompt):
            seen.append(prompt)
            return "ok"

    narrate(Spy(tmp_path, {}), "explain", {"raw": "Failed password for root from 183.62.140.253 port 22"})
    assert seen and "183.62.140.253" not in seen[0] and "<IP_1>" in seen[0]


def test_no_llm_mode_makes_no_calls(tmp_path):
    c = LLMClient(Settings(groq_api_key="x", llm_cache_dir=tmp_path), no_llm=True)
    assert not c.enabled and narrate(c, "explain", FACTS).text is None
    assert narrate(None, "explain", FACTS).text is None
    assert not LLMClient(Settings(groq_api_key="", gemini_api_key="", llm_cache_dir=tmp_path), no_llm=False).enabled


def test_grounding_checks_node_ids_but_allows_units():
    facts = {"node": "R20-M0-N4-I:J18-U01", "window_s": 300}
    assert check_grounding("Node R20-M0-N4-I:J18-U01 in a 300 s window.", facts).passed
    assert not check_grounding("Node R21-M1-N4-I:J18-U01 failed.", facts).passed


def test_typographic_unicode_is_normalized_before_grounding(tmp_path):
    c = FakeClient(tmp_path, {"groq": ["BGL has 4 747 963 lines from 2005‑08‑05."], "gemini": []})
    r = narrate(c, "explain", FACTS)
    assert r.grounded and r.text == "BGL has 4,747,963 lines from 2005-08-05."


def test_dates_in_words_match_fact_dates():
    assert check_grounding("It began on 5 August 2005 at 00:30.", FACTS).passed
    assert not check_grounding("It began on 9 August 2005.", FACTS).passed


def test_banned_jargon_is_rejected_then_retried(tmp_path):
    c = FakeClient(tmp_path, {"groq": ["The Day 1 pipeline found 3 templates.", "F1 was 0.41."], "gemini": []})
    r = narrate(c, "explain", FACTS, banned=("day 1", "pipeline", "template"))
    assert r.grounded and r.text == "F1 was 0.41."
