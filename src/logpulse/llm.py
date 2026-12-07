"""LLM layer: PII masking -> provider fallback (Groq -> Gemini) -> disk cache -> grounding validator.

The LLM never produces numbers we use. It only rewrites a *fact pack* (computed in Python) as prose,
and that prose is rejected unless every number, date and identifier in it appears in the fact pack.
If no provider is configured, `--no-llm` is set, every provider fails, or grounding fails twice,
callers get `None` and use their deterministic text instead. Nothing breaks offline.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings, get_settings

# --------------------------------------------------------------------------- PII masking
_PII_RULES: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("JWT", re.compile(r"\beyJ[\w-]+\.[\w-]+\.[\w-]+\b")),
    ("SECRET", re.compile(r"(?i)\b(pass(?:word|wd)?|pwd|secret|token|api[_-]?key|access[_-]?key|auth)"
                          r"(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)")),
    ("BEARER", re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("AWSKEY", re.compile(r"\b(AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("IP", re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?::\d{1,5})?(?![\w.])")),
    ("IPV6", re.compile(r"(?<![\w:])(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}(?![\w:])")),
    ("TOKEN", re.compile(r"\b[A-Za-z0-9+/_-]{40,}={0,2}(?![\w])")),  # long opaque blobs (keys, session ids)
]


def mask_pii(text: str, mapping: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """Replace PII with stable placeholders (<IP_1>, <EMAIL_1>, ...). Same value -> same placeholder."""
    mapping = {} if mapping is None else mapping
    rev = {v: k for k, v in mapping.items()}

    def tag(kind: str, value: str) -> str:
        if value in rev:
            return rev[value]
        n = sum(1 for k in mapping if k.startswith(f"<{kind}_")) + 1
        ph = f"<{kind}_{n}>"
        mapping[ph] = value
        rev[value] = ph
        return ph

    for kind, rx in _PII_RULES:
        if kind == "SECRET":
            text = rx.sub(lambda m: f"{m.group(1)}{m.group(2)}{tag(kind, m.group(3))}", text)
        else:
            text = rx.sub(lambda m, k=kind: tag(k, m.group(0)), text)
    return text, mapping


def mask_obj(obj: Any, mapping: dict[str, str] | None = None) -> tuple[Any, dict[str, str]]:
    """Mask every string inside a JSON-like object."""
    mapping = {} if mapping is None else mapping
    if isinstance(obj, str):
        return mask_pii(obj, mapping)[0], mapping
    if isinstance(obj, dict):
        return {k: mask_obj(v, mapping)[0] for k, v in obj.items()}, mapping
    if isinstance(obj, (list, tuple)):
        return [mask_obj(v, mapping)[0] for v in obj], mapping
    return obj, mapping


# --------------------------------------------------------------------------- grounding
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?")
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
# identifiers: hex ids (VM uuids, block ids) and mixed letter+digit tokens (node names like R20-M0-N4-I:J18-U01)
_HEXID = re.compile(r"\b(?=[0-9a-f-]*[a-f])(?=[0-9a-f-]*\d)[0-9a-f]{6,}(?:-[0-9a-f]{4,12}){0,4}\b")
_MIXID = re.compile(r"(?<![\w<])(?=(?:[\w:-]*\d){2})(?=(?:[\w:-]*[A-Za-z]){2})[A-Za-z0-9_][\w:-]{6,}[A-Za-z0-9](?![\w>])")
_UNIT_WORD = re.compile(r"^\d+(?:\.\d+)?-?[a-z]+$")  # "5-minute", "300s"
_NUM = re.compile(r"(?<![\w.])[-+−]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?\s*%?", re.I)
_PLACEHOLDER = re.compile(r"<[A-Z0-9]+_\d+>")
FREE_INTEGERS = {0, 1, 2, 3}  # "one of the", "top 3", ... too common to demand a source


@dataclass
class GroundingReport:
    passed: bool
    checked: int = 0
    unsupported: list[str] = field(default_factory=list)


def _flatten(obj: Any) -> tuple[list[float], list[str]]:
    nums: list[float] = []
    strs: list[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            nums.append(float(x))
        elif isinstance(x, str):
            strs.append(x)
            for d in _DATE.finditer(x):  # allow "16 May 2017, 03:19" for a fact date 2017-05-16 03:19
                nums.extend(float(p) for p in re.findall(r"\d+", d.group(0)))
            for m in _NUM.finditer(_DATE.sub(" ", x)):
                v = _to_float(m.group(0))
                if v is not None:
                    nums.append(v)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(str(k)) if not isinstance(k, str) else strs.append(k)
                walk(v)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                walk(v)
        else:
            walk(str(x))

    walk(obj)
    return nums, strs


def _to_float(tok: str) -> float | None:
    t = tok.strip().rstrip("%").strip().replace(",", "").replace("−", "-")
    try:
        return float(t)
    except ValueError:
        return None


def _decimals(tok: str) -> int:
    t = tok.strip().rstrip("%").strip()
    return len(t.split(".")[1]) if "." in t else 0


def _supported(value: float, decimals: int, is_pct: bool, facts: list[float]) -> bool:
    cands = [value, abs(value)]
    for f in facts:
        for scaled in ((f, f * 100) if is_pct or abs(f) <= 1 else (f,)):
            for v in cands:
                if round(scaled, decimals) == v or abs(scaled - v) <= 0.5 * 10 ** -decimals + 1e-9:
                    return True
                # "~2.8x" from 2.83; "46%" from 0.4589
                if decimals == 0 and abs(round(scaled) - v) < 1e-9:
                    return True
    return False


_DASHES = dict.fromkeys(map(ord, "‐‑‒–−"), "-")
_SPACES = re.compile(r"(?<=\d)[   ](?=\d{3}(?!\d))")


def normalize_text(text: str) -> str:
    """Undo typographic Unicode some models emit (non-breaking hyphens in dates, thin spaces in 207 820)."""
    text = _SPACES.sub(",", text.translate(_DASHES))
    return re.sub(r"[   ]", " ", text)


def check_grounding(text: str, facts: Any) -> GroundingReport:
    """Every number / date / hex id in `text` must be derivable from `facts` (rounding allowed)."""
    nums, strs = _flatten(facts)
    blob = "\n".join(strs)
    bad: list[str] = []
    checked = 0
    work = _PLACEHOLDER.sub(" ", text)
    for m in _DATE.finditer(work):
        checked += 1
        d = m.group(0).replace("T", " ")
        if d not in blob.replace("T", " "):
            bad.append(m.group(0))
    work = _DATE.sub(" ", work)
    for m in _TIME.finditer(work):
        checked += 1
        if m.group(0) not in blob:
            bad.append(m.group(0))
    work = _TIME.sub(" ", work)
    for m in _HEXID.finditer(work):
        checked += 1
        if m.group(0) not in blob:
            bad.append(m.group(0))
    work = _HEXID.sub(" ", work)
    for m in _MIXID.finditer(work):
        tok = m.group(0)
        if _UNIT_WORD.match(tok):
            continue
        checked += 1
        if tok not in blob:
            bad.append(tok)
    work = _MIXID.sub(lambda m: m.group(0) if _UNIT_WORD.match(m.group(0)) else " ", work)
    for m in _NUM.finditer(work):
        tok = m.group(0)
        v = _to_float(tok)
        if v is None:
            continue
        checked += 1
        if v.is_integer() and abs(v) in FREE_INTEGERS:
            continue
        if not _supported(v, _decimals(tok), tok.strip().endswith("%"), nums):
            bad.append(tok.strip())
    return GroundingReport(passed=not bad, checked=checked, unsupported=bad)


# --------------------------------------------------------------------------- providers
@dataclass
class LLMResult:
    text: str | None
    provider: str | None = None
    cached: bool = False
    grounded: bool | None = None
    attempts: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)


class LLMClient:
    """Ordered provider fallback with an on-disk response cache. Safe to construct with no keys."""

    def __init__(self, settings: Settings | None = None, no_llm: bool | None = None):
        self.s = settings or get_settings()
        self.no_llm = self.s.logpulse_no_llm if no_llm is None else no_llm
        self.cache_dir = Path(self.s.llm_cache_dir)
        self.providers = [p.strip().lower() for p in self.s.llm_providers.split(",") if p.strip()]
        self.calls = 0

    # which providers actually have a key
    def available(self) -> list[str]:
        if self.no_llm:
            return []
        keys = {"groq": self.s.groq_api_key, "gemini": self.s.gemini_api_key}
        return [p for p in self.providers if keys.get(p)]

    @property
    def enabled(self) -> bool:
        return bool(self.available())

    def _model(self, provider: str) -> str:
        return {"groq": self.s.groq_model, "gemini": self.s.gemini_model}[provider]

    def _key(self, provider: str, system: str, prompt: str) -> Path:
        h = hashlib.sha256(json.dumps([provider, self._model(provider), system, prompt]).encode()).hexdigest()
        return self.cache_dir / f"{h[:32]}.json"

    def _call(self, provider: str, system: str, prompt: str) -> str:
        if provider == "groq":
            from groq import Groq

            client = Groq(api_key=self.s.groq_api_key, timeout=self.s.llm_timeout_s, max_retries=0)
            extra = {"reasoning_effort": "low"} if "gpt-oss" in self.s.groq_model else {}
            r = client.chat.completions.create(
                model=self.s.groq_model, temperature=0.1, max_tokens=1500, **extra,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
            if r.choices[0].finish_reason == "length":
                raise RuntimeError("truncated answer (max tokens)")
            return r.choices[0].message.content or ""
        if provider == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.s.gemini_api_key,
                                  http_options=types.HttpOptions(timeout=int(self.s.llm_timeout_s * 1000)))
            r = client.models.generate_content(
                model=self.s.gemini_model, contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system, temperature=0.1,
                                                   max_output_tokens=4096,
                                                   thinking_config=types.ThinkingConfig(thinking_budget=512)))
            fr = r.candidates[0].finish_reason if r.candidates else None
            if fr is not None and "MAX_TOKENS" in str(fr):  # thinking models can spend the budget before answering
                raise RuntimeError("truncated answer (max tokens)")
            return r.text or ""
        raise ValueError(f"unknown provider {provider}")

    def complete(self, system: str, prompt: str) -> LLMResult:
        res = LLMResult(text=None)
        for p in self.available():
            path = self._key(p, system, prompt)
            if path.exists():
                res.text, res.provider, res.cached = json.loads(path.read_text(encoding="utf-8"))["text"], p, True
                return res
            try:
                t0 = time.time()
                text = self._call(p, system, prompt).strip()
                self.calls += 1
                if not text:
                    raise RuntimeError("empty response")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"provider": p, "model": self._model(p), "text": text,
                                            "seconds": round(time.time() - t0, 2)}), encoding="utf-8")
                res.text, res.provider = text, p
                return res
            except Exception as e:  # 429, timeout, auth, network -> next provider
                res.attempts.append(f"{p}: {type(e).__name__}: {str(e)[:120]}")
        return res


SYSTEM_PROMPT = (
    "You are LogPulse, an SRE assistant. You write short, plain-English explanations for operators. "
    "Use ONLY the facts in the JSON fact pack. Every number, date, time, line number and ID you mention "
    "must appear in the fact pack exactly (you may round). Never invent causes, numbers or components. "
    "If the fact pack does not say why something happened, say it is not yet known. "
    "Placeholders like <IP_1> are masked values: keep them as they are. No markdown headings."
)


def _check(text: str, facts: Any, banned: tuple[str, ...]) -> GroundingReport:
    rep = check_grounding(text, facts)
    low = text.lower()
    hits = [w for w in banned if re.search(r"(?<![a-z])" + re.escape(w.lower()), low)]
    if hits:
        rep.passed = False
        rep.unsupported += [f"banned word '{w}'" for w in hits]
    return rep


def narrate(client: LLMClient | None, task: str, facts: dict, max_words: int = 120,
            banned: tuple[str, ...] = ()) -> LLMResult:
    """Ask for prose about `facts`; mask PII first; accept only grounded text that avoids `banned` jargon
    (one retry with feedback, then None so the caller uses its deterministic text)."""
    if client is None or not client.enabled:
        return LLMResult(text=None)
    masked, _ = mask_obj(facts)
    pack = json.dumps(masked, indent=1, default=str)
    prompt = f"{task}\nAt most {max_words} words.\n\nFACT PACK:\n{pack}"
    res = client.complete(SYSTEM_PROMPT, prompt)
    if res.text is None:
        return res
    res.text = normalize_text(res.text)
    rep = _check(res.text, masked, banned)
    if rep.passed:
        res.grounded = True
        return res
    retry = client.complete(SYSTEM_PROMPT, prompt + "\n\nYour previous answer was rejected because of: "
                            f"{rep.unsupported}. Rewrite it using only fact-pack values and none of the banned words.")
    retry.attempts = res.attempts + retry.attempts
    if retry.text is not None:
        retry.text = normalize_text(retry.text)
        rep2 = _check(retry.text, masked, banned)
        if rep2.passed:
            retry.grounded = True
            return retry
        retry.unsupported = rep2.unsupported
    else:
        retry.unsupported = rep.unsupported
    retry.text, retry.grounded = None, False  # rejected: caller falls back to deterministic text
    return retry
