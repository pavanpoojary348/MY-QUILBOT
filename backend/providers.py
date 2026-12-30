"""Pluggable offline & free-tier online rewrite providers (stdlib only).

Supports:
  - t5:            Local fine-tuned T5 (models/paraphraser-v6) + vennify grammar T5
  - ollama:        Local offline LLM via Ollama (/api/chat), e.g. qwen2.5:3b
  - openai_compat: Any OpenAI-compatible API (Groq, OpenRouter, Gemini, LM Studio, etc.)
  - auto:          openai_compat (if LLM_API_KEY set) -> ollama (if reachable) -> t5
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

VALID_ENGINES = ("auto", "t5", "ollama", "openai_compat")

MODE_INSTRUCTIONS = {
    "standard": "Paraphrase naturally while keeping the exact meaning and neutral tone.",
    "fluency": "Improve clarity, flow, and naturalness with minimal unnecessary word changes.",
    "formal": "Rewrite in a polished, professional, formal tone without slang or contractions.",
    "academic": "Rewrite in a rigorous scholarly academic style with precise vocabulary and objective tone.",
    "simple": "Simplify vocabulary and shorten complex clauses so any reader understands immediately.",
    "creative": "Rewrite with fresh, vivid phrasing and varied sentence structure while preserving core facts.",
    "expand": "Expand thoughtfully with clearer context and elaboration (~20-50% longer) without inventing facts.",
    "shorten": "Make the sentence more concise and direct (~20-40% shorter) while keeping all key meaning.",
}

LEVEL_INSTRUCTIONS = {
    1: "Keep word changes conservative and stay close to the original wording.",
    2: "Use a balanced level of synonym replacement and light restructuring.",
    3: "Use high lexical diversity and noticeably restructure phrases while keeping facts identical.",
}

_ollama_cache = {"ts": 0.0, "ok": False, "url": ""}


class ProviderError(RuntimeError):
    """Raised when a configured LLM provider is unreachable or misconfigured."""


def _validate_http_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ProviderError(f"Invalid provider base URL scheme (expected http/https): {cleaned!r}")
    return cleaned


def get_config() -> dict:
    default_engine = (os.getenv("REWRITE_ENGINE") or "auto").strip().lower()
    if default_engine not in VALID_ENGINES:
        default_engine = "auto"
    return {
        "default_engine": default_engine,
        "ollama_base_url": (os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip().rstrip("/"),
        "ollama_model": (os.getenv("OLLAMA_MODEL") or "qwen2.5:3b").strip(),
        "llm_base_url": (os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1").strip().rstrip("/"),
        "llm_api_key": (os.getenv("LLM_API_KEY") or "").strip(),
        "llm_model": (os.getenv("LLM_MODEL") or "llama-3.1-8b-instant").strip(),
        "timeout_sec": float(os.getenv("LLM_TIMEOUT_SEC") or "30"),
    }


def probe_ollama(base_url: str, timeout: float = 1.2) -> bool:
    """Quick cached check so /health stays snappy even when Ollama isn't running."""
    now = time.monotonic()
    if _ollama_cache["url"] == base_url and (now - _ollama_cache["ts"]) < 10.0:
        return bool(_ollama_cache["ok"])
    ok = False
    try:
        url = _validate_http_url(base_url) + "/api/tags"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ok = resp.status == 200
    except Exception:
        ok = False
    _ollama_cache.update({"ts": now, "ok": ok, "url": base_url})
    return ok


def resolve_engine(requested: str | None, t5_available: bool, check_ollama: bool = True) -> str:
    cfg = get_config()
    choice = (requested or cfg["default_engine"] or "auto").strip().lower()
    if choice != "auto":
        if choice not in ("t5", "ollama", "openai_compat"):
            raise ProviderError(f"Unsupported engine: {choice}")
        return choice
    if cfg["llm_api_key"]:
        return "openai_compat"
    if check_ollama and probe_ollama(cfg["ollama_base_url"]):
        return "ollama"
    return "t5"


def provider_status(t5_available: bool) -> dict:
    cfg = get_config()
    ollama_ok = probe_ollama(cfg["ollama_base_url"])
    cloud_ok = bool(cfg["llm_api_key"])
    active = resolve_engine(cfg["default_engine"], t5_available, check_ollama=False)
    if cfg["default_engine"] == "auto":
        if cloud_ok:
            active = "openai_compat"
        elif ollama_ok:
            active = "ollama"
        else:
            active = "t5"
    return {
        "default_engine": cfg["default_engine"],
        "active_engine": active,
        "available_engines": {
            "t5": {"ready": t5_available, "label": "Local T5 (offline)", "model": "paraphraser-v6"},
            "ollama": {
                "ready": ollama_ok,
                "label": "Ollama (offline LLM)",
                "model": cfg["ollama_model"],
            },
            "openai_compat": {
                "ready": cloud_ok,
                "label": "Cloud API (free tier)",
                "model": cfg["llm_model"] if cloud_ok else None,
            },
        },
    }


def _extract_json_object(raw: str) -> dict:
    text = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object")
    return data


def _http_json_post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "MY-QUILBOT/1.0 (https://my-quilbot.vercel.app)",
            **headers,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:240]
        except Exception:
            pass
        # Never echo request headers or API keys
        raise ProviderError(f"Provider returned HTTP {exc.code}: {detail or exc.reason}") from exc
    except Exception as exc:
        raise ProviderError(f"Could not reach provider: {exc}") from exc


def _chat_completion(engine: str, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
    cfg = get_config()
    if engine == "ollama":
        url = _validate_http_url(cfg["ollama_base_url"]) + "/api/chat"
        data = _http_json_post(
            url,
            {
                "model": cfg["ollama_model"],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "format": "json",
                "options": {"temperature": max(0.0, min(1.5, temperature))},
            },
            headers={},
            timeout=cfg["timeout_sec"],
        )
        return str((data.get("message") or {}).get("content") or "")

    if engine == "openai_compat":
        if not cfg["llm_api_key"]:
            raise ProviderError("LLM_API_KEY is not set. Configure a free-tier API key (e.g. Groq, OpenRouter, Gemini) or switch to Ollama / Local T5.")
        url = _validate_http_url(cfg["llm_base_url"]) + "/chat/completions"
        data = _http_json_post(
            url,
            {
                "model": cfg["llm_model"],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": max(0.0, min(1.5, temperature)),
                "max_tokens": 900,
                "response_format": {"type": "json_object"},
            },
            headers={"Authorization": f"Bearer {cfg['llm_api_key']}"},
            timeout=cfg["timeout_sec"],
        )
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("Provider returned no completion choices.")
        return str((choices[0].get("message") or {}).get("content") or "")

    raise ProviderError(f"Engine {engine!r} does not support chat completions.")


def llm_paraphrase(
    engine: str,
    sentence: str,
    mode: str = "standard",
    level: int = 2,
    freeze_words: tuple[str, ...] | list[str] = (),
) -> list[str]:
    mode_hint = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["standard"])
    level_hint = LEVEL_INSTRUCTIONS.get(level, LEVEL_INSTRUCTIONS[2])
    freeze_clause = (
        f"Preserve these exact terms verbatim: {', '.join(freeze_words)}."
        if freeze_words
        else "Preserve all proper nouns, numbers, dates, and technical terms."
    )
    system = (
        "You are a precise paraphrasing engine. Respond ONLY with valid JSON: "
        '{"alternatives": ["rewrite 1", "rewrite 2", "rewrite 3"]}. '
        "Return exactly 3 distinct English rewrites with no extra commentary."
    )
    user = (
        f"Mode: {mode} — {mode_hint}\n"
        f"Intensity: {level}/3 — {level_hint}\n"
        f"Constraint: {freeze_clause}\n"
        f"Sentence: {sentence}"
    )
    temp = {1: 0.45, 2: 0.75, 3: 1.0}.get(level, 0.75)
    if mode == "creative":
        temp = min(1.25, temp + 0.25)
    elif mode in ("fluency", "formal", "academic"):
        temp = max(0.3, temp - 0.15)

    raw = _chat_completion(engine, system, user, temperature=temp)
    try:
        parsed = _extract_json_object(raw)
        alts = parsed.get("alternatives") or []
    except Exception as exc:
        raise ProviderError(f"Provider returned invalid JSON: {exc}") from exc

    cleaned = []
    seen = set()
    for item in alts:
        if not isinstance(item, str):
            continue
        t = item.strip()
        key = " ".join(re.findall(r"\w+", t.lower()))
        if t and key and key not in seen:
            seen.add(key)
            cleaned.append(t)
        if len(cleaned) == 3:
            break
    return cleaned


def llm_grammar(engine: str, sentence: str) -> str:
    system = (
        "You are a careful grammar and spelling editor. Fix only grammar, spelling, "
        "punctuation, and agreement errors while keeping the original voice and meaning. "
        'Respond ONLY with valid JSON: {"corrected": "..."}.'
    )
    raw = _chat_completion(engine, system, f"Text: {sentence}", temperature=0.1)
    try:
        parsed = _extract_json_object(raw)
        corrected = parsed.get("corrected")
        if isinstance(corrected, str) and corrected.strip():
            return corrected.strip()
        return sentence
    except Exception as exc:
        raise ProviderError(f"Provider returned invalid JSON: {exc}") from exc


def llm_summarize(engine: str, text: str, length: str = "medium", fmt: str = "paragraph") -> str:
    length_guide = {
        "short": "1-2 concise sentences (about 15-25% of original length)",
        "medium": "3-4 sentences capturing all main points (about 30-45% of original length)",
        "long": "5-6 detailed sentences covering key ideas and evidence (about 50-65% of original length)",
    }.get(length, "3-4 sentences")
    fmt_guide = (
        "Return a clean bulleted string where each line starts with '• '."
        if fmt == "bullets"
        else "Return a single cohesive paragraph string."
    )
    system = (
        "You are an accurate abstractive summarizer. Never invent facts not in the source text. "
        'Respond ONLY with valid JSON: {"summary": "..."}.'
    )
    user = f"Target length: {length_guide}.\nFormat: {fmt_guide}\n\nText:\n{text[:18000]}"
    raw = _chat_completion(engine, system, user, temperature=0.3)
    try:
        parsed = _extract_json_object(raw)
        summary = parsed.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Missing summary field")
        return summary.strip()
    except Exception as exc:
        raise ProviderError(f"Provider returned invalid JSON: {exc}") from exc


def llm_synonyms(engine: str, sentence: str, target_word: str, max_results: int = 5) -> list[str]:
    target = (target_word or "").strip()
    if not target:
        return []
    system = (
        "You are a context-aware thesaurus. Suggest single-word synonyms that fit the exact "
        "grammar and meaning of the target word inside the given sentence. "
        'Respond ONLY with valid JSON: {"synonyms": ["word1", "word2", ...]}.'
    )
    user = f"Sentence: {sentence[:1000]}\nTarget word: {target}\nReturn up to {max_results} lowercase single-word synonyms."
    raw = _chat_completion(engine, system, user, temperature=0.3)
    try:
        parsed = _extract_json_object(raw)
        items = parsed.get("synonyms") or []
    except Exception as exc:
        raise ProviderError(f"Provider returned invalid JSON: {exc}") from exc

    cleaned = []
    seen = {target.lower()}
    for item in items:
        if not isinstance(item, str):
            continue
        w = item.strip().lower()
        if w and " " not in w and w not in seen:
            seen.add(w)
            cleaned.append(w)
        if len(cleaned) == max_results:
            break
    return cleaned
