import importlib.util
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Annotated, Literal, Optional
from pydantic import BaseModel, Field, StringConstraints, field_validator

try:
    import providers
except ImportError:
    from . import providers

# Heavy libraries (torch, transformers, sentence-transformers, nltk) are imported
# lazily so the server can start, and tests can run, without them.

logger = logging.getLogger("writing-assistant")
BASE_DIR = Path(__file__).resolve().parent


def resolve_model_path():
    """PARAPHRASER_MODEL_PATH (relative values resolve against backend/), else v9 -> v8 -> v7 -> v6."""
    configured = os.getenv("PARAPHRASER_MODEL_PATH")
    if configured:
        path = Path(configured).expanduser()
        return (path if path.is_absolute() else BASE_DIR / path).resolve()
    for folder in ("../models/paraphraser-v9", "../models/paraphraser-v8", "../models/paraphraser-v7"):
        candidate = (BASE_DIR / folder).resolve()
        if candidate.is_dir():
            return candidate
    return (BASE_DIR / "../models/paraphraser-v6").resolve()


MODEL_PATH = resolve_model_path()
GRAMMAR_MODEL_PATH = "vennify/t5-base-grammar-correction"
NLI_MODEL_PATH = os.getenv("NLI_MODEL_PATH") or "cross-encoder/nli-deberta-v3-xsmall"
def _parse_threshold(raw, default=0.60):
    if not raw or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return default
    return value


NLI_CONTRADICTION_THRESHOLD = _parse_threshold(os.getenv("NLI_CONTRADICTION_THRESHOLD"))


# ============================================================
# APP SETUP
# ============================================================

app = FastAPI(title="AI Writing Assistant")

DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip().rstrip("/") for o in (os.getenv("CORS_ORIGINS") or DEFAULT_ORIGINS).split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Rewrite-Engine"],
)


# ============================================================
# LAZY MODEL LOADING (each model loads on first use, then is cached)
# ============================================================

class ModelUnavailable(Exception):
    pass


@app.exception_handler(ModelUnavailable)
def model_unavailable_handler(request, exc):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(providers.ProviderError)
def provider_error_handler(request, exc):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def get_device():
    """Prefer CUDA when available unless DEVICE=cpu is set."""
    override = (os.getenv("DEVICE") or "").strip().lower()
    if override == "cpu":
        return "cpu"
    if override == "cuda":
        return "cuda"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _load_t5(path, use_gpu=True):
    import torch
    from transformers import T5ForConditionalGeneration, T5Tokenizer
    p = Path(path)
    try:
        tokenizer = T5Tokenizer.from_pretrained(path)
    except Exception:
        # Windows C++ sentencepiece fails on paths with combining Unicode characters (e.g. "Tài liệu").
        if not (p / "spiece.model").is_file():
            raise
        with tempfile.TemporaryDirectory(prefix="t5tok_") as tmp:
            for name in ("spiece.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
                src = p / name
                if src.is_file():
                    shutil.copy2(src, Path(tmp) / name)
            tokenizer = T5Tokenizer.from_pretrained(tmp)
    device = get_device() if use_gpu else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else None
    model = T5ForConditionalGeneration.from_pretrained(path, dtype=dtype).eval().to(device)
    logger.warning("Loaded T5 model %s on %s (dtype=%s)", p.name, device, dtype or "float32")
    return tokenizer, model


def _hf_model_repo():
    return (os.getenv("HF_MODEL_REPO") or "").strip()


def _download_hf_model(repo_id):
    """Download model weights from a public Hugging Face repo into cache (lazy import)."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=repo_id))


def _load_paraphraser():
    global MODEL_PATH
    if not MODEL_PATH.is_dir():
        repo_id = _hf_model_repo()
        if not repo_id:
            raise FileNotFoundError(
                f"weights not found at {MODEL_PATH}. Place paraphraser-v9/v8/v7/v6 there, "
                "set PARAPHRASER_MODEL_PATH, or set HF_MODEL_REPO."
            )
        MODEL_PATH = _download_hf_model(repo_id)
    return _load_t5(str(MODEL_PATH), use_gpu=True)


def _load_embedder():
    # Keep small helper models on CPU (~25ms/request) so GPU VRAM stays tiny (< 0.8 GB).
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def _load_fill_mask():
    from transformers import pipeline
    return pipeline("fill-mask", model="bert-base-uncased", device=-1)


def _load_nli():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(NLI_MODEL_PATH, device="cpu")


LOADERS = {
    "paraphraser": _load_paraphraser,
    "grammar": lambda: _load_t5(GRAMMAR_MODEL_PATH, use_gpu=False),
    "embedder": _load_embedder,
    "fill_mask": _load_fill_mask,
    "nli": _load_nli,
}
_models, _errors = {}, {}
_lock = threading.Lock()


def get_model(name):
    with _lock:
        if name not in _models:
            try:
                _models[name] = LOADERS[name]()
                _errors.pop(name, None)
            except Exception as exc:
                logger.exception("Could not load %s", name)
                _errors[name] = f"{type(exc).__name__}: {exc}"
                raise ModelUnavailable(f"The {name} model is unavailable: {exc}") from exc
        return _models[name]


def inference_mode():
    import torch
    return torch.inference_mode()


# ============================================================
# SENTENCE SPLITTING
# ============================================================

ABBREVIATIONS = [
    "Dr", "Mr", "Mrs", "Ms", "Jr", "Sr", "Prof",
    "vs", "etc", "e.g", "i.e", "U.S", "U.K", "U.N",
    "Inc", "Ltd", "Co", "St",
]

def split_sentences(text, require_capital=True):
    protected = text
    for abbr in ABBREVIATIONS:
        protected = re.sub(rf'\b{re.escape(abbr)}\.', f'{abbr}<PERIOD>', protected)
    boundary = r'(?<=[.!?])\s+(?=[A-Z])' if require_capital else r'(?<=[.!?])\s+'
    sentences = re.split(boundary, protected.strip())
    sentences = [s.replace('<PERIOD>', '.').strip() for s in sentences]
    return [s for s in sentences if s]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def word_overlap(a, b):
    w1 = set(a.lower().split())
    w2 = set(b.lower().split())
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / len(w1 | w2)


_ABBR_LOWER = frozenset(a.lower().replace(".", "") for a in ABBREVIATIONS)
_SENTENCE_END_RE = re.compile(r'[.!?]["\')\]]*$')


def _normalize_entity_token(word):
    # Strip apostrophe contractions ("I'm" -> "I", "Ravi's" -> "Ravi") and surrounding punctuation.
    base = re.split(r"['’]", word, maxsplit=1)[0]
    return re.sub(r'[^\w]', '', base)


def introduces_new_entities(original, candidate):
    def extract_entities(text):
        words = text.split()
        proper_nouns = set()
        all_words_lower = set()
        prev_ended_sentence = True
        for w in words:
            clean = _normalize_entity_token(w)
            if clean:
                lower = clean.lower()
                all_words_lower.add(lower)
                if not prev_ended_sentence and clean[0].isupper():
                    proper_nouns.add(lower)
            is_abbr = bool(clean) and clean.lower() in _ABBR_LOWER and w.endswith(".")
            prev_ended_sentence = bool(_SENTENCE_END_RE.search(w)) and not is_abbr
        numbers = set(re.findall(r'\d+', text))
        return proper_nouns, all_words_lower, numbers

    _, orig_words_lower, orig_nums = extract_entities(original)
    cand_nouns, _, cand_nums = extract_entities(candidate)
    new_nouns = cand_nouns - orig_words_lower
    new_nums = cand_nums - orig_nums
    return len(new_nouns) > 0 or len(new_nums) > 0


def semantic_similarities(original, candidates):
    """Cosine similarity of every candidate to the original, from one batched encode."""
    from sentence_transformers import util
    emb = get_model("embedder").encode([original, *candidates], convert_to_tensor=True)
    return util.cos_sim(emb[0], emb[1:])[0].tolist()


def _nli_contradiction_probs(original, candidates):
    """Bidirectional NLI contradiction probability per candidate. Returns None if disabled/unavailable."""
    enabled = (os.getenv("NLI_ENABLED") or "1").strip().lower()
    if enabled in ("0", "false", "no") or not candidates:
        return None
    if "nli" in _errors:
        return None
    try:
        model = get_model("nli")
        id2label = getattr(getattr(model, "model", None), "config", None)
        label_map = getattr(id2label, "id2label", None) or {0: "contradiction", 1: "entailment", 2: "neutral"}
        contra_idx = next(
            (int(idx) for idx, name in label_map.items() if "contradict" in str(name).lower()),
            0,
        )
        pairs = []
        for cand in candidates:
            pairs.append((original, cand))
            pairs.append((cand, original))
        with inference_mode():
            probs = model.predict(pairs, apply_softmax=True)
        scores = []
        for i in range(len(candidates)):
            fwd = float(probs[2 * i][contra_idx])
            rev = float(probs[2 * i + 1][contra_idx])
            scores.append(max(fwd, rev))
        return scores
    except Exception as exc:
        logger.warning("NLI contradiction check skipped (%s)", exc)
        return None


def filter_contradictions(original, candidates):
    """Drop candidates that contradict the original sentence (falls open if NLI is unavailable)."""
    scores = _nli_contradiction_probs(original, candidates)
    if scores is None:
        return candidates
    return [c for c, score in zip(candidates, scores) if score < NLI_CONTRADICTION_THRESHOLD]


MAX_PARAPHRASE_TOKENS = 128
PARAPHRASER_META_FILE = "my_quilbot_meta.json"
MODE_PREFIXES = {
    "standard": "paraphrase: ",
    "fluency": "fluency: ",
    "formal": "formal: ",
    "academic": "academic: ",
    "simple": "simple: ",
    "creative": "creative: ",
    "expand": "expand: ",
    "shorten": "shorten: ",
}
_meta_cache = {"key": None, "mode_prefixes": False, "version": None}


def _paraphraser_meta():
    """Read my_quilbot_meta.json cached by path+mtime."""
    meta_path = MODEL_PATH / PARAPHRASER_META_FILE
    try:
        mtime = meta_path.stat().st_mtime
    except OSError:
        return False, None
    key = (str(meta_path), mtime)
    if _meta_cache["key"] != key:
        enabled, version = False, None
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                enabled = bool(data.get("mode_prefixes"))
                version = data.get("version")
        except Exception:
            enabled, version = False, None
        _meta_cache.update({"key": key, "mode_prefixes": enabled, "version": version})
    return bool(_meta_cache["mode_prefixes"]), _meta_cache["version"]


def paraphraser_mode_prefixes():
    """True when PARAPHRASER_MODE_PREFIXES=1 or model dir has multi-mode metadata."""
    override = (os.getenv("PARAPHRASER_MODE_PREFIXES") or "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False
    enabled, _ = _paraphraser_meta()
    return enabled


def paraphraser_version():
    _, version = _paraphraser_meta()
    if isinstance(version, int):
        return version
    return 7 if paraphraser_mode_prefixes() else 6


def _move_inputs(inputs, model):
    device = getattr(model, "device", None)
    if device is not None and hasattr(inputs, "to"):
        return inputs.to(device)
    return inputs


def _clean_generated_text(text):
    """Strip stray empty/broken bracket artifacts (e.g. '(])', '()') and fix spacing."""
    s = (text or "").strip()
    if not s:
        return ""
    s = re.sub(r"\(\s*[\[\]]+\s*\)|\[\s*[\(\)]+\s*\]|\(\s*\)|\[\s*\]", "", s)
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def generate_candidates(sentence, num_candidates=3, temperature=0.80, top_p=0.86, mode="standard"):
    tokenizer, model = get_model("paraphraser")
    prefix = MODE_PREFIXES.get(mode, "paraphrase: ") if paraphraser_mode_prefixes() else "paraphrase: "
    inputs = tokenizer(prefix + sentence, return_tensors="pt")
    in_len = inputs.input_ids.shape[-1]
    # Too long for the model: keep the original instead of silently cutting it.
    if in_len > MAX_PARAPHRASE_TOKENS:
        return []
    inputs = _move_inputs(inputs, model)
    # Keep generation length tight so decoding stays fast and GPU memory stays very low.
    len_mult = 1.65 if mode == "expand" else 1.35
    max_len = min(MAX_PARAPHRASE_TOKENS, max(24, int(in_len * len_mult) + 6))

    # Single-pass lightweight sampling: 1 model.generate() call keeps VRAM minimal
    # and cuts latency roughly in half compared to running beam + sampling separately.
    with inference_mode():
        out_ids = model.generate(
            **inputs,
            max_length=max_len,
            do_sample=True,
            top_p=top_p,
            temperature=temperature,
            num_return_sequences=max(1, num_candidates),
        )
    texts = [
        cleaned
        for t in tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        if (cleaned := _clean_generated_text(t))
    ]
    if not texts:
        return []
    similarities = semantic_similarities(sentence, texts)
    return [(t, word_overlap(sentence, t), sim) for t, sim in zip(texts, similarities)]


def pick_best(candidates, original, similarity_min=0.85, overlap_min=0.10, overlap_max=0.55):
    valid = [
        c for c in candidates
        if c[2] >= similarity_min
        and overlap_min <= c[1] <= overlap_max
        and not introduces_new_entities(original, c[0])
    ]
    if valid:
        return max(valid, key=lambda c: _candidate_score(original, c))
    return None


def _candidate_score(original, candidate, mode="standard", target_ratio=None):
    """Composite QuillBot-style ranker balancing meaning, novelty, length fit, and clean ending."""
    text, overlap, similarity = candidate
    # Prioritize meaning preservation first, then lexical novelty (more distinct phrasing),
    # then target-length fit for shorten/expand modes.
    score = 0.80 * similarity + 0.10 * (1.0 - overlap)

    src_len = max(len(original.split()), 1)
    ratio = len(text.split()) / src_len
    if target_ratio is not None:
        score += 0.10 * max(0.0, 1.0 - abs(ratio - target_ratio) / 0.8)
    elif mode == "shorten":
        score += 0.10 * max(0.0, 1.0 - abs(ratio - 0.72) / 0.8)
    elif mode == "expand":
        score += 0.10 * max(0.0, 1.0 - abs(ratio - 1.35) / 1.0)

    # Slight penalty when ending punctuation vanishes unexpectedly.
    if original.rstrip().endswith((".", "!", "?")) and not text.rstrip().endswith((".", "!", "?")):
        score -= 0.08
    return score


# Modes only tune sampling and filtering of the one paraphraser model; none is
# separately fine-tuned. "ratio" bounds candidate/original word count.
BASE_SETTINGS = dict(temperature=0.80, top_p=0.86, num_candidates=3, similarity_min=0.85,
                     overlap_min=0.10, overlap_max=0.78, ratio=(0.0, 99.0))
MODES = {
    "standard": {},
    "fluency": dict(temperature=0.65, similarity_min=0.88, overlap_max=0.82),
    "formal": dict(temperature=0.72, top_p=0.85, similarity_min=0.87),
    "academic": dict(temperature=0.72, top_p=0.85, similarity_min=0.86),
    "simple": dict(temperature=0.72, top_p=0.82, ratio=(0.0, 1.1)),
    "creative": dict(temperature=1.00, top_p=0.92, num_candidates=4, similarity_min=0.80),
    "expand": dict(num_candidates=4, ratio=(1.1, 2.0)),
    "shorten": dict(num_candidates=4, overlap_max=0.80, ratio=(0.0, 0.9)),
}
Mode = Literal["standard", "fluency", "formal", "academic", "simple", "creative", "expand", "shorten"]
Engine = Literal["auto", "t5", "ollama", "openai_compat"]


def mode_settings(mode="standard", level=2):
    """Level 1 changes fewer words, level 3 more."""
    settings = {**BASE_SETTINGS, **MODES[mode]}
    if level == 1:
        settings["similarity_min"] += 0.04
        settings["overlap_max"] += 0.15
    elif level == 3:
        settings["temperature"] += 0.2
        settings["overlap_max"] -= 0.10
    return settings


def term_pattern(term):
    return re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)


def keep_frozen(original, candidate, terms):
    """Returns the candidate with original casing restored per occurrence, or None if a term was lost."""
    for term in terms:
        pattern = term_pattern(term)
        found = pattern.findall(original)
        if len(pattern.findall(candidate)) < len(found):
            return None
        if found:
            originals = iter(found)
            candidate = pattern.sub(lambda m, it=originals, fallback=found[0]: next(it, fallback), candidate)
    return candidate


def _filter_llm_alternatives(sentence, raw_alts, freeze_words=()):
    normalize = lambda t: " ".join(re.findall(r"\w+", t.lower()))
    seen, alternatives = {normalize(sentence)}, []
    for text in raw_alts:
        checked = keep_frozen(sentence, text, freeze_words)
        if checked is None or normalize(checked) in seen:
            continue
        if introduces_new_entities(sentence, checked):
            continue
        seen.add(normalize(checked))
        alternatives.append(checked)
        if len(alternatives) == 3:
            break
    return alternatives


def _paraphrase_with_engine(sentence, chosen, mode="standard", level=2, freeze_words=()):
    if chosen in ("ollama", "openai_compat"):
        raw_alts = providers.llm_paraphrase(chosen, sentence, mode, level, freeze_words)
        return _filter_llm_alternatives(sentence, raw_alts, freeze_words)

    settings = mode_settings(mode, level)
    candidates = generate_candidates(
        sentence, settings["num_candidates"], settings["temperature"], settings["top_p"], mode)
    normalize = lambda t: " ".join(re.findall(r"\w+", t.lower()))
    seen, alternatives = {normalize(sentence)}, []
    low, high = settings["ratio"]
    ranked = sorted(candidates, key=lambda c: _candidate_score(sentence, c, mode=mode), reverse=True)
    survivors = []
    for text, overlap, similarity in ranked:
        text = keep_frozen(sentence, text, freeze_words)
        if text is None or normalize(text) in seen:
            continue
        if not low <= len(text.split()) / max(len(sentence.split()), 1) <= high:
            continue
        if pick_best([(text, overlap, similarity)], sentence, settings["similarity_min"],
                     settings["overlap_min"], settings["overlap_max"]):
            seen.add(normalize(text))
            survivors.append(text)
    if not survivors:
        return []
    # Run NLI contradiction gate only on surviving candidates (fast: usually <= 6 short pairs).
    return filter_contradictions(sentence, survivors)[:3]


def paraphrase(sentence, mode="standard", level=2, freeze_words=(), engine=None):
    """Up to three distinct rewrites that pass every safety gate, best first."""
    chosen = providers.resolve_engine(engine, MODEL_PATH.is_dir())
    return _paraphrase_with_engine(sentence, chosen, mode, level, freeze_words)


# ============================================================
# GRAMMAR CORRECTION
# ============================================================

GRAMMAR_CHUNK_WORDS = 60
GRAMMAR_BATCH_SIZE = 8


def grammar_chunks(line):
    """One chunk per sentence; very long run-on sentences are split by words."""
    chunks = []
    for sentence in split_sentences(line, require_capital=False):
        words = sentence.split()
        for i in range(0, len(words), GRAMMAR_CHUNK_WORDS):
            chunks.append(" ".join(words[i:i + GRAMMAR_CHUNK_WORDS]))
    return chunks


def _correct_grammar_with_engine(text, chosen):
    """Corrects grammar sentence-by-sentence, batching LLM calls to avoid N+1 latency."""
    if not text or not text.strip():
        return "", False, []

    lines = [grammar_chunks(line) for line in text.strip().split("\n")]
    chunks = [c for line in lines for c in line]

    if chosen in ("ollama", "openai_compat"):
        outputs = providers.llm_grammar_batch(chosen, chunks)
    else:
        tokenizer, model = get_model("grammar")
        outputs = []
        for i in range(0, len(chunks), GRAMMAR_BATCH_SIZE):
            inputs = tokenizer(
                ["grammar: " + c for c in chunks[i:i + GRAMMAR_BATCH_SIZE]],
                return_tensors="pt", padding=True, truncation=True, max_length=512,
            )
            inputs = _move_inputs(inputs, model)
            with inference_mode():
                output_ids = model.generate(**inputs, max_length=512, num_beams=5)
            outputs += tokenizer.batch_decode(output_ids, skip_special_tokens=True)

    line_numbers = [n for n, line in enumerate(lines) for _ in line]
    changes = [dict(original=c, corrected=o, changed=c != o, confident=word_overlap(c, o) >= 0.5, line=n)
               for c, o, n in zip(chunks, outputs, line_numbers)]
    confident = all(change["confident"] for change in changes)
    remaining = iter(outputs)
    corrected = "\n".join(" ".join(next(remaining) for _ in line) for line in lines)
    return corrected, confident, changes


def correct_grammar(text, engine=None):
    """
    Corrects grammatical errors sentence by sentence (so long text is never
    truncated), preserving line breaks. Returns (corrected, confident, changes).
    """
    if not text or not text.strip():
        return "", False, []
    chosen = providers.resolve_engine(engine, MODEL_PATH.is_dir())
    return _correct_grammar_with_engine(text, chosen)


# ============================================================
# SYNONYM LOOKUP (WordNet + BERT contextual re-ranking)
# ============================================================

def wordnet_synsets(word):
    """Returns [] if WordNet is missing and cannot be downloaded."""
    try:
        import nltk
        from nltk.corpus import wordnet
        try:
            return wordnet.synsets(word)
        except LookupError:
            nltk.download("wordnet", quiet=True)
            return wordnet.synsets(word)
    except (ImportError, LookupError):
        logger.warning("WordNet is unavailable; run: python -m nltk.downloader wordnet")
        return []


def get_wordnet_candidates(word):
    candidates = set()
    for syn in wordnet_synsets(word):
        for lemma in syn.lemmas():
            name = lemma.name().replace('_', ' ')
            if name.lower() != word.lower() and ' ' not in name:
                candidates.add(name.lower())
    return candidates


def get_contextual_synonyms(sentence, target_word, max_results=5):
    """
    Uses WordNet to generate candidate synonyms, then re-ranks them
    using BERT's masked-language-model predictions for the target
    word's position in THIS specific sentence — filters out synonyms
    that are technically valid in isolation but don't fit the context
    (e.g. "felicitous" for "happy" in "I am very happy").
    """
    target_word = target_word.strip()
    if not target_word:
        return []
    match = re.search(rf'(?<!\w){re.escape(target_word)}(?!\w)', sentence, re.IGNORECASE)
    if not match:
        return []

    candidates = get_wordnet_candidates(target_word)
    if not candidates:
        return []

    # Only a window around the word is masked, to stay within BERT's input limit.
    before = sentence[max(0, match.start() - 500):match.start()].replace("[MASK]", "")
    after = sentence[match.end():match.end() + 500].replace("[MASK]", "")
    masked_sentence = f"{before}[MASK]{after}"

    fill_mask = get_model("fill_mask")
    with inference_mode():
        predictions = fill_mask(masked_sentence, top_k=100)
    bert_ranked_words = {p['token_str'].strip().lower(): p['score'] for p in predictions}

    scored = [(c, bert_ranked_words.get(c, 0.0)) for c in candidates]
    scored.sort(key=lambda x: -x[1])
    return [w for w, s in scored[:max_results] if s > 0]


# ============================================================
# ROUTES
# ============================================================

def _has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _ml_deps():
    has_torch = _has_module("torch")
    has_transformers = _has_module("transformers")
    has_st = _has_module("sentence_transformers")
    has_nltk = _has_module("nltk")
    weights_available = MODEL_PATH.is_dir() or bool(_hf_model_repo())
    return {
        "paraphrase": has_torch and has_transformers and has_st and weights_available,
        "grammar": has_torch and has_transformers,
        "synonyms": has_torch and has_transformers and has_nltk,
        "summarize": has_st,
    }


def _build_capabilities(provider_info, ml=None):
    if ml is None:
        ml = _ml_deps()
    avail = provider_info["available_engines"]
    if "t5" in avail:
        avail["t5"]["mode_prefixes"] = paraphraser_mode_prefixes()
        avail["t5"]["version"] = paraphraser_version()
    llm_ready = avail["openai_compat"]["ready"] or avail["ollama"]["ready"]
    return {
        "paraphrase": llm_ready or ml["paraphrase"],
        "grammar": llm_ready or ml["grammar"],
        "synonyms": llm_ready or ml["synonyms"],
        "summarize": llm_ready or ml["summarize"],
        "ai_detection": False,
        "engines": provider_info,
    }


def _run_with_engine(requested, fn, feature="paraphrase"):
    ml = _ml_deps()
    chain = providers.fallback_chain(requested, ml.get(feature, ml["paraphrase"]))
    for idx, chosen in enumerate(chain):
        try:
            return chosen, fn(chosen)
        except (providers.ProviderError, ModelUnavailable) as exc:
            if idx < len(chain) - 1:
                logger.warning("Engine %s failed (%s); falling back to %s", chosen, exc, chain[idx + 1])
                continue
            raise


@app.get("/")
def root():
    return {"status": "AI Writing Assistant backend is running"}


@app.get("/capabilities")
def capabilities():
    ml = _ml_deps()
    p = providers.provider_status(ml["paraphrase"])
    return _build_capabilities(p, ml)


@app.get("/health")
def health():
    """Reports load state without triggering any model load."""
    ml = _ml_deps()
    p = providers.provider_status(ml["paraphrase"])
    return {
        "status": "ok",
        "capabilities": _build_capabilities(p, ml),
        "paraphraser_weights_found": MODEL_PATH.is_dir() or bool(_hf_model_repo()),
        "paraphraser_mode_prefixes": paraphraser_mode_prefixes(),
        "paraphraser_version": paraphraser_version(),
        "engines": p,
        "models": {n: {"loaded": n in _models, "error": _errors.get(n)} for n in LOADERS},
    }


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


# --- Single sentence ---

class ParaphraseOptions(TextRequest):
    mode: Mode = "standard"
    synonyms_level: int = Field(2, ge=1, le=3)
    freeze_words: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]] = Field(
        default_factory=list, max_length=20)
    engine: Optional[Engine] = None
    polish_grammar: bool = False


class SentenceResult(BaseModel):
    original: str
    paraphrased: str
    confident: bool
    alternatives: list[str] = []


def _maybe_polish_grammar(sentence, alternatives, chosen, enabled, dedupe=True):
    """Optional QuillBot-style downstream grammar cleanup pass."""
    if not enabled or not alternatives:
        return alternatives
    try:
        if chosen in ("ollama", "openai_compat"):
            cleaned = providers.llm_grammar_batch(chosen, alternatives)
        else:
            tokenizer, model = get_model("grammar")
            inputs = tokenizer(
                ["grammar: " + a for a in alternatives],
                return_tensors="pt", padding=True, truncation=True, max_length=512,
            )
            inputs = _move_inputs(inputs, model)
            with inference_mode():
                output_ids = model.generate(**inputs, max_length=512, num_beams=4)
            cleaned = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    except Exception as exc:
        logger.warning("Downstream grammar polish skipped (%s)", exc)
        return alternatives
    if not dedupe:
        return [(fixed or orig_alt).strip() for orig_alt, fixed in zip(alternatives, cleaned)]
    seen = set()
    polished = []
    for orig_alt, fixed in zip(alternatives, cleaned):
        text = (fixed or orig_alt).strip()
        key = " ".join(re.findall(r"\w+", text.lower()))
        if text and key not in seen:
            seen.add(key)
            polished.append(text)
    return polished or alternatives


def _to_sentence_result(sentence, alternatives):
    return SentenceResult(original=sentence, paraphrased=alternatives[0] if alternatives else sentence,
                          confident=bool(alternatives), alternatives=alternatives)


def rewrite(sentence, request):
    alternatives = paraphrase(sentence, request.mode, request.synonyms_level, request.freeze_words, request.engine)
    return _to_sentence_result(sentence, alternatives)


class ParaphraseRequest(ParaphraseOptions):
    text: str = Field(min_length=1, max_length=1000)


@app.post("/paraphrase", response_model=SentenceResult)
def paraphrase_endpoint(request: ParaphraseRequest, response: Response):
    def run_single(chosen):
        alts = _paraphrase_with_engine(request.text, chosen, request.mode, request.synonyms_level, request.freeze_words)
        alts = _maybe_polish_grammar(request.text, alts, chosen, request.polish_grammar)
        return _to_sentence_result(request.text, alts)

    used, result = _run_with_engine(request.engine, run_single)
    response.headers["X-Rewrite-Engine"] = used
    return result


# --- Full paragraph ---

class ParagraphRequest(ParaphraseOptions):
    pass


class ParagraphResponse(BaseModel):
    original: str
    paraphrased: str
    sentences: list[SentenceResult]


@app.post("/paraphrase-paragraph", response_model=ParagraphResponse)
def paraphrase_paragraph_endpoint(request: ParagraphRequest, response: Response):
    line_sentences = [split_sentences(line) for line in request.text.strip().split("\n")]
    flat = [s for line in line_sentences for s in line]

    def run_paragraph(chosen):
        if chosen in ("ollama", "openai_compat"):
            raw_batch = providers.llm_paraphrase_batch(
                chosen, flat, request.mode, request.synonyms_level, request.freeze_words
            )
            results = [
                _to_sentence_result(s, _filter_llm_alternatives(s, alts, request.freeze_words))
                for s, alts in zip(flat, raw_batch)
            ]
        else:
            results = [
                _to_sentence_result(
                    s,
                    _paraphrase_with_engine(s, chosen, request.mode, request.synonyms_level, request.freeze_words),
                )
                for s in flat
            ]
        if request.polish_grammar and results:
            polished_top = _maybe_polish_grammar(
                request.text, [r.paraphrased for r in results], chosen, True, dedupe=False
            )
            if len(polished_top) == len(results):
                results = [
                    SentenceResult(
                        original=r.original,
                        paraphrased=p,
                        confident=r.confident,
                        alternatives=[p, *[a for a in r.alternatives if a != p]][:3] if r.alternatives else [],
                    )
                    for r, p in zip(results, polished_top)
                ]
        return results

    used, results = _run_with_engine(request.engine, run_paragraph)
    response.headers["X-Rewrite-Engine"] = used

    it = iter(results)
    output_lines = [" ".join(next(it).paraphrased for _ in line) for line in line_sentences]
    return ParagraphResponse(
        original=request.text,
        paraphrased="\n".join(output_lines),
        sentences=results,
    )


# --- Synonym lookup (context-aware) ---

class SynonymRequest(TextRequest):
    word: str = Field(min_length=1, max_length=64)
    engine: Optional[Engine] = None


class SynonymResponse(BaseModel):
    word: str
    synonyms: list[str]


@app.post("/synonyms", response_model=SynonymResponse)
def synonyms_endpoint(request: SynonymRequest, response: Response):
    used, syns = _run_with_engine(
        request.engine,
        lambda chosen: (
            providers.llm_synonyms(chosen, request.text, request.word)
            if chosen in ("ollama", "openai_compat")
            else get_contextual_synonyms(request.text, request.word)
        ),
        feature="synonyms",
    )
    response.headers["X-Rewrite-Engine"] = used
    return SynonymResponse(word=request.word, synonyms=syns)
# ============================================================
# GRAMMAR CORRECTION ENDPOINT
# ============================================================

class GrammarRequest(TextRequest):
    engine: Optional[Engine] = None


class GrammarResponse(BaseModel):
    original: str
    corrected: str
    confident: bool
    changes: list[dict] = []


@app.post("/grammar", response_model=GrammarResponse)
def grammar_endpoint(request: GrammarRequest, response: Response):
    used, (corrected, confident, changes) = _run_with_engine(
        request.engine,
        lambda chosen: _correct_grammar_with_engine(request.text, chosen),
        feature="grammar",
    )
    response.headers["X-Rewrite-Engine"] = used
    return GrammarResponse(
        original=request.text,
        corrected=corrected,
        changes=changes,
        confident=confident,
    )


# ============================================================
# EXTRACTIVE SUMMARIZER (reuses the MiniLM embedder)
# ============================================================

def embed(sentences):
    with inference_mode():
        return get_model("embedder").encode(sentences, convert_to_tensor=True).tolist()


def cosine(a, b):
    norm = (sum(x * x for x in a) * sum(x * x for x in b)) ** 0.5
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def key_sentences(sentences, ratio):
    """Centroid similarity plus small position/length bias, picked with MMR; original order."""
    count = max(1, round(len(sentences) * ratio))
    if count >= len(sentences):
        return sentences
    vectors = embed(sentences)
    centroid = [sum(column) / len(vectors) for column in zip(*vectors)]
    scores = [cosine(v, centroid) + 0.1 * (1 - i / len(sentences)) + 0.05 * min(len(t.split()) / 20, 1)
              for i, (t, v) in enumerate(zip(sentences, vectors))]
    chosen = []
    while len(chosen) < count:
        rest = [i for i in range(len(sentences)) if i not in chosen]
        chosen.append(max(rest, key=lambda i: 0.7 * scores[i]
                          - 0.3 * max((cosine(vectors[i], vectors[j]) for j in chosen), default=0)))
    return [sentences[i] for i in sorted(chosen)]


class SummarizeRequest(TextRequest):
    text: str = Field(min_length=1, max_length=20000)
    length: Literal["short", "medium", "long"] = "medium"
    format: Literal["paragraph", "bullets"] = "paragraph"
    engine: Optional[Engine] = None


@app.post("/summarize")
def summarize_endpoint(request: SummarizeRequest, response: Response):
    def run_summary(chosen):
        if chosen in ("ollama", "openai_compat"):
            summary = providers.llm_summarize(chosen, request.text, request.length, request.format)
            return {
                "summary": summary,
                "original_words": len(request.text.split()),
                "summary_words": len(summary.replace("•", "").split()),
                "mode": "abstractive",
            }
        sentences = [s for line in request.text.split("\n") for s in split_sentences(line, require_capital=False)]
        if not sentences:
            return {
                "summary": "",
                "original_words": len(request.text.split()),
                "summary_words": 0,
                "mode": "extractive",
            }
        picked = key_sentences(sentences, {"short": 0.2, "medium": 0.4, "long": 0.6}[request.length])
        summary = "\n".join(f"• {s}" for s in picked) if request.format == "bullets" else " ".join(picked)
        return {
            "summary": summary,
            "original_words": len(request.text.split()),
            "summary_words": sum(len(s.split()) for s in picked),
            "mode": "extractive",
        }

    used, body = _run_with_engine(request.engine, run_summary, feature="summarize")
    response.headers["X-Rewrite-Engine"] = used
    return body
