"""Local CPU Kokoro-82M v1.0 ONNX TTS engine with Apache-2.0 IPA G2P and zero GPL dependencies."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import math
import os
import re
import struct
import tempfile
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rigslate_server.errors import AudioSynthesisError, ModelIntegrityError, ModelMissingError
from rigslate_server.media.subtitles import SubtitleSegment, split_narration_into_sentences

KOKORO_SAMPLE_RATE = 24000
KOKORO_MAX_PHONEME_TOKENS = 510
_SAFETENSORS_MAX_HEADER_BYTES = 1_048_576
_DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class VoiceProfile:
    """Curated Kokoro-82M speaker voice metadata."""

    voice_id: str
    name: str
    accent: str
    gender: str
    style: str
    british: bool
    model_id: str
    filename: str


@dataclass(frozen=True)
class VoiceoverResult:
    """Synthesized narration WAV output with exact per-sentence subtitle timings."""

    wav_path: Path
    duration_sec: float
    sample_rate: int
    segments: list[SubtitleSegment]
    voice_id: str
    model_used: str
    oov_words: list[str]


KOKORO_VOICES: tuple[VoiceProfile, ...] = (
    VoiceProfile(
        voice_id="af_heart",
        name="Heart",
        accent="American English",
        gender="Female",
        style="Warm cinematic",
        british=False,
        model_id="kokoro_voice_af_heart",
        filename="af_heart.safetensors",
    ),
    VoiceProfile(
        voice_id="af_bella",
        name="Bella",
        accent="American English",
        gender="Female",
        style="Expressive storytelling",
        british=False,
        model_id="kokoro_voice_af_bella",
        filename="af_bella.safetensors",
    ),
    VoiceProfile(
        voice_id="am_adam",
        name="Adam",
        accent="American English",
        gender="Male",
        style="Deep trailer narrator",
        british=False,
        model_id="kokoro_voice_am_adam",
        filename="am_adam.safetensors",
    ),
    VoiceProfile(
        voice_id="am_michael",
        name="Michael",
        accent="American English",
        gender="Male",
        style="Crisp documentary",
        british=False,
        model_id="kokoro_voice_am_michael",
        filename="am_michael.safetensors",
    ),
    VoiceProfile(
        voice_id="bf_emma",
        name="Emma",
        accent="British English",
        gender="Female",
        style="Classic refined",
        british=True,
        model_id="kokoro_voice_bf_emma",
        filename="bf_emma.safetensors",
    ),
    VoiceProfile(
        voice_id="bm_george",
        name="George",
        accent="British English",
        gender="Male",
        style="Authoritative cinema narrator",
        british=True,
        model_id="kokoro_voice_bm_george",
        filename="bm_george.safetensors",
    ),
)

_VOICE_PROFILE_MAP: dict[str, VoiceProfile] = {
    profile.voice_id: profile for profile in KOKORO_VOICES
}

# Exact Kokoro-82M v1.0 phoneme vocabulary from onnx-community/Kokoro-82M-v1.0-ONNX/tokenizer.json.
KOKORO_VOCAB: dict[str, int] = {
    "$": 0,
    ";": 1,
    ":": 2,
    ",": 3,
    ".": 4,
    "!": 5,
    "?": 6,
    "\u2014": 9,
    "\u2026": 10,
    '"': 11,
    "(": 12,
    ")": 13,
    "\u201c": 14,
    "\u201d": 15,
    " ": 16,
    "\u0303": 17,
    "\u02a3": 18,
    "\u02a5": 19,
    "\u02a6": 20,
    "\u02a8": 21,
    "\u1d5d": 22,
    "\uab67": 23,
    "A": 24,
    "I": 25,
    "O": 31,
    "Q": 33,
    "S": 35,
    "T": 36,
    "W": 39,
    "Y": 41,
    "\u1d4a": 42,
    "a": 43,
    "b": 44,
    "c": 45,
    "d": 46,
    "e": 47,
    "f": 48,
    "h": 50,
    "i": 51,
    "j": 52,
    "k": 53,
    "l": 54,
    "m": 55,
    "n": 56,
    "o": 57,
    "p": 58,
    "q": 59,
    "r": 60,
    "s": 61,
    "t": 62,
    "u": 63,
    "v": 64,
    "w": 65,
    "x": 66,
    "y": 67,
    "z": 68,
    "\u0251": 69,
    "\u0250": 70,
    "\u0252": 71,
    "\u00e6": 72,
    "\u03b2": 75,
    "\u0254": 76,
    "\u0255": 77,
    "\u00e7": 78,
    "\u0256": 80,
    "\u00f0": 81,
    "\u02a4": 82,
    "\u0259": 83,
    "\u025a": 85,
    "\u025b": 86,
    "\u025c": 87,
    "\u025f": 90,
    "\u0261": 92,
    "\u0265": 99,
    "\u0268": 101,
    "\u026a": 102,
    "\u029d": 103,
    "\u026f": 110,
    "\u0270": 111,
    "\u014b": 112,
    "\u0273": 113,
    "\u0272": 114,
    "\u0274": 115,
    "\u00f8": 116,
    "\u0278": 118,
    "\u03b8": 119,
    "\u0153": 120,
    "\u0279": 123,
    "\u027e": 125,
    "\u027b": 126,
    "\u0281": 128,
    "\u027d": 129,
    "\u0282": 130,
    "\u0283": 131,
    "\u0288": 132,
    "\u02a7": 133,
    "\u028a": 135,
    "\u028b": 136,
    "\u028c": 138,
    "\u0263": 139,
    "\u0264": 140,
    "\u03c7": 142,
    "\u028e": 143,
    "\u0292": 147,
    "\u0294": 148,
    "\u02c8": 156,
    "\u02cc": 157,
    "\u02d0": 158,
    "\u02b0": 162,
    "\u02b2": 164,
    "\u2193": 169,
    "\u2192": 171,
    "\u2197": 172,
    "\u2198": 173,
    "\u1d7b": 177,
}

_KOKORO_VOWEL_PHONEMES: frozenset[str] = frozenset(
    "AIOQWYaeiou\u0251\u0250\u0252\u00e6\u0254\u0259\u025a\u025b\u025c\u0268\u026a\u00f8\u0153\u028a\u028c\u1d7b"
)
_STRESS_MARKS: frozenset[str] = frozenset("\u02c8\u02cc")
_SIBILANT_ENDINGS: frozenset[str] = frozenset("sz\u0283\u0292\u02a7\u02a4")
_VOICELESS_ENDINGS: frozenset[str] = frozenset("ptkf\u03b8")
_VOICELESS_ED_ENDINGS: frozenset[str] = frozenset("pkfs\u0283\u02a7\u03b8")
_ALVEOLAR_STOP_ENDINGS: frozenset[str] = frozenset("td\u027e")
_ASCII_VOWELS: frozenset[str] = frozenset("aeiouyAEIOUY")
_OPENING_PUNCT: frozenset[str] = frozenset('("\u201c')
_CLOSING_NO_SPACE_BEFORE: frozenset[str] = frozenset(';:,.!?\u2026)"\u201d')
_TITLE_ABBREVIATIONS: frozenset[str] = frozenset({"dr", "mr", "mrs", "ms", "prof", "st"})

_LETTER_PHONEMES: dict[str, str] = {
    "A": "\u02c8A",
    "B": "b\u02c8i",
    "C": "s\u02c8i",
    "D": "d\u02c8i",
    "E": "\u02c8i",
    "F": "\u02c8\u025bf",
    "G": "\u02a4\u02c8i",
    "H": "\u02c8A\u02a7",
    "I": "\u02c8I",
    "J": "\u02a4\u02c8A",
    "K": "k\u02c8A",
    "L": "\u02c8\u025bl",
    "M": "\u02c8\u025bm",
    "N": "\u02c8\u025bn",
    "O": "\u02c8O",
    "P": "p\u02c8i",
    "Q": "kj\u02c8u",
    "R": "\u02c8\u0251\u0279",
    "S": "\u02c8\u025bs",
    "T": "t\u02c8i",
    "U": "j\u02c8u",
    "V": "v\u02c8i",
    "W": "d\u02c8\u028cb\u1d4alj\u02ccu",
    "X": "\u02c8\u025bks",
    "Y": "w\u02c8I",
    "Z": "z\u02c8i",
}

_ONES_WORDS: tuple[str, ...] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS_WORDS: tuple[str, ...] = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_SCALE_WORDS: tuple[tuple[int, str], ...] = (
    (1_000_000_000_000, "trillion"),
    (1_000_000_000, "billion"),
    (1_000_000, "million"),
    (1_000, "thousand"),
)
_ORDINAL_EXCEPTIONS: dict[str, str] = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
_CURRENCY_WORDS: dict[str, tuple[str, str]] = {
    "$": ("dollar", "dollars"),
    "\u00a3": ("pound", "pounds"),
    "\u20ac": ("euro", "euros"),
}

_TOKEN_RE = re.compile(
    r"[\$\u00a3\u20ac]\d+(?:,\d{3})*(?:\.\d+)?%?"
    r"|\d+(?:,\d{3})*(?:\.\d+)?(?:(?:st|nd|rd|th)\b|%)"
    r"|\d+(?:,\d{3})*(?:\.\d+)?"
    r"|[A-Za-z]+(?:['\u2019-][A-Za-z0-9]+)*"
    r"|\.\.\."
    r"|[;:,.!?\u2014\u2013\u2026\"()\u201c\u201d]"
)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ALNUM_SPLIT_RE = re.compile(r"[A-Za-z]+|\d+")
_CURRENCY_RE = re.compile(r"^([\$\u00a3\u20ac])(\d+(?:,\d{3})*(?:\.\d+)?)(%?)$")
_ORDINAL_RE = re.compile(r"^(\d+)(st|nd|rd|th)$", re.IGNORECASE)
_PERCENT_RE = re.compile(r"^(\d+(?:,\d{3})*(?:\.\d+)?)%$")
_DECIMAL_RE = re.compile(r"^(\d+(?:,\d{3})*)\.(\d+)$")
_INT_RE = re.compile(r"^\d+(?:,\d{3})*$")


def get_voice_profile(voice_id: str) -> VoiceProfile:
    """Return the VoiceProfile for voice_id or raise ValueError if unsupported."""
    profile = _VOICE_PROFILE_MAP.get(voice_id)
    if profile is None:
        valid = ", ".join(p.voice_id for p in KOKORO_VOICES)
        raise ValueError(f"Unsupported Kokoro voice_id '{voice_id}'. Available voices: {valid}.")
    return profile


def _flatten_lexicon(raw: dict[str, Any]) -> dict[str, str]:
    flat: dict[str, str] = {}
    for word, entry in raw.items():
        if isinstance(entry, str) and entry:
            flat[word] = entry
        elif isinstance(entry, dict):
            default_val = entry.get("DEFAULT")
            if isinstance(default_val, str) and default_val:
                flat[word] = default_val
            else:
                for val in entry.values():
                    if isinstance(val, str) and val:
                        flat[word] = val
                        break
    return flat


@lru_cache(maxsize=2)
def _load_lexicon_pair(british: bool) -> tuple[dict[str, str], dict[str, str]]:
    """Load and cache the bundled Apache-2.0 Misaki gold and silver IPA lexicons."""
    prefix = "gb" if british else "us"
    gold_path = _DATA_DIR / f"{prefix}_gold.json.gz"
    silver_path = _DATA_DIR / f"{prefix}_silver.json.gz"
    gold_raw: dict[str, Any] = json.loads(gzip.decompress(gold_path.read_bytes()).decode("utf-8"))
    silver_raw: dict[str, Any] = json.loads(
        gzip.decompress(silver_path.read_bytes()).decode("utf-8")
    )
    return _flatten_lexicon(gold_raw), _flatten_lexicon(silver_raw)


def _int_under_thousand_to_words(value: int) -> list[str]:
    words: list[str] = []
    hundreds, rem = divmod(value, 100)
    if hundreds:
        words.extend([_ONES_WORDS[hundreds], "hundred"])
    if rem:
        if rem < 20:
            words.append(_ONES_WORDS[rem])
        else:
            tens, ones = divmod(rem, 10)
            words.append(_TENS_WORDS[tens])
            if ones:
                words.append(_ONES_WORDS[ones])
    return words


def _integer_to_words(value: int) -> list[str]:
    """Convert a non-negative integer into English words without third-party dependencies."""
    if value < 0:
        return ["minus", *_integer_to_words(-value)]
    if value == 0:
        return ["zero"]
    if value >= 1_000_000_000_000_000:
        return [_ONES_WORDS[int(digit)] for digit in str(value)]

    words: list[str] = []
    remaining = value
    for scale_value, scale_name in _SCALE_WORDS:
        chunk, remaining = divmod(remaining, scale_value)
        if chunk:
            words.extend(_int_under_thousand_to_words(chunk))
            words.append(scale_name)
    if remaining:
        words.extend(_int_under_thousand_to_words(remaining))
    return words


def _year_to_words(year: int) -> list[str]:
    """Speak four-digit years naturally (e.g. 1984 -> nineteen eighty four)."""
    if 2000 <= year <= 2009:
        return _integer_to_words(year)
    century, rem = divmod(year, 100)
    century_words = _integer_to_words(century)
    if rem == 0:
        return [*century_words, "hundred"]
    if rem < 10:
        return [*century_words, "oh", _ONES_WORDS[rem]]
    return [*century_words, *_int_under_thousand_to_words(rem)]


def _ordinal_to_words(value: int) -> list[str]:
    words = _integer_to_words(value)
    last = words[-1]
    if last in _ORDINAL_EXCEPTIONS:
        words[-1] = _ORDINAL_EXCEPTIONS[last]
    elif last.endswith("y"):
        words[-1] = f"{last[:-1]}ieth"
    else:
        words[-1] = f"{last}th"
    return words


def _number_token_to_words(token: str) -> list[str] | None:
    """Expand currency, ordinal, percentage, decimal, year, or integer tokens into words."""
    currency_match = _CURRENCY_RE.fullmatch(token)
    if currency_match is not None:
        symbol, amount_str, pct = currency_match.groups()
        singular, plural = _CURRENCY_WORDS[symbol]
        clean_amount = amount_str.replace(",", "")
        if "." in clean_amount:
            whole_str, frac_str = clean_amount.split(".", 1)
            whole_val = int(whole_str)
            words = _integer_to_words(whole_val)
            words.append(singular if whole_val == 1 else plural)
            if len(frac_str) == 2 and int(frac_str) > 0:
                cents = int(frac_str)
                words.extend(["and", *_integer_to_words(cents), "cent" if cents == 1 else "cents"])
            elif int(frac_str) > 0:
                words = [
                    *_integer_to_words(whole_val),
                    "point",
                    *(_ONES_WORDS[int(d)] for d in frac_str),
                    plural,
                ]
        else:
            whole_val = int(clean_amount)
            words = [*_integer_to_words(whole_val), singular if whole_val == 1 else plural]
        if pct:
            words.append("percent")
        return words

    ordinal_match = _ORDINAL_RE.fullmatch(token)
    if ordinal_match is not None:
        return _ordinal_to_words(int(ordinal_match.group(1)))

    pct_match = _PERCENT_RE.fullmatch(token)
    if pct_match is not None:
        inner = _number_token_to_words(pct_match.group(1))
        return [*(inner or []), "percent"]

    dec_match = _DECIMAL_RE.fullmatch(token)
    if dec_match is not None:
        whole_val = int(dec_match.group(1).replace(",", ""))
        frac_digits = [_ONES_WORDS[int(d)] for d in dec_match.group(2)]
        return [*_integer_to_words(whole_val), "point", *frac_digits]

    int_match = _INT_RE.fullmatch(token)
    if int_match is not None:
        has_commas = "," in token
        digits = token.replace(",", "")
        if len(digits) > 1 and digits.startswith("0"):
            return [_ONES_WORDS[int(d)] for d in digits]
        value = int(digits)
        if not has_commas and len(digits) == 4 and 1100 <= value <= 2099:
            return _year_to_words(value)
        return _integer_to_words(value)

    return None


def _direct_lookup(word: str, gold: dict[str, str], silver: dict[str, str]) -> str | None:
    """Look up a word across gold then silver lexicons with case normalization."""
    for candidate in (word, word.lower(), word.capitalize()):
        hit = gold.get(candidate)
        if hit is not None:
            return hit
    for candidate in (word, word.lower(), word.capitalize()):
        hit = silver.get(candidate)
        if hit is not None:
            return hit
    return None


def _append_plural_s(stem_phonemes: str, *, british: bool) -> str:
    last_char = stem_phonemes[-1] if stem_phonemes else ""
    if last_char in _SIBILANT_ENDINGS:
        suffix = "\u026az" if british else "\u0259z"
        return f"{stem_phonemes}{suffix}"
    if last_char in _VOICELESS_ENDINGS:
        return f"{stem_phonemes}s"
    return f"{stem_phonemes}z"


def _append_past_ed(stem_phonemes: str, *, british: bool) -> str:
    last_char = stem_phonemes[-1] if stem_phonemes else ""
    if last_char in _ALVEOLAR_STOP_ENDINGS:
        suffix = "\u026ad" if british else "\u0259d"
        return f"{stem_phonemes}{suffix}"
    if last_char in _VOICELESS_ED_ENDINGS:
        return f"{stem_phonemes}t"
    return f"{stem_phonemes}d"


def _stem_candidates(base: str) -> list[str]:
    """Generate plausible English root spellings after suffix removal."""
    candidates: list[str] = [base]
    if base:
        candidates.append(f"{base}e")
    if len(base) >= 2 and base[-1] == base[-2] and base[-1].isalpha():
        candidates.append(base[:-1])
    if base.endswith("i") and len(base) >= 2:
        candidates.append(f"{base[:-1]}y")
    if base.endswith("y") and len(base) >= 2:
        candidates.append(f"{base[:-1]}ie")
    return candidates


def _lookup_morphological(
    word: str,
    gold: dict[str, str],
    silver: dict[str, str],
    *,
    british: bool,
) -> str | None:
    """Resolve inflected English words via morphological suffix stripping."""
    lower = word.lower()
    if len(lower) < 4:
        return None

    # Possessive 's / s'
    if lower.endswith("'s") and len(lower) > 3:
        stem_hit = _direct_lookup(word[:-2], gold, silver)
        if stem_hit is not None:
            return _append_plural_s(stem_hit, british=british)

    # -ing (running -> run, orbiting -> orbit, baking -> bake, dying -> die)
    if lower.endswith("ing") and len(lower) > 5:
        base = lower[:-3]
        for cand in _stem_candidates(base):
            hit = _direct_lookup(cand, gold, silver)
            if hit is not None:
                return f"{hit}\u026a\u014b"

    # -ed (rendered -> render, baked -> bake, planned -> plan, carried -> carry)
    if lower.endswith("ed") and len(lower) > 4:
        base = lower[:-2]
        for cand in _stem_candidates(base):
            hit = _direct_lookup(cand, gold, silver)
            if hit is not None:
                return _append_past_ed(hit, british=british)

    # -es (boxes -> box, cities -> city, watches -> watch)
    if lower.endswith("es") and len(lower) > 4:
        base = lower[:-2]
        for cand in _stem_candidates(base):
            hit = _direct_lookup(cand, gold, silver)
            if hit is not None:
                return _append_plural_s(hit, british=british)

    # -s (slates -> slate, rigs -> rig)
    if lower.endswith("s") and not lower.endswith("ss") and len(lower) > 3:
        hit = _direct_lookup(lower[:-1], gold, silver)
        if hit is not None:
            return _append_plural_s(hit, british=british)

    # -ly (quietly -> quiet, happily -> happy, gently -> gentle)
    if lower.endswith("ly") and len(lower) > 4:
        base = lower[:-2]
        ly_candidates = [base, f"{base}e", f"{base}le"]
        if base.endswith("i"):
            ly_candidates.insert(0, f"{base[:-1]}y")
        if base.endswith("al"):
            ly_candidates.append(base[:-2])
        for cand in ly_candidates:
            hit = _direct_lookup(cand, gold, silver)
            if hit is not None:
                return f"{hit}li"

    # Common derivational suffixes (-ness, -ment, -less, -ful)
    derivational: tuple[tuple[str, str], ...] = (
        ("ness", "n\u0259s"),
        ("ment", "m\u0259nt"),
        ("less", "l\u0259s"),
        ("ful", "f\u028al"),
    )
    for suffix, suffix_ipa in derivational:
        if lower.endswith(suffix) and len(lower) > len(suffix) + 2:
            base = lower[: -len(suffix)]
            for cand in _stem_candidates(base):
                hit = _direct_lookup(cand, gold, silver)
                if hit is not None:
                    return f"{hit}{suffix_ipa}"

    return None


def _grapheme_fallback(word: str, *, british: bool) -> str:
    """Rule-based English grapheme-to-Kokoro-IPA fallback for rare OOV words."""
    clean = re.sub(r"[^a-z]", "", word.lower())
    if not clean:
        return ""

    # Short consonant-only acronyms (e.g., GPU, HDR, VFX) are spoken letter-by-letter.
    if 2 <= len(clean) <= 5 and not any(ch in _ASCII_VOWELS for ch in clean):
        return " ".join(
            _LETTER_PHONEMES[ch.upper()] for ch in clean if ch.upper() in _LETTER_PHONEMES
        )

    r_sound = "" if british else "\u0279"
    r_tail = "\u02d0" if british else r_sound
    out: list[str] = []
    idx = 0
    length = len(clean)

    while idx < length:
        rem = clean[idx:]

        # Multi-character suffix and digraph rules.
        if rem.startswith("tion"):
            out.append("\u0283\u0259n")
            idx += 4
            continue
        if rem.startswith("sion"):
            out.append("\u0292\u0259n")
            idx += 4
            continue
        if rem.startswith("ough"):
            out.append("O")
            idx += 4
            continue
        if rem.startswith("tch"):
            out.append("\u02a7")
            idx += 3
            continue
        if rem.startswith("igh"):
            out.append("I")
            idx += 3
            continue
        if rem.startswith("dge"):
            out.append("\u02a4")
            idx += 3
            continue
        if rem.startswith("ch"):
            out.append("\u02a7")
            idx += 2
            continue
        if rem.startswith("sh"):
            out.append("\u0283")
            idx += 2
            continue
        if rem.startswith("th"):
            out.append("\u03b8")
            idx += 2
            continue
        if rem.startswith("ph"):
            out.append("f")
            idx += 2
            continue
        if rem.startswith("wh"):
            out.append("w")
            idx += 2
            continue
        if rem.startswith("ck"):
            out.append("k")
            idx += 2
            continue
        if rem.startswith("ng"):
            out.append("\u014b")
            idx += 2
            continue
        if rem.startswith("qu"):
            out.append("kw")
            idx += 2
            continue
        if rem.startswith(("ee", "ea")):
            out.append("i\u02d0" if british else "i")
            idx += 2
            continue
        if rem.startswith("oo"):
            out.append("u\u02d0" if british else "u")
            idx += 2
            continue
        if rem.startswith(("ou", "ow")):
            out.append("W")
            idx += 2
            continue
        if rem.startswith(("oi", "oy")):
            out.append("Y")
            idx += 2
            continue
        if rem.startswith(("ai", "ay")):
            out.append("A")
            idx += 2
            continue
        if rem.startswith(("au", "aw")):
            out.append("\u0254")
            idx += 2
            continue
        if rem.startswith("oa"):
            out.append("Q" if british else "O")
            idx += 2
            continue
        if rem.startswith("ar"):
            out.append(f"\u0251{r_tail}")
            idx += 2
            continue
        if rem.startswith(("er", "ir", "ur")):
            out.append(f"\u025c{r_tail}")
            idx += 2
            continue
        if rem.startswith("or"):
            out.append(f"\u0254{r_tail}")
            idx += 2
            continue

        ch = clean[idx]
        nxt = clean[idx + 1] if idx + 1 < length else ""

        # Collapse doubled consonants (e.g., tt -> t).
        if ch == nxt and ch not in "aeiou":
            idx += 1
            continue

        # Silent trailing 'e' on multi-letter words.
        if ch == "e" and idx == length - 1 and length > 2:
            idx += 1
            continue

        # Magic-e vowel lengthening when followed by single consonant + trailing e.
        has_magic_e = (
            idx + 2 == length - 1
            and clean[idx + 2] == "e"
            and nxt not in "aeiou"
        )

        if ch == "a":
            out.append("A" if has_magic_e else ("\u00e6" if not british else "a"))
        elif ch == "e":
            out.append("i" if has_magic_e else "\u025b")
        elif ch == "i":
            out.append("I" if has_magic_e else "\u026a")
        elif ch == "o":
            short_o = "\u0252" if british else "\u0251"
            long_o = "Q" if british else "O"
            out.append(long_o if has_magic_e else short_o)
        elif ch == "u":
            out.append("ju" if has_magic_e else "\u028c")
        elif ch == "y":
            if idx == 0:
                out.append("j")
            elif idx == length - 1:
                out.append("i")
            else:
                out.append("\u026a")
        elif ch == "c":
            out.append("s" if nxt in {"e", "i", "y"} else "k")
        elif ch == "g":
            out.append("\u02a4" if nxt in {"e", "i", "y"} else "\u0261")
        elif ch == "j":
            out.append("\u02a4")
        elif ch == "q":
            out.append("k")
        elif ch == "r":
            out.append("\u0279")
        elif ch == "x":
            out.append("ks")
        elif ch in "bdfhklmnpstvwz":
            out.append(ch)
        idx += 1

    phonemes = "".join(out)
    if phonemes and "\u02c8" not in phonemes:
        phonemes = f"\u02c8{phonemes}"
    return phonemes


def _phonemize_single_word(
    word: str,
    gold: dict[str, str],
    silver: dict[str, str],
    *,
    british: bool,
    oov_words: list[str],
) -> str:
    normalized = word.replace("\u2019", "'")

    # 1. Direct lexicon hit.
    direct = _direct_lookup(normalized, gold, silver)
    if direct is not None:
        return direct

    # 2. Hyphenated compound (split into sub-words).
    if "-" in normalized:
        parts = [part for part in normalized.split("-") if part]
        if len(parts) > 1:
            part_phonemes = [
                _phonemize_single_word(part, gold, silver, british=british, oov_words=oov_words)
                for part in parts
            ]
            return " ".join(p for p in part_phonemes if p)

    # 3. Alphanumeric compounds (e.g., 4K, 82M, 24fps).
    if any(ch.isdigit() for ch in normalized) and any(ch.isalpha() for ch in normalized):
        pieces = _ALNUM_SPLIT_RE.findall(normalized)
        if len(pieces) > 1:
            rendered_pieces: list[str] = []
            for piece in pieces:
                if piece.isdigit():
                    for num_word in _number_token_to_words(piece) or []:
                        rendered_pieces.append(
                            _phonemize_single_word(
                                num_word,
                                gold,
                                silver,
                                british=british,
                                oov_words=oov_words,
                            )
                        )
                else:
                    rendered_pieces.append(
                        _phonemize_single_word(
                            piece,
                            gold,
                            silver,
                            british=british,
                            oov_words=oov_words,
                        )
                    )
            return " ".join(p for p in rendered_pieces if p)

    # 4. CamelCase compound splitting (e.g., RigSlate -> Rig + Slate).
    camel_parts = _CAMEL_BOUNDARY_RE.split(normalized)
    if len(camel_parts) > 1:
        resolved_parts: list[str] = []
        for part in camel_parts:
            part_hit = _direct_lookup(part, gold, silver) or _lookup_morphological(
                part, gold, silver, british=british
            )
            if part_hit is not None:
                resolved_parts.append(part_hit)
            elif len(part) <= 4 and part.isupper() and part.isalpha():
                resolved_parts.append(
                    " ".join(_LETTER_PHONEMES[ch] for ch in part if ch in _LETTER_PHONEMES)
                )
            else:
                if part not in oov_words:
                    oov_words.append(part)
                resolved_parts.append(_grapheme_fallback(part, british=british))
        return " ".join(p for p in resolved_parts if p)

    # 5. Morphological suffix stripping (-ing, -ed, -es, -s, -ly, etc.).
    morph = _lookup_morphological(normalized, gold, silver, british=british)
    if morph is not None:
        return morph

    # 6. Short all-caps initialisms (GPU, CPU, HDR, SRT, VFX, etc.).
    if (
        2 <= len(normalized) <= 5
        and normalized.isupper()
        and normalized.isalpha()
        and not any(ch in _ASCII_VOWELS for ch in normalized)
    ):
        return " ".join(_LETTER_PHONEMES[ch] for ch in normalized if ch in _LETTER_PHONEMES)

    # 7. Closed English compound words (e.g. voiceover -> voice + over, keyframe -> key + frame).
    if normalized.isalpha() and len(normalized) >= 7:
        lower_word = normalized.lower()
        for split_idx in range(len(lower_word) - 3, 2, -1):
            left = lower_word[:split_idx]
            right = lower_word[split_idx:]
            left_hit = _direct_lookup(left, gold, silver)
            if left_hit is None:
                continue
            right_hit = _direct_lookup(right, gold, silver) or _lookup_morphological(
                right, gold, silver, british=british
            )
            if right_hit is not None:
                return f"{left_hit}{right_hit}"

    # 7. Clean grapheme-to-phoneme fallback for rare OOV words.
    if normalized not in oov_words:
        oov_words.append(normalized)
    return _grapheme_fallback(normalized, british=british)


def _starts_with_vowel_phoneme(phonemes: str) -> bool:
    for ch in phonemes:
        if ch in _STRESS_MARKS or ch.isspace():
            continue
        return ch in _KOKORO_VOWEL_PHONEMES
    return False


def text_to_kokoro_phonemes(text: str, *, british: bool = False) -> tuple[str, list[str]]:
    """Convert English narration text into Kokoro-82M IPA phonemes and collect any OOV words."""
    if not text or not text.strip():
        return "", []

    gold, silver = _load_lexicon_pair(british)
    raw_tokens = _TOKEN_RE.findall(text)
    if not raw_tokens:
        return "", []

    # Expand numeric tokens into speakable words while tagging word vs punctuation entries.
    # Each item is (is_word, token_text).
    expanded: list[tuple[bool, str]] = []
    for tok_idx, tok in enumerate(raw_tokens):
        if tok == "." and expanded and expanded[-1][0]:
            prev_word = expanded[-1][1].lower()
            next_is_word = tok_idx + 1 < len(raw_tokens) and raw_tokens[tok_idx + 1][0].isalpha()
            if prev_word in _TITLE_ABBREVIATIONS and next_is_word:
                continue
        if tok == "...":
            expanded.append((False, "\u2026"))
            continue
        if tok == "\u2013":
            expanded.append((False, "\u2014"))
            continue
        if len(tok) == 1 and tok in KOKORO_VOCAB and not tok.isalnum():
            expanded.append((False, tok))
            continue

        num_words = _number_token_to_words(tok)
        if num_words is not None:
            for num_word in num_words:
                expanded.append((True, num_word))
        else:
            expanded.append((True, tok))

    oov_words: list[str] = []
    # First pass: phonemize all non-"the" words so prevocalic "the" can inspect next phonemes.
    rendered: list[tuple[bool, str, str]] = []  # (is_word, original_token, phoneme_str)
    for idx, (is_word, tok) in enumerate(expanded):
        if not is_word:
            rendered.append((False, tok, tok))
            continue

        lower_tok = tok.lower()
        if lower_tok == "the":
            # Defer prevocalic resolution until next word's phonemes are computed.
            rendered.append((True, tok, ""))
            continue

        if lower_tok == "a":
            # Use natural weak article 'ɐ' when lowercase or followed by another word.
            has_next_word = any(
                nxt_is_word for nxt_is_word, _ in expanded[idx + 1 : idx + 3]
            )
            if tok == "a" or has_next_word:
                rendered.append((True, tok, "\u0250"))
                continue

        phon = _phonemize_single_word(tok, gold, silver, british=british, oov_words=oov_words)
        rendered.append((True, tok, phon))

    # Second pass: resolve prevocalic "the" before vowel-initial next words vs consonant words.
    resolved: list[tuple[bool, str]] = []
    for idx, (is_word, orig_tok, phon) in enumerate(rendered):
        if is_word and orig_tok.lower() == "the":
            next_word_phon = ""
            for look_is_word, _, look_phon in rendered[idx + 1 :]:
                if look_is_word:
                    next_word_phon = look_phon
                    break
                if look_phon not in _OPENING_PUNCT:
                    break
            is_prevocalic = _starts_with_vowel_phoneme(next_word_phon)
            the_phon = "\u00f0i\u02d0" if is_prevocalic else "\u00f0\u0259"
            resolved.append((True, the_phon))
        else:
            resolved.append((is_word, phon))

    # Assemble final phoneme string with clean spacing around punctuation.
    parts: list[str] = []
    for is_word, item in resolved:
        filtered = "".join(ch for ch in item if ch in KOKORO_VOCAB)
        if not filtered:
            continue
        if not parts:
            parts.append(filtered)
            continue
        if (not is_word and filtered in _CLOSING_NO_SPACE_BEFORE) or parts[-1] in _OPENING_PUNCT:
            parts.append(filtered)
        else:
            parts.append(" ")
            parts.append(filtered)

    phoneme_text = re.sub(r" {2,}", " ", "".join(parts)).strip()
    return phoneme_text, oov_words


def phonemes_to_token_ids(phonemes: str) -> list[int]:
    """Encode a Kokoro IPA phoneme string into token IDs (without outer BOS/EOS 0 padding)."""
    return [KOKORO_VOCAB[ch] for ch in phonemes if ch in KOKORO_VOCAB]


def load_safetensors_voice_tensor(path: Path) -> npt.NDArray[np.float32]:
    """Safely load a Kokoro voice embedding tensor from a SafeTensors file without pickle."""
    if not path.is_file():
        raise FileNotFoundError(f"Voice SafeTensors file does not exist: {path}")

    file_size = path.stat().st_size
    if file_size < 16:
        raise ModelIntegrityError(
            f"Voice SafeTensors file '{path.name}' is truncated or empty.",
            error_code="INVALID_VOICE_TENSOR",
            primary_action="Re-download Voice Pack",
        )

    with path.open("rb") as handle:
        header_len_bytes = handle.read(8)
        if len(header_len_bytes) != 8:
            raise ModelIntegrityError(
                f"Voice SafeTensors file '{path.name}' has an incomplete header prefix.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )
        (hdr_len,) = struct.unpack("<Q", header_len_bytes)
        if hdr_len == 0 or hdr_len > _SAFETENSORS_MAX_HEADER_BYTES:
            raise ModelIntegrityError(
                f"Voice SafeTensors header size ({hdr_len} bytes) exceeds safety bounds.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )
        if 8 + hdr_len > file_size:
            raise ModelIntegrityError(
                f"Voice SafeTensors header size ({hdr_len} bytes) exceeds file length.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

        header_raw = handle.read(hdr_len)
        try:
            header = json.loads(header_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelIntegrityError(
                f"Voice SafeTensors file '{path.name}' contains invalid UTF-8 JSON header.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
                diagnostic_detail=str(exc),
            ) from exc

        if not isinstance(header, dict):
            raise ModelIntegrityError(
                f"Voice SafeTensors header in '{path.name}' must be a JSON object.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

        voice_meta = header.get("voice")
        if not isinstance(voice_meta, dict):
            raise ModelIntegrityError(
                f"Voice SafeTensors file '{path.name}' is missing required 'voice' tensor key.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

        dtype = voice_meta.get("dtype")
        if dtype != "F32":
            raise ModelIntegrityError(
                f"Voice tensor in '{path.name}' must have dtype 'F32' (got {dtype!r}).",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

        raw_shape = voice_meta.get("shape")
        if not isinstance(raw_shape, list) or not all(
            isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 for dim in raw_shape
        ):
            raise ModelIntegrityError(
                f"Voice tensor in '{path.name}' has invalid shape metadata: {raw_shape!r}.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

        shape: tuple[int, ...] = tuple(raw_shape)
        valid_3d = len(shape) == 3 and shape[1] == 1 and shape[2] == 256
        valid_2d = len(shape) == 2 and shape[1] == 256
        if not (valid_3d or valid_2d):
            raise ModelIntegrityError(
                f"Voice tensor in '{path.name}' has unsupported shape {list(shape)}; "
                "expected [510, 1, 256] or [N, 256].",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

        raw_offsets = voice_meta.get("data_offsets")
        if (
            not isinstance(raw_offsets, list)
            or len(raw_offsets) != 2
            or not all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in raw_offsets
            )
        ):
            raise ModelIntegrityError(
                f"Voice tensor in '{path.name}' has invalid data_offsets metadata.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

        start_off, end_off = int(raw_offsets[0]), int(raw_offsets[1])
        expected_bytes = math.prod(shape) * 4
        if end_off <= start_off or (end_off - start_off) != expected_bytes:
            raise ModelIntegrityError(
                f"Voice tensor byte span ({end_off - start_off}) does not match "
                f"shape {list(shape)}.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

        data_base = 8 + hdr_len
        if data_base + end_off > file_size:
            raise ModelIntegrityError(
                f"Voice tensor data offsets exceed file length in '{path.name}'.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

        handle.seek(data_base + start_off)
        raw_tensor_bytes = handle.read(expected_bytes)
        if len(raw_tensor_bytes) != expected_bytes:
            raise ModelIntegrityError(
                f"Short read while loading voice tensor from '{path.name}'.",
                error_code="INVALID_VOICE_TENSOR",
                primary_action="Re-download Voice Pack",
            )

    tensor = np.frombuffer(raw_tensor_bytes, dtype="<f4").copy().reshape(shape)
    return tensor.astype(np.float32, copy=False)


def resolve_kokoro_model_path(models_dir: Path) -> Path | None:
    """Locate the installed Kokoro-82M ONNX model under models_dir/tts/."""
    candidates: tuple[Path, ...] = (
        models_dir / "tts" / "kokoro_82m_v1.onnx",
        models_dir / "tts" / "kokoro_82m_v1_q8f16.onnx",
        models_dir / "tts" / "kokoro" / "kokoro_82m_v1.onnx",
        models_dir / "tts" / "kokoro" / "kokoro_82m_v1_q8f16.onnx",
        models_dir / "tts" / "kokoro" / "model.onnx",
        models_dir / "tts" / "kokoro" / "model_q8f16.onnx",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def resolve_voice_path(models_dir: Path, voice_id: str) -> Path | None:
    """Locate the installed SafeTensors voice embedding file for a curated Kokoro voice."""
    profile = _VOICE_PROFILE_MAP.get(voice_id)
    if profile is None:
        return None
    candidates: tuple[Path, ...] = (
        models_dir / "tts" / profile.filename,
        models_dir / "tts" / "voices" / profile.filename,
        models_dir / "tts" / "kokoro" / profile.filename,
        models_dir / "tts" / "kokoro" / "voices" / profile.filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _unlink_quietly(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _write_pcm16_wav_atomic(
    samples: npt.NDArray[np.float32],
    output_wav: Path,
    *,
    sample_rate: int = KOKORO_SAMPLE_RATE,
) -> Path:
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = np.rint(clipped * 32767.0).astype("<i2")

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_wav.stem}.",
        suffix=".wav.tmp",
        dir=str(output_wav.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm16.tobytes())
        os.replace(tmp_path, output_wav)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise
    return output_wav


def _apply_edge_fade(
    samples: npt.NDArray[np.float32],
    fade_samples: int = 120,
) -> npt.NDArray[np.float32]:
    if samples.size == 0:
        return samples
    n_fade = min(fade_samples, samples.size // 4)
    if n_fade <= 1:
        return samples
    out = samples.copy()
    ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def _synthesize_mock_sentence(
    sentence: str,
    phonemes: str,
    voice: VoiceProfile,
    *,
    speed: float,
) -> npt.NDArray[np.float32]:
    """Synthesize a deterministic formant-like speech-cadence clip for Mock Studio / CPU tests."""
    words = [w for w in re.findall(r"[A-Za-z0-9']+", sentence) if w]
    if not words:
        words = ["speech"]

    # Base pitch calibrated per voice gender/accent so each voice has a distinct timbre.
    base_f0_map: dict[str, float] = {
        "af_heart": 196.0,
        "af_bella": 212.0,
        "am_adam": 106.0,
        "am_michael": 122.0,
        "bf_emma": 204.0,
        "bm_george": 112.0,
    }
    base_f0 = base_f0_map.get(voice.voice_id, 150.0)
    formant_shift = 1.12 if voice.gender == "Female" else 0.92

    chunks: list[npt.NDArray[np.float32]] = []
    word_gap_samples = max(480, round((0.055 / speed) * KOKORO_SAMPLE_RATE))
    word_gap = np.zeros(word_gap_samples, dtype=np.float32)

    for word_idx, word in enumerate(words):
        digest = hashlib.sha256(f"{voice.voice_id}:{phonemes}:{word_idx}:{word}".encode()).digest()
        syllables = max(1, min(5, round(len(word) / 3.0)))
        word_dur_sec = max(0.14, min(0.75, (0.11 + 0.042 * len(word)) / speed))
        n_samples = max(1200, round(word_dur_sec * KOKORO_SAMPLE_RATE))

        t = np.arange(n_samples, dtype=np.float64) / float(KOKORO_SAMPLE_RATE)
        progress = t / max(word_dur_sec, 1e-6)

        # Declarative pitch declination across the sentence with gentle word inflection.
        sentence_frac = word_idx / max(1, len(words) - 1) if len(words) > 1 else 0.5
        word_pitch_jitter = 0.93 + (digest[0] / 255.0) * 0.14
        f0_start = base_f0 * word_pitch_jitter * (1.06 - 0.16 * sentence_frac)
        f0_end = f0_start * (0.88 if word_idx == len(words) - 1 else 0.96)
        f0_curve = f0_start + (f0_end - f0_start) * progress + 3.5 * np.sin(2.0 * math.pi * 4.5 * t)
        phase_f0 = 2.0 * math.pi * np.cumsum(f0_curve) / float(KOKORO_SAMPLE_RATE)

        # Three formant resonances shaped smoothly per syllable.
        f1 = (420.0 + (digest[1] / 255.0) * 260.0) * formant_shift
        f2 = (1180.0 + (digest[2] / 255.0) * 720.0) * formant_shift
        f3 = (2420.0 + (digest[3] / 255.0) * 440.0) * formant_shift

        glottal = (
            0.46 * np.sin(phase_f0)
            + 0.28 * np.sin(2.0 * phase_f0 + 0.3)
            + 0.16 * np.sin(3.0 * phase_f0 + 0.7)
        )
        formants = (
            0.34 * np.sin(2.0 * math.pi * f1 * t + (digest[4] / 255.0) * 3.14)
            + 0.18 * np.sin(2.0 * math.pi * f2 * t + (digest[5] / 255.0) * 3.14)
            + 0.08 * np.sin(2.0 * math.pi * f3 * t)
        )

        # Syllable cadence envelope with dynamic crest factor matching real human speech.
        syl_mod = 0.25 + 0.75 * np.power(
            np.abs(np.sin(math.pi * float(syllables) * progress)),
            1.35,
        )
        # Emphasize a primary stressed syllable peak for -4 dB max and ~-20 dB RMS.
        stress_center = 0.28 + (digest[6] / 255.0) * 0.44
        stress_boost = 1.0 + 0.95 * np.exp(-0.5 * np.square((progress - stress_center) / 0.11))
        word_window = np.sin(math.pi * progress) ** 0.65

        raw_word = (0.58 * glottal + 0.42 * formants) * syl_mod * word_window * stress_boost
        word_f32 = _apply_edge_fade(raw_word.astype(np.float32), fade_samples=96)
        chunks.append(word_f32)
        if word_idx < len(words) - 1:
            chunks.append(word_gap)

    combined = np.concatenate(chunks)
    return _apply_edge_fade(combined, fade_samples=160)


def _calibrate_mock_loudness(samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Scale mock speech audio to broadcast narration loudness (~-20 dB mean, ~-4 dB peak)."""
    if samples.size == 0:
        return samples
    target_rms = 0.100  # -20.0 dBFS
    target_peak = 0.631  # -4.0 dBFS

    rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
    if rms <= 1e-8:
        return samples

    scaled = samples.astype(np.float64) * (target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > target_peak:
        # Soft-knee peak shaping preserves natural dynamic range while capping at -4 dB.
        knee = target_peak * 0.72
        over = np.maximum(0.0, np.abs(scaled) - knee)
        headroom = target_peak - knee
        shaped_mag = knee + headroom * np.tanh(over / max(headroom, 1e-6))
        scaled = np.where(np.abs(scaled) > knee, np.sign(scaled) * shaped_mag, scaled)
        # Re-normalize peak precisely to target_peak if slightly shy or above.
        new_peak = float(np.max(np.abs(scaled)))
        if new_peak > target_peak:
            scaled *= target_peak / new_peak
    elif peak > 0.0 and peak < target_peak * 0.65:
        # Keep peak well-defined around -4 dB if audio was very flat.
        scaled *= min(target_peak / peak, 1.35)

    return scaled.astype(np.float32)


def _chunk_phoneme_ids(
    phonemes: str,
    max_tokens: int = KOKORO_MAX_PHONEME_TOKENS,
) -> list[list[int]]:
    """Split a phoneme string into token-ID chunks each strictly <= max_tokens."""
    full_ids = phonemes_to_token_ids(phonemes)
    if not full_ids:
        return []
    if len(full_ids) <= max_tokens:
        return [full_ids]

    space_id = KOKORO_VOCAB[" "]
    chunks: list[list[int]] = []
    start = 0
    total = len(full_ids)
    while start < total:
        end = min(total, start + max_tokens)
        if end < total:
            # Prefer splitting on a word boundary space token inside the window.
            split_at = end
            for probe in range(end - 1, start + max_tokens // 2, -1):
                if full_ids[probe] == space_id:
                    split_at = probe
                    break
            chunk = full_ids[start:split_at]
            skip_space = split_at < total and full_ids[split_at] == space_id
            start = split_at + 1 if skip_space else split_at
        else:
            chunk = full_ids[start:end]
            start = end
        if chunk:
            chunks.append(chunk)
    return chunks


@lru_cache(maxsize=2)
def _load_onnx_session(model_path_str: str) -> Any:
    """Lazy-import onnxruntime and cache a CPU Execution Provider session."""
    import onnxruntime as ort  # type: ignore[import-untyped]

    return ort.InferenceSession(model_path_str, providers=["CPUExecutionProvider"])


def _run_kokoro_onnx_chunk(
    session: Any,
    token_ids: list[int],
    voice_tensor: npt.NDArray[np.float32],
    speed: float,
    ids_input_name: str,
) -> npt.NDArray[np.float32]:
    clamped_ids = token_ids[:KOKORO_MAX_PHONEME_TOKENS]
    input_ids = np.array([[0, *clamped_ids, 0]], dtype=np.int64)
    style_idx = min(max(len(clamped_ids) - 1, 0), voice_tensor.shape[0] - 1)
    style_vec = voice_tensor[style_idx].reshape(1, 256).astype(np.float32, copy=False)
    speed_arr = np.array([speed], dtype=np.float32)

    outputs = session.run(
        None,
        {
            ids_input_name: input_ids,
            "style": style_vec,
            "speed": speed_arr,
        },
    )
    if not outputs:
        raise AudioSynthesisError(
            "Kokoro-82M ONNX session returned no audio output tensor.",
            diagnostic_detail=f"token_count={len(clamped_ids)}",
        )
    waveform = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
    waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return _apply_edge_fade(waveform, fade_samples=120)


def synthesize_voiceover(
    script: str,
    *,
    voice_id: str,
    models_dir: Path,
    output_wav: Path,
    speed: float = 1.0,
    pause_sec: float = 0.28,
    mock_mode: bool = False,
) -> VoiceoverResult:
    """Synthesize a 24 kHz mono WAV narration track with exact per-sentence subtitle timestamps."""
    voice = get_voice_profile(voice_id)
    if not math.isfinite(speed) or speed <= 0.0:
        raise ValueError(f"Synthesis speed must be a positive finite float (got {speed}).")
    if not math.isfinite(pause_sec) or pause_sec < 0.0:
        raise ValueError(f"Sentence pause_sec must be non-negative and finite (got {pause_sec}).")

    effective_speed = min(2.0, max(0.5, float(speed)))
    sentences = split_narration_into_sentences(script)
    if not sentences:
        raise ValueError("Narration script must contain at least one speakable sentence.")

    pause_samples = round(pause_sec * KOKORO_SAMPLE_RATE)
    pause_silence = np.zeros(pause_samples, dtype=np.float32)

    all_oov: list[str] = []
    audio_parts: list[npt.NDArray[np.float32]] = []
    segments: list[SubtitleSegment] = []
    sample_cursor = 0

    if mock_mode:
        for idx, sentence in enumerate(sentences, start=1):
            phonemes, sent_oov = text_to_kokoro_phonemes(sentence, british=voice.british)
            for word in sent_oov:
                if word not in all_oov:
                    all_oov.append(word)

            sent_audio = _synthesize_mock_sentence(
                sentence,
                phonemes,
                voice,
                speed=effective_speed,
            )
            start_sec = round(sample_cursor / float(KOKORO_SAMPLE_RATE), 4)
            sample_cursor += int(sent_audio.size)
            end_sec = round(sample_cursor / float(KOKORO_SAMPLE_RATE), 4)
            segments.append(
                SubtitleSegment(
                    index=idx,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    text=sentence,
                )
            )
            audio_parts.append(sent_audio)
            if idx < len(sentences) and pause_samples > 0:
                audio_parts.append(pause_silence)
                sample_cursor += pause_samples

        combined = _calibrate_mock_loudness(np.concatenate(audio_parts))
        _write_pcm16_wav_atomic(combined, output_wav, sample_rate=KOKORO_SAMPLE_RATE)
        duration_sec = round(int(combined.size) / float(KOKORO_SAMPLE_RATE), 4)
        return VoiceoverResult(
            wav_path=output_wav,
            duration_sec=duration_sec,
            sample_rate=KOKORO_SAMPLE_RATE,
            segments=segments,
            voice_id=voice.voice_id,
            model_used="kokoro_82m_mock",
            oov_words=all_oov,
        )

    # Real local CPU ONNX synthesis path.
    model_path = resolve_kokoro_model_path(models_dir)
    if model_path is None:
        raise ModelMissingError(
            "Kokoro-82M ONNX voiceover model is not installed. "
            f"Download 'kokoro_82m_v1.onnx' (or 'kokoro_82m_v1_q8f16.onnx') into "
            f"'{models_dir / 'tts'}' via the RigSlate Model Manager.",
            primary_action="Download Kokoro-82M Model",
            diagnostic_detail=f"Searched under {models_dir / 'tts'}",
        )

    voice_path = resolve_voice_path(models_dir, voice.voice_id)
    if voice_path is None:
        raise ModelMissingError(
            f"Kokoro voice pack '{voice.name}' ({voice.filename}) is not installed. "
            f"Download '{voice.model_id}' into '{models_dir / 'tts'}' via the Model Manager.",
            primary_action=f"Download Voice Pack ({voice.name})",
            diagnostic_detail=f"Expected {voice.filename} under {models_dir / 'tts'}",
        )

    voice_tensor = load_safetensors_voice_tensor(voice_path)
    try:
        session = _load_onnx_session(str(model_path))
        input_names = [inp.name for inp in session.get_inputs()]
        use_tokens_key = "tokens" in input_names and "input_ids" not in input_names
        ids_input_name = "tokens" if use_tokens_key else "input_ids"
    except Exception as exc:
        raise AudioSynthesisError(
            f"Failed to initialize Kokoro-82M ONNX session from '{model_path.name}'.",
            diagnostic_detail=str(exc),
        ) from exc

    for idx, sentence in enumerate(sentences, start=1):
        phonemes, sent_oov = text_to_kokoro_phonemes(sentence, british=voice.british)
        for word in sent_oov:
            if word not in all_oov:
                all_oov.append(word)

        token_chunks = _chunk_phoneme_ids(phonemes, max_tokens=KOKORO_MAX_PHONEME_TOKENS)
        if not token_chunks:
            continue

        chunk_waveforms: list[npt.NDArray[np.float32]] = []
        try:
            for chunk_ids in token_chunks:
                chunk_waveforms.append(
                    _run_kokoro_onnx_chunk(
                        session,
                        chunk_ids,
                        voice_tensor,
                        effective_speed,
                        ids_input_name,
                    )
                )
        except AudioSynthesisError:
            raise
        except Exception as exc:
            raise AudioSynthesisError(
                f"Kokoro-82M ONNX synthesis failed on sentence {idx}.",
                diagnostic_detail=str(exc),
            ) from exc

        sent_audio = (
            chunk_waveforms[0] if len(chunk_waveforms) == 1 else np.concatenate(chunk_waveforms)
        )
        start_sec = round(sample_cursor / float(KOKORO_SAMPLE_RATE), 4)
        sample_cursor += int(sent_audio.size)
        end_sec = round(sample_cursor / float(KOKORO_SAMPLE_RATE), 4)
        segments.append(
            SubtitleSegment(
                index=len(segments) + 1,
                start_sec=start_sec,
                end_sec=end_sec,
                text=sentence,
            )
        )
        audio_parts.append(sent_audio)
        if idx < len(sentences) and pause_samples > 0:
            audio_parts.append(pause_silence)
            sample_cursor += pause_samples

    if not audio_parts:
        raise AudioSynthesisError(
            "Narration script produced no valid Kokoro phoneme tokens.",
            diagnostic_detail=f"script_len={len(script)}",
        )

    combined = np.concatenate(audio_parts).astype(np.float32, copy=False)
    peak = float(np.max(np.abs(combined))) if combined.size > 0 else 0.0
    if peak > 1e-6:
        # Peak-normalize cleanly while remaining strictly <= 0.94 to prevent inter-sample clipping.
        target_peak = 0.92
        combined = (combined * (target_peak / peak)).astype(np.float32)

    _write_pcm16_wav_atomic(combined, output_wav, sample_rate=KOKORO_SAMPLE_RATE)
    duration_sec = round(int(combined.size) / float(KOKORO_SAMPLE_RATE), 4)
    return VoiceoverResult(
        wav_path=output_wav,
        duration_sec=duration_sec,
        sample_rate=KOKORO_SAMPLE_RATE,
        segments=segments,
        voice_id=voice.voice_id,
        model_used=model_path.name,
        oov_words=all_oov,
    )


__all__ = [
    "KOKORO_MAX_PHONEME_TOKENS",
    "KOKORO_SAMPLE_RATE",
    "KOKORO_VOCAB",
    "KOKORO_VOICES",
    "VoiceProfile",
    "VoiceoverResult",
    "get_voice_profile",
    "load_safetensors_voice_tensor",
    "phonemes_to_token_ids",
    "resolve_kokoro_model_path",
    "resolve_voice_path",
    "synthesize_voiceover",
    "text_to_kokoro_phonemes",
]
