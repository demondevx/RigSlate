"""SubRip (.srt) subtitle formatting, parsing, narration splitting, and PIL cinema overlays."""

from __future__ import annotations

import contextlib
import math
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from PIL import Image, ImageDraw, ImageFont

# Common abbreviations that must not trigger premature sentence splits.
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "eg",
        "ie",
        "no",
        "vol",
        "fig",
        "approx",
        "capt",
        "gen",
        "lt",
        "sgt",
        "col",
        "rev",
        "hon",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)

_SRT_TIMING_RE = re.compile(
    r"^\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})(?:\s+.*)?$"
)
_CLOSING_PUNCT_CHARS = "\"'\u201d\u2019)]}"
_DOTTED_INITIALISM_RE = re.compile(r"^(?:[A-Za-z]\.){2,}$")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[;:,])\s+")

_FONT_CANDIDATES_REGULAR: tuple[str, ...] = (
    # Windows
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "segoeui.ttf",
    "arial.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "DejaVuSans.ttf",
    "LiberationSans-Regular.ttf",
    # macOS
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "Helvetica.ttc",
)

_FONT_CANDIDATES_BOLD: tuple[str, ...] = (
    # Windows
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "segoeuib.ttf",
    "arialbd.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "DejaVuSans-Bold.ttf",
    "LiberationSans-Bold.ttf",
    # macOS
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "Helvetica.ttc",
)

_CinemaFont: TypeAlias = ImageFont.FreeTypeFont | ImageFont.ImageFont


@dataclass(frozen=True)
class SubtitleSegment:
    """Timed narration cue used for SRT export and subtitle overlay rendering."""

    index: int
    start_sec: float
    end_sec: float
    text: str


def format_srt_timestamp(seconds: float) -> str:
    """Format a non-negative timestamp in seconds as SubRip HH:MM:SS,mmm."""
    total_ms = 0 if not math.isfinite(seconds) or seconds <= 0.0 else round(seconds * 1000.0)
    total_sec, millis = divmod(total_ms, 1000)
    total_min, secs = divmod(total_sec, 60)
    hours, mins = divmod(total_min, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def _clean_cue_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in normalized.split("\n") if line.strip()]
    return "\n".join(lines)


def format_srt(segments: Sequence[SubtitleSegment]) -> str:
    """Serialize timed subtitle segments into standard SubRip (.srt) text."""
    blocks: list[str] = []
    cue_num = 1
    for seg in segments:
        cleaned = _clean_cue_text(seg.text)
        if not cleaned:
            continue
        start_sec = seg.start_sec if math.isfinite(seg.start_sec) and seg.start_sec >= 0.0 else 0.0
        end_raw = seg.end_sec if math.isfinite(seg.end_sec) and seg.end_sec >= 0.0 else start_sec
        end_sec = max(start_sec, end_raw)
        start_ts = format_srt_timestamp(start_sec)
        end_ts = format_srt_timestamp(end_sec)
        blocks.append(f"{cue_num}\n{start_ts} --> {end_ts}\n{cleaned}")
        cue_num += 1
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def _unlink_quietly(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def write_srt_file(segments: Sequence[SubtitleSegment], dest_path: Path) -> Path:
    """Atomically write UTF-8 SubRip (.srt) subtitle content to dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = format_srt(segments)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest_path.stem}.",
        suffix=".srt.tmp",
        dir=str(dest_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        os.replace(tmp_path, dest_path)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise
    return dest_path


def _parse_srt_hmsm(hours: str, mins: str, secs: str, frac: str) -> float:
    padded_ms = int(frac.ljust(3, "0")[:3])
    total_ms = (
        int(hours) * 3_600_000
        + int(mins) * 60_000
        + int(secs) * 1_000
        + padded_ms
    )
    return round(total_ms / 1000.0, 3)


def parse_srt(raw_srt: str) -> list[SubtitleSegment]:
    """Parse SubRip text (supporting ',' or '.' millis and multi-line cues) into sorted cues."""
    if not raw_srt:
        return []
    cleaned = raw_srt.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    raw_blocks = re.split(r"\n[ \t]*\n+", cleaned.strip())
    parsed_entries: list[tuple[float, float, int, str]] = []

    for order_idx, block in enumerate(raw_blocks):
        lines = [line.rstrip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue

        timing_line_idx: int | None = None
        timing_match: re.Match[str] | None = None
        for idx, line in enumerate(lines):
            candidate = _SRT_TIMING_RE.match(line)
            if candidate is not None:
                timing_line_idx = idx
                timing_match = candidate
                break

        if timing_match is None or timing_line_idx is None:
            continue

        start_sec = _parse_srt_hmsm(
            timing_match.group(1),
            timing_match.group(2),
            timing_match.group(3),
            timing_match.group(4),
        )
        end_sec = _parse_srt_hmsm(
            timing_match.group(5),
            timing_match.group(6),
            timing_match.group(7),
            timing_match.group(8),
        )
        if end_sec < start_sec:
            end_sec = start_sec

        text_lines = [line.strip() for line in lines[timing_line_idx + 1 :] if line.strip()]
        cue_text = "\n".join(text_lines)
        if not cue_text:
            continue

        parsed_entries.append((start_sec, end_sec, order_idx, cue_text))

    parsed_entries.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        SubtitleSegment(
            index=cue_idx,
            start_sec=start_sec,
            end_sec=end_sec,
            text=cue_text,
        )
        for cue_idx, (start_sec, end_sec, _, cue_text) in enumerate(parsed_entries, start=1)
    ]


def _is_sentence_boundary(paragraph: str, punct_end: int) -> bool:
    """Return True when terminal punctuation at punct_end-1 terminates a sentence."""
    punct_char = paragraph[punct_end - 1]
    if punct_char in {"!", "?"}:
        return True
    if punct_char != ".":
        return False

    # Ellipsis (...) terminates a thought when followed by whitespace.
    if punct_end >= 2 and paragraph[punct_end - 2] == ".":
        return True

    # Decimal number check: e.g., 2.39 or 3.14.
    if (
        punct_end >= 2
        and paragraph[punct_end - 2].isdigit()
        and punct_end < len(paragraph)
        and paragraph[punct_end].isdigit()
    ):
        return False

    # Find the token immediately ending at this period.
    token_start = punct_end - 1
    while token_start > 0 and not paragraph[token_start - 1].isspace():
        token_start -= 1
    token = paragraph[token_start:punct_end].lstrip("\"'(\u201c\u2018[")

    if _DOTTED_INITIALISM_RE.fullmatch(token):
        return False

    stem = token.rstrip(".").lower()
    if stem in _ABBREVIATIONS:
        return False

    # Single initial letter such as "J." before a capitalized surname.
    return not (len(stem) == 1 and stem.isalpha() and token[0].isupper())


def _split_paragraph_sentences(paragraph: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    idx = 0
    length = len(paragraph)

    while idx < length:
        ch = paragraph[idx]
        if ch in {".", "!", "?"}:
            end = idx + 1
            while end < length and paragraph[end] in {".", "!", "?"}:
                end += 1
            punct_end = end
            while end < length and paragraph[end] in _CLOSING_PUNCT_CHARS:
                end += 1

            at_end = end >= length
            followed_by_space = not at_end and paragraph[end].isspace()
            if (at_end or followed_by_space) and _is_sentence_boundary(paragraph, punct_end):
                candidate = paragraph[start:end].strip()
                if candidate:
                    sentences.append(candidate)
                while end < length and paragraph[end].isspace():
                    end += 1
                start = end
                idx = end
                continue
            idx = end
            continue
        idx += 1

    remainder = paragraph[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def _pack_words_to_limit(text: str, max_chars: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        added_len = len(word) if not current_words else len(word) + 1
        if current_words and current_len + added_len > max_chars:
            chunks.append(" ".join(current_words))
            current_words = [word]
            current_len = len(word)
        else:
            current_words.append(word)
            current_len += added_len

    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]

    clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(sentence) if part.strip()]
    if len(clauses) <= 1:
        return _pack_words_to_limit(sentence, max_chars)

    packed: list[str] = []
    buffer = ""
    for clause in clauses:
        if len(clause) > max_chars:
            if buffer:
                packed.append(buffer)
                buffer = ""
            packed.extend(_pack_words_to_limit(clause, max_chars))
            continue

        if not buffer:
            buffer = clause
        elif len(buffer) + 1 + len(clause) <= max_chars:
            buffer = f"{buffer} {clause}"
        else:
            packed.append(buffer)
            buffer = clause

    if buffer:
        packed.append(buffer)
    return packed


def split_narration_into_sentences(script: str, max_chars: int = 160) -> list[str]:
    """Split a narration script cleanly on sentence and clause boundaries without dropping words."""
    if not script or not script.strip():
        return []

    effective_max = max(20, int(max_chars))
    normalized = script.replace("\r\n", "\n").replace("\r", "\n")
    raw_paragraphs = [
        re.sub(r"[ \t]+", " ", para.replace("\n", " ")).strip()
        for para in re.split(r"\n\s*\n+", normalized)
    ]

    result: list[str] = []
    for paragraph in raw_paragraphs:
        if not paragraph:
            continue
        for sentence in _split_paragraph_sentences(paragraph):
            result.extend(_split_long_sentence(sentence, effective_max))
    return result


def _load_cinema_font(size: int, *, bold: bool = False) -> _CinemaFont:
    """Load a crisp cross-platform TrueType font with graceful Pillow fallback."""
    clamped_size = max(10, int(size))
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    fallback_candidates = _FONT_CANDIDATES_REGULAR if bold else _FONT_CANDIDATES_BOLD

    for font_path in (*candidates, *fallback_candidates):
        try:
            return ImageFont.truetype(font_path, size=clamped_size)
        except OSError:
            continue

    try:
        return ImageFont.load_default(size=clamped_size)
    except TypeError:
        return ImageFont.load_default()


def _measure_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: _CinemaFont,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return max(0, int(bbox[2] - bbox[0])), max(0, int(bbox[3] - bbox[1]))


def _wrap_text_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: _CinemaFont,
    max_width_px: int,
) -> list[str]:
    """Wrap text into pixel-bounded lines, balancing 2-line captions cleanly."""
    words = text.split()
    if not words:
        return []

    full_line = " ".join(words)
    full_w, _ = _measure_text(draw, full_line, font)
    if full_w <= max_width_px:
        return [full_line]

    # Greedy pixel-width wrap first.
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join((*current, word)) if current else word
        trial_w, _ = _measure_text(draw, trial, font)
        if current and trial_w > max_width_px:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))

    # If the caption wraps to exactly 2 lines, choose the most visually balanced split.
    if len(lines) == 2 and len(words) >= 3:
        best_pair: tuple[str, str] | None = None
        best_score = float("inf")
        for split_idx in range(1, len(words)):
            first = " ".join(words[:split_idx])
            second = " ".join(words[split_idx:])
            w1, _ = _measure_text(draw, first, font)
            w2, _ = _measure_text(draw, second, font)
            if w1 <= max_width_px and w2 <= max_width_px:
                diff = abs(w1 - w2)
                if diff < best_score:
                    best_score = float(diff)
                    best_pair = (first, second)
        if best_pair is not None:
            return [best_pair[0], best_pair[1]]

    return lines


def _truncate_line_with_ellipsis(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: _CinemaFont,
    max_width_px: int,
) -> str:
    candidate = text.strip()
    if not candidate:
        return ""
    w, _ = _measure_text(draw, candidate, font)
    if w <= max_width_px:
        return candidate

    ellipsis = "..."
    words = candidate.split()
    while len(words) > 1:
        words.pop()
        trial = f"{' '.join(words)}{ellipsis}"
        trial_w, _ = _measure_text(draw, trial, font)
        if trial_w <= max_width_px:
            return trial

    chars = candidate
    while len(chars) > 1:
        chars = chars[:-1].rstrip()
        trial = f"{chars}{ellipsis}"
        trial_w, _ = _measure_text(draw, trial, font)
        if trial_w <= max_width_px:
            return trial
    return ellipsis


def _save_png_atomic(image: Image.Image, dest_png: Path) -> Path:
    dest_png.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest_png.stem}.",
        suffix=".png.tmp",
        dir=str(dest_png.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        image.save(tmp_path, format="PNG", optimize=False)
        os.replace(tmp_path, dest_png)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise
    return dest_png


def _validate_canvas_size(width: int, height: int) -> None:
    if width < 64 or height < 64:
        raise ValueError(
            f"Overlay canvas dimensions must be at least 64x64 pixels (got {width}x{height})."
        )


def render_subtitle_overlay_png(
    text: str,
    width: int,
    height: int,
    dest_png: Path,
) -> Path:
    """Render a centered bottom-third cinema subtitle pill onto a transparent RGBA PNG."""
    _validate_canvas_size(width, height)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    cleaned_text = re.sub(r"\s+", " ", text.replace("\r\n", " ").replace("\n", " ")).strip()
    if not cleaned_text:
        return _save_png_atomic(canvas, dest_png)

    draw = ImageDraw.Draw(canvas, "RGBA")
    is_portrait = height > width
    if is_portrait:
        base_font_size = max(14, min(48, round(min(width * 0.052, height * 0.036))))
    else:
        base_font_size = max(15, min(54, round(height * 0.045)))
    min_font_size = max(12, round(base_font_size * 0.68))

    max_pill_width = max(48, round(width * 0.86))
    chosen_font = _load_cinema_font(base_font_size, bold=False)
    chosen_size = base_font_size
    lines: list[str] = []

    for candidate_size in range(base_font_size, min_font_size - 1, -2):
        font = _load_cinema_font(candidate_size, bold=False)
        pad_x_trial = max(14, round(candidate_size * 0.85))
        max_text_width = max(32, max_pill_width - 2 * pad_x_trial)
        wrapped = _wrap_text_lines(draw, cleaned_text, font, max_text_width)
        chosen_font = font
        chosen_size = candidate_size
        lines = wrapped
        if len(wrapped) <= 2:
            break

    pad_x = max(14, round(chosen_size * 0.85))
    pad_y = max(8, round(chosen_size * 0.42))
    line_gap = max(4, round(chosen_size * 0.24))
    max_text_width = max(32, max_pill_width - 2 * pad_x)

    if len(lines) > 2:
        merged_tail = " ".join(lines[1:])
        lines = [
            lines[0],
            _truncate_line_with_ellipsis(draw, merged_tail, chosen_font, max_text_width),
        ]
    elif len(lines) == 1:
        w0, _ = _measure_text(draw, lines[0], chosen_font)
        if w0 > max_text_width:
            lines = [_truncate_line_with_ellipsis(draw, lines[0], chosen_font, max_text_width)]

    # Measure line boxes accurately using a reference ascender/descender height.
    _, ref_line_h = _measure_text(draw, "Agjpqy", chosen_font)
    line_h = max(chosen_size, ref_line_h)
    line_widths = [_measure_text(draw, line, chosen_font)[0] for line in lines]
    max_line_w = min(max_text_width, max(line_widths, default=0))

    text_block_h = line_h * len(lines) + line_gap * max(0, len(lines) - 1)
    pill_w = min(max_pill_width, max_line_w + 2 * pad_x)
    pill_h = text_block_h + 2 * pad_y

    bottom_margin = (
        max(28, round(height * 0.09)) if is_portrait else max(16, round(height * 0.065))
    )
    pill_left = (width - pill_w) // 2
    pill_bottom = min(height - 8, max(pill_h + 8, height - bottom_margin))
    pill_top = pill_bottom - pill_h
    pill_right = pill_left + pill_w
    corner_radius = min(16, max(6, round(pill_h * 0.22)))

    # Dark-room backdrop pill (#0B0C10 at 78% opacity) with crisp subtle hairline border.
    draw.rounded_rectangle(
        (pill_left, pill_top, pill_right, pill_bottom),
        radius=corner_radius,
        fill=(11, 12, 16, 199),
        outline=(255, 255, 255, 42),
        width=1,
    )

    cursor_y = pill_top + pad_y
    for line, line_w in zip(lines, line_widths, strict=True):
        bbox = draw.textbbox((0, 0), line, font=chosen_font)
        text_x = pill_left + (pill_w - line_w) // 2 - int(bbox[0])
        text_y = cursor_y - int(bbox[1]) + max(0, (line_h - int(bbox[3] - bbox[1])) // 2)
        draw.text((text_x, text_y + 1), line, font=chosen_font, fill=(0, 0, 0, 185))
        draw.text((text_x, text_y), line, font=chosen_font, fill=(248, 249, 252, 255))
        cursor_y += line_h + line_gap

    return _save_png_atomic(canvas, dest_png)


def render_title_slate_png(
    title: str,
    subtitle: str | None,
    width: int,
    height: int,
    dest_png: Path,
) -> Path:
    """Render an obsidian dark-room opening title or end-credits slate PNG without libfreetype."""
    _validate_canvas_size(width, height)
    canvas = Image.new("RGB", (width, height), (11, 12, 16))
    draw = ImageDraw.Draw(canvas, "RGB")

    # Subtle theatrical dark-room frame inset.
    inset_x = max(12, round(width * 0.045))
    inset_y = max(12, round(height * 0.055))
    draw.rectangle(
        (inset_x, inset_y, width - inset_x - 1, height - inset_y - 1),
        outline=(28, 32, 42),
        width=1,
    )

    cleaned_title = re.sub(r"\s+", " ", title.replace("\r\n", " ").replace("\n", " ")).strip()
    cleaned_subtitle = (
        re.sub(r"\s+", " ", subtitle.replace("\r\n", " ").replace("\n", " ")).strip()
        if subtitle
        else ""
    )

    is_portrait = height > width
    max_text_w = max(48, round(width * 0.78))
    base_title_size = (
        max(20, min(72, round(width * 0.072)))
        if is_portrait
        else max(22, min(84, round(height * 0.082)))
    )
    min_title_size = max(16, round(base_title_size * 0.62))

    title_font = _load_cinema_font(base_title_size, bold=True)
    title_size = base_title_size
    title_lines: list[str] = []
    if cleaned_title:
        for candidate_size in range(base_title_size, min_title_size - 1, -2):
            font = _load_cinema_font(candidate_size, bold=True)
            wrapped = _wrap_text_lines(draw, cleaned_title, font, max_text_w)
            title_font = font
            title_size = candidate_size
            title_lines = wrapped
            if len(wrapped) <= 3:
                break
        if len(title_lines) > 3:
            merged_tail = " ".join(title_lines[2:])
            title_lines = [
                title_lines[0],
                title_lines[1],
                _truncate_line_with_ellipsis(draw, merged_tail, title_font, max_text_w),
            ]

    sub_size = max(13, min(40, round(title_size * 0.44)))
    sub_font = _load_cinema_font(sub_size, bold=False)
    sub_lines: list[str] = []
    if cleaned_subtitle:
        sub_lines = _wrap_text_lines(draw, cleaned_subtitle, sub_font, max_text_w)
        if len(sub_lines) > 3:
            merged_tail = " ".join(sub_lines[2:])
            sub_lines = [
                sub_lines[0],
                sub_lines[1],
                _truncate_line_with_ellipsis(draw, merged_tail, sub_font, max_text_w),
            ]

    _, ref_title_h = _measure_text(draw, "Agjpqy", title_font)
    title_line_h = max(title_size, ref_title_h)
    title_gap = max(6, round(title_size * 0.22))
    title_widths = [_measure_text(draw, line, title_font)[0] for line in title_lines]
    title_block_h = (
        title_line_h * len(title_lines) + title_gap * max(0, len(title_lines) - 1)
        if title_lines
        else 0
    )

    _, ref_sub_h = _measure_text(draw, "Agjpqy", sub_font)
    sub_line_h = max(sub_size, ref_sub_h)
    sub_gap = max(4, round(sub_size * 0.24))
    sub_widths = [_measure_text(draw, line, sub_font)[0] for line in sub_lines]
    sub_block_h = (
        sub_line_h * len(sub_lines) + sub_gap * max(0, len(sub_lines) - 1) if sub_lines else 0
    )

    rule_thickness = max(2, round(min(width, height) * 0.004))
    rule_pad_top = max(12, round(title_size * 0.42)) if title_lines else 0
    rule_pad_bottom = max(12, round(title_size * 0.42)) if sub_lines else 0
    total_h = title_block_h + rule_pad_top + rule_thickness + rule_pad_bottom + sub_block_h

    # Optical center slightly above geometric midpoint for classic cinema title balance.
    cursor_y = max(inset_y + 10, round((height - total_h) * 0.48))

    for line, line_w in zip(title_lines, title_widths, strict=True):
        bbox = draw.textbbox((0, 0), line, font=title_font)
        text_x = (width - line_w) // 2 - int(bbox[0])
        text_y = cursor_y - int(bbox[1]) + max(0, (title_line_h - int(bbox[3] - bbox[1])) // 2)
        draw.text((text_x, text_y), line, font=title_font, fill=(244, 245, 248))
        cursor_y += title_line_h + title_gap
    if title_lines:
        cursor_y -= title_gap

    cursor_y += rule_pad_top
    max_content_w = max((*title_widths, *sub_widths), default=round(width * 0.22))
    rule_target = max(round(width * 0.14), round(max_content_w * 0.55))
    rule_w = max(56, min(round(width * 0.32), rule_target))
    rule_left = (width - rule_w) // 2
    draw.rectangle(
        (rule_left, cursor_y, rule_left + rule_w, cursor_y + rule_thickness - 1),
        fill=(224, 90, 43),
    )
    cursor_y += rule_thickness + rule_pad_bottom

    for line, line_w in zip(sub_lines, sub_widths, strict=True):
        bbox = draw.textbbox((0, 0), line, font=sub_font)
        text_x = (width - line_w) // 2 - int(bbox[0])
        text_y = cursor_y - int(bbox[1]) + max(0, (sub_line_h - int(bbox[3] - bbox[1])) // 2)
        draw.text((text_x, text_y), line, font=sub_font, fill=(182, 188, 202))
        cursor_y += sub_line_h + sub_gap

    return _save_png_atomic(canvas, dest_png)


__all__ = [
    "SubtitleSegment",
    "format_srt",
    "format_srt_timestamp",
    "parse_srt",
    "render_subtitle_overlay_png",
    "render_title_slate_png",
    "split_narration_into_sentences",
    "write_srt_file",
]
