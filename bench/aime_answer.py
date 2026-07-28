from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AIMEParseResult:
    answer: str | None
    status: str
    source: str | None


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _strip_text_commands(s: str) -> str:
    prev = None
    out = s
    while prev != out:
        prev = out
        out = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", out)
        out = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\1", out)
    return out


def _last_braced_after_marker(text: str, marker: str) -> str | None:
    pos = text.rfind(marker)
    if pos < 0:
        return None
    brace = text.find("{", pos)
    if brace < 0:
        return None
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:i].strip()
    return None


def _normalize_int(candidate: str | None) -> str | None:
    if candidate is None:
        return None
    s = _strip_text_commands(candidate)
    s = s.replace("$", "").replace(",", "").replace(" ", "").strip()
    s = s.strip(".。:：;；")
    m = re.fullmatch(r"[+-]?\d{1,6}", s)
    if not m:
        return None
    value = int(s)
    if value < 0 or value > 999:
        return None
    return f"{value:03d}"


def normalize_aime_reference(answer: str | int | None) -> str:
    out = _normalize_int(str(answer) if answer is not None else None)
    if out is None:
        raise ValueError(f"invalid AIME reference answer: {answer!r}")
    return out


def extract_aime_answer(text: str) -> AIMEParseResult:
    clean = strip_think(text or "")
    for marker in (r"\boxed", "boxed"):
        boxed = _last_braced_after_marker(clean, marker)
        answer = _normalize_int(boxed)
        if answer is not None:
            return AIMEParseResult(answer, "ok", "boxed")

    final_patterns = [
        r"(?:final\s+answer|the\s+answer\s+is|answer\s+is|answer|答案是|最终答案|最终答案为)\s*[:：]?\s*([+-]?\d[\d,\s]{0,8})",
        r"(?:therefore|thus|so)\s*,?\s*(?:the\s+answer\s+is\s*)?([+-]?\d[\d,\s]{0,8})(?:\s*[.。]|$)",
    ]
    for pat in final_patterns:
        matches = re.findall(pat, clean, flags=re.I)
        for match in reversed(matches):
            answer = _normalize_int(match)
            if answer is not None:
                return AIMEParseResult(answer, "ok", "final_answer")

    tail = clean[-800:]
    ints = re.findall(r"(?<![\w.])([+-]?\d{1,3})(?![\w.])", tail)
    for match in reversed(ints):
        answer = _normalize_int(match)
        if answer is not None:
            return AIMEParseResult(answer, "ok", "tail_integer")
    return AIMEParseResult(None, "parse_failure", None)


def judge_aime(prediction: str | None, reference: str | int | None) -> bool:
    if prediction is None:
        return False
    try:
        return normalize_aime_reference(prediction) == normalize_aime_reference(reference)
    except ValueError:
        return False
