import re
import unicodedata
from typing import Any

ANSWER_PREFIX_RE = re.compile(
    r"(?i)^(the\s+)?(answer|prediction|predicted label|final answer|result|i choose|choice|option)\s*"
    r"(is|为|是)?\s*[:：]?\s*"
)


FINAL_MARKER_RE = re.compile(
    r"(?im)^\s*(?:the\s+)?(?:final\s+answer|final\s+prediction|answer|prediction|predicted\s+label|"
    r"最终答案|最终诊断|答案|预测结果|诊断结果|结果)\s*(?:is|为|是)?\s*[:：]\s*(.+?)\s*$"
)


def strip_answer_tags(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    match = re.search(
        r"<answer>\s*(.*?)\s*</answer>", text, flags=re.IGNORECASE | re.DOTALL
    )
    if match:
        return match.group(1).strip()
    return text.strip()


def extract_final_answer(prediction: Any) -> tuple[str, str]:
    """Return the answer-bearing span without inspecting explanatory prose.

    Formal decision accuracy must be based on the declared answer, rather than a
    label mentioned while comparing alternatives.  Old M1-style generations
    usually put the answer on their first line, while newer targets can emit an
    explicit ``<answer>`` block.
    """
    text = unicodedata.normalize("NFKC", str(prediction or ""))
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    answer_tags = list(
        re.finditer(
            r"<answer>\s*(.*?)\s*</answer>", text, flags=re.IGNORECASE | re.DOTALL
        )
    )
    if answer_tags:
        return answer_tags[-1].group(1).strip(), "answer_tag"

    marker_matches = list(FINAL_MARKER_RE.finditer(text))
    if marker_matches:
        return marker_matches[-1].group(1).strip(), "explicit_final_marker"

    for line in text.splitlines():
        line = line.strip()
        if line:
            return line, "first_nonempty_line"
    return "", "missing"


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = strip_answer_tags(text)
    text = ANSWER_PREFIX_RE.sub("", text)
    text = re.sub(
        r"^(答案|预测结果|最终答案|结果|我选择|选择|选项?)\s*(是|为)?\s*[:：]?\s*",
        "",
        text,
    )
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[\u3000\s]+", " ", text)
    text = re.sub(r"[。！？!?,，；;：:\"'`“”‘’\[\]{}()（）<>]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


_SPACE_RE = re.compile(r"\s+")


def normalize_surface(value: Any) -> str:
    """Shared, punctuation-tolerant answer normalization."""
    text = str(value or "").replace("_", " ").replace("-", " ").lower()
    text = re.sub(r"[\[\]{}()（）<>\"'“”‘’.,，。！？!?:：;；]+", " ", text)
    return _SPACE_RE.sub(" ", text).strip()
