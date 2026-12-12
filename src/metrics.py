"""Answer matching.

Match (main metric, as in the PISCO/OSCAR papers): a gold answer appears in the prediction.
Both sides are SQuAD-normalized and matched as whole words ('epinephrine' does not match 'norepinephrine').
"""
import re
import string


def norm(s: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation and articles, collapse whitespace."""
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains(text: str, answer: str) -> bool:
    """Whole-word match after normalization."""
    a = norm(answer)
    return bool(a) and f" {a} " in f" {norm(text)} "


def match(pred: str, answers: list[str]) -> bool:
    return any(contains(pred, a) for a in answers)


def exact_match(pred: str, answers: list[str]) -> bool:
    return any(norm(pred) == norm(a) for a in answers)
