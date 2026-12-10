from __future__ import annotations

from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer


def compute_wer(references: list[str], predictions: list[str]) -> float:
    if not references:
        return 0.0
    return float(jiwer_wer(references, predictions))


def compute_cer(references: list[str], predictions: list[str]) -> float:
    if not references:
        return 0.0
    return float(jiwer_cer(references, predictions))
