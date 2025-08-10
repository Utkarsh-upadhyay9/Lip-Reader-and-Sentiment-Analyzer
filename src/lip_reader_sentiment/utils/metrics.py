"""Evaluation metrics: WER (Word Error Rate) and CER (Character Error Rate)."""
from __future__ import annotations
from typing import List, Tuple
import numpy as np


def _levenshtein(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1):
        dp[i][0] = i
    for j in range(n+1):
        dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            cost = 0 if a[i-1] == b[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j] + 1,      # deletion
                dp[i][j-1] + 1,      # insertion
                dp[i-1][j-1] + cost  # substitution
            )
    return dp[m][n]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate.
    WER = (S + D + I) / N  where N is #words in reference.
    For simplicity we compute Levenshtein distance over word tokens.
    """
    ref_words = reference.strip().split()
    hyp_words = hypothesis.strip().split()
    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0
    dist = _levenshtein(ref_words, hyp_words)
    return dist / len(ref_words)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate using Levenshtein distance over characters."""
    ref_chars = list(reference.strip())
    hyp_chars = list(hypothesis.strip())
    if len(ref_chars) == 0:
        return 0.0 if len(hyp_chars) == 0 else 1.0
    dist = _levenshtein(ref_chars, hyp_chars)
    return dist / len(ref_chars)


def batch_error_rates(references: List[str], hypotheses: List[str]) -> Tuple[float, float]:
    """Compute average WER and CER over a batch."""
    wers, cers = [], []
    for r, h in zip(references, hypotheses):
        wers.append(compute_wer(r, h))
        cers.append(compute_cer(r, h))
    return float(np.mean(wers)) if wers else 0.0, float(np.mean(cers)) if cers else 0.0
