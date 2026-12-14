"""한국어 문법 토큰의 다음 토큰을 예측하는 두 라벨 조건부 신경망."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from scipy.special import log_softmax

from korean_slop_killer.features import LM_VOCAB_SIZE, grammar_tokens, normalize_for_style


@dataclass
class GrammarLM:
    # hidden[label, previous, unit]과 공유 출력층으로 모든 전이를 한 번만 계산한다.
    hidden: np.ndarray
    output: np.ndarray
    bias: np.ndarray
    full_context: int = 24
    fragment_weight: float = 0.25
    style_scale: float = 1.1
    offset: float = 0.05

    def __post_init__(self):
        log_p = log_softmax(self.hidden @ self.output + self.bias[:, None, :], axis=-1)
        self.ratio = log_p[1] - log_p[0]

    @classmethod
    def fit(cls, texts: list[str], labels: np.ndarray, weights: np.ndarray) -> GrammarLM:
        """전이 횟수로 묶은 다음 토큰 교차 엔트로피와 L2 손실을 Adam으로 최소화한다."""
        vocab, width = LM_VOCAB_SIZE, 12
        counts = np.zeros((2, vocab, vocab))
        for text, label, weight in zip(texts, labels, weights, strict=True):
            ids = grammar_tokens(normalize_for_style(text))
            np.add.at(counts[int(label)], (ids[:-1], ids[1:]), weight)

        totals = counts.sum(axis=2, keepdims=True)
        prior = np.log(counts.sum(axis=(0, 1)) + 1)
        rng = np.random.default_rng(42)
        # 임베딩 두 벌, 출력층 한 벌, 라벨별 편향을 한 배열에 쌓아 함께 갱신한다.
        params = rng.normal(0, 0.12, size=(3 * width + 2, vocab))
        embedding = params[:2 * width].reshape(2, width, vocab).transpose(0, 2, 1)
        output = params[2 * width:-2]
        bias = params[-2:]
        first = np.zeros_like(params)
        second = np.zeros_like(params)
        for step in range(1, 51):
            hidden = np.tanh(embedding)
            logits = hidden @ output + bias[:, None, :] + prior
            probs = np.exp(log_softmax(logits, axis=-1))
            error = probs * totals - counts
            grad = 10.0 * params
            grad_hidden = (error @ output.T) * (1 - hidden ** 2)
            grad[:2 * width] += grad_hidden.transpose(0, 2, 1).reshape(-1, vocab)
            grad[2 * width:-2] += hidden.reshape(-1, width).T @ error.reshape(-1, vocab)
            grad[-2:] += error.sum(axis=1)
            first = 0.9 * first + 0.1 * grad
            second = 0.999 * second + 0.001 * grad ** 2
            params -= 0.05 * (first / (1 - 0.9 ** step)) / (np.sqrt(second / (1 - 0.999 ** step)) + 1e-8)
        return cls(np.tanh(embedding), output, bias + prior)

    def adjust_style(self, text: str, style: float) -> float:
        norm = normalize_for_style(text)
        ids = grammar_tokens(norm)
        n = len(ids) - 2
        if not n:
            return 0.0
        # 문단 길이가 길수록 누적 로그 우도비가 커지므로 전이 수의 제곱근으로 나눈다.
        evidence = self.ratio[ids[:-1], ids[1:]].sum() / math.sqrt(n + 1)
        confidence = min(1.0, n / self.full_context)
        if not re.search(r"[가-힣][.?](?: |$)", norm):
            confidence *= self.fragment_weight
        return float((style * self.style_scale + evidence + self.offset) * confidence)

    def export(self) -> dict:
        return {
            "hidden": self.hidden.round(8).tolist(),
            "output": self.output.round(8).tolist(),
            "bias": self.bias.round(8).tolist(),
            "full_context": self.full_context,
            "fragment_weight": self.fragment_weight,
            "style_scale": self.style_scale,
            "offset": self.offset,
        }
