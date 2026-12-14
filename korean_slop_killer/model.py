"""3-채널(Style / Punct / Emoji) 소형 AI 문체 감지기 학습 및 추론 모듈.

- 순수 numpy + scipy(L-BFGS-B)로 구현하여 의존성을 최소화하고,
  Pure JS 추론기와 100% 동일한 수학식을 사용한다.
- Punct/Emoji 채널은 bias=0으로 고정해 특수 기호/이모지가 없는 문단에서는
  가중치 슬라이더(w_punct, w_emoji)를 움직여도 점수가 왜곡되지 않게 한다.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

from korean_slop_killer.language_model import GrammarLM

from korean_slop_killer.features import (
    EMOJI_FEATURE_NAMES,
    FEATURE_SPEC,
    PUNCT_FEATURE_NAMES,
    STYLE_DENSE_NAMES,
    blog_style_logit,
    extract_emoji_features,
    extract_punct_features,
    extract_style_dense,
    extract_style_suffix_tokens,
)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _sigmoid_vec(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_weighted_logistic(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    l2: float = 1.0,
    fit_intercept: bool = True,
    prior_w: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """L2 (또는 MAP prior) 정규화 가중 로지스틱 회귀 (L-BFGS-B)."""
    n, d = X.shape
    w_prior = np.zeros(d, dtype=np.float64) if prior_w is None else np.asarray(prior_w, dtype=np.float64)
    sw = sample_weight / np.sum(sample_weight) * n

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d] if fit_intercept else 0.0
        logits = X @ w + b
        # 수치 안정적 log(1 + exp(logits)) - y * logits
        loss_vec = np.logaddexp(0.0, logits) - y * logits
        data_loss = float(np.sum(sw * loss_vec) / n)
        diff = w - w_prior
        reg_loss = 0.5 * l2 * float(np.dot(diff, diff)) / n

        probs = _sigmoid_vec(logits)
        err = (probs - y) * sw / n
        grad_w = (X.T @ err) + (l2 / n) * diff
        if fit_intercept:
            grad_b = float(np.sum(err))
            return data_loss + reg_loss, np.concatenate([grad_w, [grad_b]])
        return data_loss + reg_loss, grad_w

    init = np.zeros(d + (1 if fit_intercept else 0), dtype=np.float64)
    if prior_w is not None:
        init[:d] = w_prior
    bounds = [(-8.0, 8.0)] * len(init)
    with np.errstate(all="ignore"):
        res = minimize(
            loss_and_grad,
            init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 500},
        )
    w_opt = res.x[:d]
    b_opt = float(res.x[d]) if fit_intercept else 0.0
    return w_opt, b_opt


def compute_blog_balanced_weights(records: list[dict[str, Any]]) -> np.ndarray:
    """블로그별 문단 수 불균형을 보정해 각 블로그가 클래스 내 동일 비중을 갖게 한다."""
    by_class: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
    for r in records:
        by_class[int(r["label"])][r["blog_id"]] += 1

    weights = np.zeros(len(records), dtype=np.float64)
    for i, r in enumerate(records):
        lbl = int(r["label"])
        n_blogs = max(len(by_class[lbl]), 1)
        cnt = by_class[lbl][r["blog_id"]]
        weights[i] = 0.5 / (n_blogs * cnt)
    weights *= len(records) / np.sum(weights)
    return weights


# 구두점/이모지 채널의 도메인 사전 가중치 (MAP prior)
# 양수 = AI 신호, 음수 = 사람 신호
DEFAULT_PUNCT_PRIOR = np.array(
    [
        1.4,   # punct_emdash (—, –)
        0.9,   # punct_middot (·)
        1.5,   # punct_corner_quote (「」『』)
        0.7,   # punct_curly_quote (‘’“”)
        1.1,   # punct_bullet (• ▪ ▶)
        0.4,   # punct_colon_struct (: )
        -0.9,  # punct_ellipsis (... …)
        -0.8,  # punct_exclam (!)
        -0.7,  # punct_tilde_style (~)
    ],
    dtype=np.float64,
)

DEFAULT_EMOJI_PRIOR = np.array(
    [
        1.2,   # emoji_struct_lead (문두 구조화 이모지)
        1.0,   # emoji_struct_rate (구조화 이모지 밀도)
        -0.4,  # emoji_casual_rate (일반/감정 이모지)
        0.0,   # emoji_total_rate
    ],
    dtype=np.float64,
)


@dataclass
class ThreeChannelSlopModel:
    """문체(Style) + 구두점(Punct) + 이모지(Emoji) 3-채널 분리 모델."""

    max_suffix_vocab: int = 400
    min_df: int = 5
    # 특정 출처에서만 보이는 드문 표현의 가중치가 커지는 현상을 줄인다.
    style_l2: float = 80.0
    punct_l2: float = 40.0
    emoji_l2: float = 80.0
    use_suffix_ngrams: bool = True
    use_language_model: bool = True
    language_model: GrammarLM | None = field(default=None, init=False)

    # 학습 후 채워지는 파라미터
    dense_mean: np.ndarray = field(default_factory=lambda: np.zeros(len(STYLE_DENSE_NAMES)))
    dense_std: np.ndarray = field(default_factory=lambda: np.ones(len(STYLE_DENSE_NAMES)))
    suffix_vocab: dict[str, int] = field(default_factory=dict)
    suffix_idf: np.ndarray = field(default_factory=lambda: np.zeros(0))
    style_w: np.ndarray = field(default_factory=lambda: np.zeros(0))
    style_b: float = 0.0
    punct_w: np.ndarray = field(default_factory=lambda: DEFAULT_PUNCT_PRIOR.copy())
    emoji_w: np.ndarray = field(default_factory=lambda: DEFAULT_EMOJI_PRIOR.copy())

    def _build_suffix_vocab(self, token_lists: list[list[str]], records: list[dict[str, Any]]) -> None:
        """최소 2개 이상 블로그(가능하면)에서 등장하는 범용 한국어 어미/조사만 어휘로 채택."""
        df: Counter[str] = Counter()
        blog_df: dict[str, set[str]] = {}
        n_docs = len(token_lists)
        n_blogs = len({r["blog_id"] for r in records})

        for toks, r in zip(token_lists, records):
            uniq = set(toks)
            for t in uniq:
                df[t] += 1
                if t not in blog_df:
                    blog_df[t] = set()
                blog_df[t].add(r["blog_id"])

        min_blogs = 2 if n_blogs >= 3 else 1
        candidates = [
            (tok, cnt)
            for tok, cnt in df.items()
            if cnt >= self.min_df and len(blog_df[tok]) >= min_blogs
        ]
        # 빈도 상위 max_suffix_vocab 선택
        candidates.sort(key=lambda x: (-x[1], x[0]))
        chosen = candidates[: self.max_suffix_vocab]

        self.suffix_vocab = {tok: idx for idx, (tok, _) in enumerate(chosen)}
        self.suffix_idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0 for tok, _ in chosen],
            dtype=np.float64,
        )

    def _vectorize_suffix(self, token_lists: list[list[str]]) -> np.ndarray:
        n = len(token_lists)
        v = len(self.suffix_vocab)
        mat = np.zeros((n, v), dtype=np.float64)
        if v == 0:
            return mat
        for i, toks in enumerate(token_lists):
            counts = Counter(t for t in toks if t in self.suffix_vocab)
            if not counts:
                continue
            for tok, cnt in counts.items():
                j = self.suffix_vocab[tok]
                mat[i, j] = (1.0 + math.log(cnt)) * self.suffix_idf[j]
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0.0:
                mat[i] /= norm
        return mat

    def fit(self, records: list[dict[str, Any]]) -> "ThreeChannelSlopModel":
        texts = [r["text"] for r in records]
        y = np.array([int(r["label"]) for r in records], dtype=np.float64)
        sw = compute_blog_balanced_weights(records)

        # 1. Style dense features
        X_dense_raw = np.array([extract_style_dense(t) for t in texts], dtype=np.float64)
        self.dense_mean = np.mean(X_dense_raw, axis=0)
        self.dense_std = np.std(X_dense_raw, axis=0)
        self.dense_std = np.where(self.dense_std < 1e-6, 1.0, self.dense_std)
        X_dense = (X_dense_raw - self.dense_mean) / self.dense_std

        # 2. Style suffix n-gram features
        if self.use_suffix_ngrams:
            token_lists = [extract_style_suffix_tokens(t) for t in texts]
            self._build_suffix_vocab(token_lists, records)
            X_suf = self._vectorize_suffix(token_lists)
            X_style = np.hstack([X_dense, X_suf])
        else:
            self.suffix_vocab = {}
            self.suffix_idf = np.zeros(0, dtype=np.float64)
            X_style = X_dense

        self.style_w, self.style_b = fit_weighted_logistic(
            X_style, y, sw, l2=self.style_l2, fit_intercept=True
        )
        self.language_model = GrammarLM.fit(texts, y, sw) if self.use_language_model else None

        # 3. Punct channel (MAP around domain prior, bias=0)
        X_punct = np.array([extract_punct_features(t) for t in texts], dtype=np.float64)
        self.punct_w, _ = fit_weighted_logistic(
            X_punct,
            y,
            sw,
            l2=self.punct_l2,
            fit_intercept=False,
            prior_w=DEFAULT_PUNCT_PRIOR,
        )

        # 4. Emoji channel (MAP around domain prior, bias=0)
        X_emoji = np.array([extract_emoji_features(t) for t in texts], dtype=np.float64)
        self.emoji_w, _ = fit_weighted_logistic(
            X_emoji,
            y,
            sw,
            l2=self.emoji_l2,
            fit_intercept=False,
            prior_w=DEFAULT_EMOJI_PRIOR,
        )
        return self

    def score_paragraph(
        self,
        text: str,
        w_style: float = 1.0,
        w_punct: float = 1.0,
        w_emoji: float = 1.0,
        *,
        naver_blog: bool = False,
        blog_adapter: float = 0.0,
        exaone: float | None = None,
    ) -> dict[str, Any]:
        """단일 문단에 대해 3개 채널별 로짓과 최종 확률 점수를 반환한다."""
        dense_raw = np.array(extract_style_dense(text), dtype=np.float64)
        dense_norm = (dense_raw - self.dense_mean) / self.dense_std

        if self.use_suffix_ngrams and len(self.suffix_vocab) > 0:
            toks = extract_style_suffix_tokens(text)
            suf_vec = self._vectorize_suffix([toks])[0]
            x_style = np.concatenate([dense_norm, suf_vec])
        else:
            x_style = dense_norm

        logit_style = float(np.dot(x_style, self.style_w) + self.style_b)
        if self.language_model is not None:
            logit_style = self.language_model.adjust_style(text, logit_style)
        if naver_blog:
            logit_style = blog_style_logit(text, logit_style, blog_adapter)
        elif exaone is not None:
            logit_style = (logit_style + exaone) / 2

        x_punct = np.array(extract_punct_features(text), dtype=np.float64)
        logit_punct = float(np.dot(x_punct, self.punct_w))

        x_emoji = np.array(extract_emoji_features(text), dtype=np.float64)
        logit_emoji = float(np.dot(x_emoji, self.emoji_w))

        total_logit = (
            w_style * logit_style + w_punct * logit_punct + w_emoji * logit_emoji
        )
        return {
            "score": sigmoid(total_logit),
            "style_score": sigmoid(logit_style),
            "logit_total": total_logit,
            "logit_style": logit_style,
            "logit_punct": logit_punct,
            "logit_emoji": logit_emoji,
        }

    def top_features(self, k: int = 12) -> dict[str, list[tuple[str, float]]]:
        """학습된 핵심 AI/Human 문체 피처 상위 k개를 반환한다."""
        inv_vocab = {idx: tok for tok, idx in self.suffix_vocab.items()}
        names = list(STYLE_DENSE_NAMES) + [inv_vocab[i] for i in range(len(self.suffix_vocab))]
        pairs = list(zip(names, self.style_w.tolist()))
        ai_top = sorted(pairs, key=lambda x: -x[1])[:k]
        human_top = sorted(pairs, key=lambda x: x[1])[:k]
        return {
            "style_ai": ai_top,
            "style_human": human_top,
            "punct": list(zip(PUNCT_FEATURE_NAMES, self.punct_w.tolist())),
            "emoji": list(zip(EMOJI_FEATURE_NAMES, self.emoji_w.tolist())),
        }

    def to_export_dict(self) -> dict[str, Any]:
        """Pure JS 추론기용 경량 JSON 직렬화 딕셔너리."""
        inv_vocab = [None] * len(self.suffix_vocab)
        for tok, idx in self.suffix_vocab.items():
            inv_vocab[idx] = tok

        def _r(arr: np.ndarray, ndigits: int = 5) -> list[float]:
            return [round(float(x), ndigits) for x in arr.tolist()]

        n_dense = len(STYLE_DENSE_NAMES)
        return {
            "version": "0.2.0",
            "grammar_lm": self.language_model.export() if self.language_model else None,
            "spec": FEATURE_SPEC,
            "dense_names": STYLE_DENSE_NAMES,
            "punct_names": PUNCT_FEATURE_NAMES,
            "emoji_names": EMOJI_FEATURE_NAMES,
            "dense_mean": _r(self.dense_mean),
            "dense_std": _r(self.dense_std),
            "style_dense_w": _r(self.style_w[:n_dense]),
            "suffix_vocab": inv_vocab,
            "suffix_idf": _r(self.suffix_idf),
            "style_suffix_w": _r(self.style_w[n_dense:]),
            "style_b": round(float(self.style_b), 5),
            "punct_w": _r(self.punct_w),
            "emoji_w": _r(self.emoji_w),
            "defaults": {
                "w_style": 1.0,
                "w_punct": 1.0,
                "w_emoji": 1.0,
                "threshold_warn": 0.65,
                "threshold_block": 0.80,
            },
        }
