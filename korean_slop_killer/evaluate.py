"""교차검증(포스트 분할 & Leave-One-Blog-Out) 및 오탐/미탐 분석 모듈."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from korean_slop_killer.model import ThreeChannelSlopModel
from korean_slop_killer.features import STYLE_DENSE_NAMES
from korean_slop_killer.wikidocs import normalize_capture


def load_records(path: Path, *, holdout: bool = False) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                record = normalize_capture(json.loads(line))
                if record is not None and record.get("wikidocs_holdout", False) == holdout:
                    records.append(record)
    return records


def load_all_records(data_root: Path, *, holdout: bool = False) -> list[dict[str, Any]]:
    """raw와 custom의 중복 문단을 제거하고 위키독스 검증 페이지를 학습에서 뺀다."""
    paths: list[Path] = []
    for sub in ("raw", "custom"):
        d = data_root / sub
        if d.exists():
            paths.extend(sorted(d.glob("*.jsonl")))

    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for p in paths:
        for rec in load_records(p, holdout=holdout):
            key = (str(rec.get("blog_id", "")), str(rec.get("text", "")).strip())
            if not key[1] or key in seen:
                continue
            seen.add(key)
            merged.append(rec)
    return merged


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUROC (scipy/sklearn 없이 정확 계산)."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    preds = (scores >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))

    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    fpr = fp / max(fp + tn, 1)
    auroc = compute_auroc(y_true, scores)
    return {
        "auroc": auroc,
        "acc": acc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def evaluate_post_split(
    records: list[dict[str, Any]],
    test_ratio: float = 0.25,
    use_suffix_ngrams: bool = True,
) -> dict[str, Any]:
    """각 출처에서 입력 순서대로 앞쪽 글 25%를 평가용으로 남긴다."""
    by_blog_posts: dict[str, list[str]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for r in records:
        key = (r["blog_id"], r["log_no"])
        if key not in seen:
            seen.add(key)
            by_blog_posts[r["blog_id"]].append(r["log_no"])

    test_posts: set[tuple[str, str]] = set()
    for bid, log_nos in by_blog_posts.items():
        n_test = max(1, int(round(len(log_nos) * test_ratio)))
        for ln in log_nos[:n_test]:
            test_posts.add((bid, ln))

    train_recs = [r for r in records if (r["blog_id"], r["log_no"]) not in test_posts]
    test_recs = [r for r in records if (r["blog_id"], r["log_no"]) in test_posts]

    model = ThreeChannelSlopModel(use_suffix_ngrams=use_suffix_ngrams).fit(train_recs)
    y_test = np.array([int(r["label"]) for r in test_recs])

    configs = {
        "style_only (w_p=0, w_e=0)": (1.0, 0.0, 0.0),
        "style+punct (w_p=1, w_e=0)": (1.0, 1.0, 0.0),
        "all_3ch (w_p=1, w_e=1)": (1.0, 1.0, 1.0),
    }
    results: dict[str, Any] = {"n_train": len(train_recs), "n_test": len(test_recs), "modes": {}}

    for name, (ws, wp, we) in configs.items():
        scores = np.array(
            [model.score_paragraph(r["text"], ws, wp, we)["score"] for r in test_recs]
        )
        m50 = compute_metrics(y_test, scores, threshold=0.5)
        m70 = compute_metrics(y_test, scores, threshold=0.7)

        # 게시글 단위 집계 (문단 평균)
        post_scores: dict[tuple[str, str, int], list[float]] = defaultdict(list)
        for r, sc in zip(test_recs, scores):
            post_scores[(r["blog_id"], r["log_no"], int(r["label"]))].append(float(sc))
        p_y = []
        p_s = []
        for (_, _, lbl), scs in post_scores.items():
            p_y.append(lbl)
            p_s.append(sum(scs) / len(scs))
        post_m = compute_metrics(np.array(p_y), np.array(p_s), threshold=0.5)

        results["modes"][name] = {
            "para@0.5": m50,
            "para@0.7": m70,
            "post_mean@0.5": post_m,
        }

    # 블로그별 오탐/탐지율 + 오류 샘플
    full_scores = [model.score_paragraph(r["text"], 1.0, 1.0, 1.0) for r in test_recs]
    per_blog: dict[str, dict[str, float]] = {}
    for bid in sorted(by_blog_posts.keys()):
        idxs = [i for i, r in enumerate(test_recs) if r["blog_id"] == bid]
        if not idxs:
            continue
        labels = {int(test_recs[i]["label"]) for i in idxs}
        st_sc = [full_scores[i]["style_score"] for i in idxs]
        tot_sc = [full_scores[i]["score"] for i in idxs]
        per_blog[bid] = {
            "label": labels.pop() if len(labels) == 1 else None,
            "n": len(idxs),
            "mean_style": float(np.mean(st_sc)),
            "mean_total": float(np.mean(tot_sc)),
            "rate_ge_0.5_style": float(np.mean([s >= 0.5 for s in st_sc])),
            "rate_ge_0.5_total": float(np.mean([s >= 0.5 for s in tot_sc])),
            "rate_ge_0.7_total": float(np.mean([s >= 0.7 for s in tot_sc])),
        }
    results["per_blog"] = per_blog

    # Hardest False Positives (사람인데 AI 점수 높게 나온 문단)
    fps = [
        (full_scores[i]["style_score"], full_scores[i]["score"], test_recs[i])
        for i in range(len(test_recs))
        if int(test_recs[i]["label"]) == 0
    ]
    fps.sort(key=lambda x: -x[0])
    results["top_fp_human"] = [
        {
            "blog_id": r["blog_id"],
            "style_score": round(ss, 3),
            "total_score": round(ts, 3),
            "text": r["text"][:160],
        }
        for ss, ts, r in fps[:5]
    ]

    # Hardest False Negatives (AI인데 점수 낮게 나온 문단)
    fns = [
        (full_scores[i]["style_score"], full_scores[i]["score"], test_recs[i])
        for i in range(len(test_recs))
        if int(test_recs[i]["label"]) == 1
    ]
    fns.sort(key=lambda x: x[0])
    results["top_fn_ai"] = [
        {
            "blog_id": r["blog_id"],
            "style_score": round(ss, 3),
            "total_score": round(ts, 3),
            "text": r["text"][:160],
        }
        for ss, ts, r in fns[:5]
    ]
    return results


def evaluate_leave_one_blog_out(
    records: list[dict[str, Any]], use_suffix_ngrams: bool = True,
    *, test_records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """평가할 책이나 블로그 전체를 학습에서 빼고 해당 출처의 문단을 채점한다."""
    if test_records is None:
        test_records = records
    blogs = sorted({r["blog_id"] for r in test_records})
    rows: list[dict[str, Any]] = []

    for held_out in blogs:
        train_recs = [r for r in records if r["blog_id"] != held_out]
        test_recs = [r for r in test_records if r["blog_id"] == held_out]
        labels = np.array([int(r["label"]) for r in test_recs])

        model = ThreeChannelSlopModel(use_suffix_ngrams=use_suffix_ngrams).fit(train_recs)
        res_list = [model.score_paragraph(r["text"], 1.0, 1.0, 1.0) for r in test_recs]

        st_scores = np.array([x["style_score"] for x in res_list])
        tot_scores = np.array([x["score"] for x in res_list])

        # 한 출처에 두 라벨이 있어도 문단과 글의 실제 라벨로 비교한다.
        by_post: dict[tuple[str, int], list[float]] = defaultdict(list)
        by_post_style: dict[tuple[str, int], list[float]] = defaultdict(list)
        for r, x in zip(test_recs, res_list):
            key = (r["log_no"], int(r["label"]))
            by_post[key].append(x["score"])
            by_post_style[key].append(x["style_score"])

        def post_accuracy(groups):
            return float(np.mean([(np.mean(v) >= 0.5) == label for (_, label), v in groups.items()]))

        rows.append(
            {
                "held_out_blog": held_out,
                "true_label": "MIXED" if len(set(labels)) > 1 else ("AI" if labels[0] else "HUMAN"),
                "n_paras": len(test_recs),
                "n_posts": len(by_post),
                "mean_style_score": round(float(np.mean(st_scores)), 3),
                "mean_total_score": round(float(np.mean(tot_scores)), 3),
                "para_acc_style": round(float(np.mean((st_scores >= 0.5) == labels)), 3),
                "para_acc_total": round(float(np.mean((tot_scores >= 0.5) == labels)), 3),
                "post_acc_style": round(post_accuracy(by_post_style), 3),
                "post_acc_total": round(post_accuracy(by_post), 3),
                "warn": compute_metrics(labels, tot_scores, threshold=0.65),
                "block": compute_metrics(labels, tot_scores, threshold=0.80),
            }
        )
    return rows


def print_report(data_path: Path) -> None:
    loader = load_all_records if data_path.is_dir() else load_records
    records = loader(data_path)
    holdout = loader(data_path, holdout=True)
    if {r["text"].strip() for r in records}.intersection(r["text"].strip() for r in holdout):
        raise ValueError("검증용 문단이 학습 자료에도 들어 있습니다.")
    n_blogs = len({r["blog_id"] for r in records})
    n_ai = sum(1 for r in records if int(r["label"]) == 1)
    n_hu = len(records) - n_ai
    print(f"=== Loaded {len(records)} paragraphs ({n_blogs} sources: HUMAN={n_hu}, AI={n_ai}) ===")

    for use_suf in (False, True):
        tag = "Dense + Suffix N-gram" if use_suf else f"Dense Style Only ({len(STYLE_DENSE_NAMES)} features)"
        print(f"\n================ [{tag}] ================")
        ps = evaluate_post_split(records, use_suffix_ngrams=use_suf)
        print(f"[1] Post-Split Eval (train={ps['n_train']}, test={ps['n_test']})")
        for mode, m in ps["modes"].items():
            p50 = m["para@0.5"]
            p70 = m["para@0.7"]
            pm = m["post_mean@0.5"]
            print(
                f"  - {mode:28s} | Para AUROC={p50['auroc']:.4f} F1@0.5={p50['f1']:.3f} "
                f"FPR@0.7={p70['fpr']:.3f} Rec@0.7={p70['recall']:.3f} | "
                f"Post AUROC={pm['auroc']:.4f} Acc@0.5={pm['acc']:.3f}"
            )
        print("  Per-blog test breakdown:")
        for bid, b in ps["per_blog"].items():
            lbl = {0: "HUMAN", 1: "AI   ", None: "MIXED"}[b["label"]]
            print(
                f"    {bid:10s} ({lbl}, n={b['n']:3d}): "
                f"mean_style={b['mean_style']:.3f}, mean_total={b['mean_total']:.3f}, "
                f">=0.5(style)={b['rate_ge_0.5_style']:.3f}, >=0.7(total)={b['rate_ge_0.7_total']:.3f}"
            )

        print("\n[2] Leave-One-Blog-Out (LOBO) — 미지 블로그 일반화 테스트:")
        lobo = evaluate_leave_one_blog_out(records, use_suffix_ngrams=use_suf)
        for row in lobo:
            print(
                f"  held_out={row['held_out_blog']:10s} ({row['true_label']:5s}) | "
                f"mean_style={row['mean_style_score']:.3f} mean_total={row['mean_total_score']:.3f} | "
                f"para_acc(style/tot)={row['para_acc_style']:.3f}/{row['para_acc_total']:.3f} | "
                f"post_acc(style/tot)={row['post_acc_style']:.3f}/{row['post_acc_total']:.3f} | "
                f"errors(warn/block)={row['warn']['fp'] + row['warn']['fn']}/"
                f"{row['block']['fp'] + row['block']['fn']} of {row['n_paras']}"
            )

        if holdout:
            checks = evaluate_leave_one_blog_out(records, use_suf, test_records=holdout)
            print(f"  WikiDocs holdout LOBO ({len(holdout)} paragraphs, {len(checks)} books)")
            for mode in ("warn", "block"):
                totals = {k: sum(row[mode][k] for row in checks) for k in ("fp", "tn", "tp", "fn")}
                print(f"    {mode}: FP={totals['fp']}/{totals['fp'] + totals['tn']} "
                      f"TP={totals['tp']}/{totals['tp'] + totals['fn']}")

        if use_suf:
            print("\n[3] Hardest False Positives (사람 문단 중 순수 문체 점수 최고 TOP 5):")
            for item in ps["top_fp_human"]:
                print(
                    f"  - [{item['blog_id']}] style={item['style_score']} total={item['total_score']} | {item['text']}"
                )
            print("\n[4] Hardest False Negatives (AI 문단 중 순수 문체 점수 최저 TOP 5):")
            for item in ps["top_fn_ai"]:
                print(
                    f"  - [{item['blog_id']}] style={item['style_score']} total={item['total_score']} | {item['text']}"
                )

    full_model = ThreeChannelSlopModel(use_suffix_ngrams=True).fit(records)
    top = full_model.top_features(k=12)
    print("\n[5] Full Model Top Learned Weights:")
    print("  AI Style Top 12   :", [(k, round(v, 3)) for k, v in top["style_ai"]])
    print("  Human Style Top 12:", [(k, round(v, 3)) for k, v in top["style_human"]])
    print("  Punct Weights     :", [(k, round(v, 3)) for k, v in top["punct"]])
    print("  Emoji Weights     :", [(k, round(v, 3)) for k, v in top["emoji"]])


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    print_report(root / "data")
