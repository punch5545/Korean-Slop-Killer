"""같은 출처 분할에서 문체 채널의 언어모델과 점수 보정을 함께 켜고 끈다."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from korean_slop_killer.evaluate import compute_metrics, load_all_records, load_records
from korean_slop_killer.model import ThreeChannelSlopModel


def main() -> None:
    data = ROOT / "data"
    train = load_all_records(data)
    batches = {"holdout": load_all_records(data, holdout=True)}
    for name in ("lm_test", "lm_final"):
        path = data / "processed" / f"{name}.jsonl"
        if path.exists():
            batches[name] = load_records(path)
    if not train or not batches["holdout"]:
        raise SystemExit("로컬 학습 자료와 위키독스 검증 문단이 필요합니다.")

    seen_text = {r["text"].strip() for r in train}
    seen_posts = {(r["blog_id"], r["log_no"]) for r in train}
    for name, rows in batches.items():
        posts = {(r["blog_id"], r["log_no"]) for r in rows}
        texts = {r["text"].strip() for r in rows}
        if seen_posts & posts or seen_text & texts:
            raise ValueError(f"{name}에 앞서 사용한 페이지나 문단이 있습니다.")
        seen_posts.update(posts)
        seen_text.update(texts)

    # 같은 출처를 제외한 모델 한 쌍으로 모든 표본을 비교한다.
    for r in train:
        key = "books" if r.get("platform") == "wikidocs" else "blogs"
        batches.setdefault(key, []).append(r)
    grouped = defaultdict(list)
    for name, rows in batches.items():
        for r in rows:
            grouped[r["blog_id"]].append((name, r))

    results = defaultdict(list)
    for source, test in sorted(grouped.items()):
        training = [r for r in train if r["blog_id"] != source]
        for enabled in (False, True):
            model = ThreeChannelSlopModel(use_suffix_ngrams=False, use_language_model=enabled)
            model.fit(training)
            for name, row in test:
                score = model.score_paragraph(row["text"])["score"]
                results[name, enabled].append((int(row["label"]), score))
    for (name, enabled), rows in sorted(results.items()):
        labels, scores = np.array(rows).T
        for threshold in (0.65, 0.80):
            m = compute_metrics(labels, scores, threshold)
            print(f"{name:10} LM={int(enabled)} @{threshold:.2f} "
                  f"FP={m['fp']}/{m['fp'] + m['tn']} TP={m['tp']}/{m['tp'] + m['fn']} "
                  f"AUROC={m['auroc']:.4f}")


if __name__ == "__main__":
    main()
