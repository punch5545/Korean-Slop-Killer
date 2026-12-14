"""저장소에 학습 원문이 없어도 실행할 수 있는 회귀 검사."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from korean_slop_killer.evaluate import evaluate_leave_one_blog_out, load_all_records
from korean_slop_killer.features import (
    STYLE_DENSE_NAMES,
    classify_ending,
    extract_emoji_features,
    extract_punct_features,
    extract_style_dense,
)
from korean_slop_killer.wikidocs import normalize_capture, page_index


class WikiDocsTest(unittest.TestCase):
    def test_group_by_book(self):
        first, second, other = [
            normalize_capture({"url": f"https://wikidocs.net/{page}?v=2#anchor"})
            for page in ("6", "12", "443781")
        ]
        self.assertEqual(first["blog_id"], "wikidocs.net/book/1")
        self.assertEqual(first["blog_id"], second["blog_id"])
        self.assertNotEqual(first["log_no"], second["log_no"])
        self.assertEqual((first["label"], other["label"]), (0, 1))
        self.assertNotEqual(first["blog_id"], other["blog_id"])
        self.assertEqual(normalize_capture(first), first)
        self.assertTrue({book for book, _, _ in page_index().values()} >= {
            "11567", "8056", "2788", "1", "19488", "21513", "17209", "19414", "21970",
        })

    def test_reserved_pages_stay_out_of_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "custom").mkdir()
            rows = [{"url": f"https://wikidocs.net/{p}", "text": p} for p in ("6", "13", "13")]
            (root / "custom" / "sample.jsonl").write_text(
                "\n".join(map(json.dumps, rows)), encoding="utf-8"
            )
            self.assertEqual([x["log_no"] for x in load_all_records(root)], ["6"])
            self.assertEqual([x["log_no"] for x in load_all_records(root, holdout=True)], ["13"])

    def test_pending_book_is_ignored_for_both_labels_and_splits(self):
        rows = [
            {"url": "https://wikidocs.net/214369?query=1", "label": 0},
            {"url": "https://wikidocs.net/225432", "label": 1, "wikidocs_holdout": True},
            {"url": "https://wikidocs.net/book/11567", "label": 0},
            {"blog_id": "wikidocs.net/book/11567", "label": 1},
            {"platform": "wikidocs", "book_id": "11567", "label": 0},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "custom").mkdir()
            (root / "custom" / "pending.jsonl").write_text(
                "\n".join(json.dumps(dict(r, text=str(i))) for i, r in enumerate(rows)),
                encoding="utf-8",
            )
            self.assertEqual(load_all_records(root), [])
            self.assertEqual(load_all_records(root, holdout=True), [])
        self.assertIsNotNone(normalize_capture({"url": "https://example.org/214369"}))

    def test_conflict_and_unrelated_urls(self):
        with self.assertRaises(ValueError):
            normalize_capture({"url": "https://wikidocs.net/6", "label": 1})
        for url in ("https://example.org/6", "https://wikidocs.net/book/1",
                    "https://wikidocs.net/blog/@user/6", "https://wikidocs.net/999999999"):
            rec = {"url": url, "label": 1}
            self.assertEqual(normalize_capture(rec), rec)

    def test_mixed_source(self):
        records = [
            dict(blog_id=src, log_no=str(i), label=label, text=str(label))
            for src in ("a", "b") for i, label in enumerate((0, 1))
        ]
        with patch("korean_slop_killer.evaluate.ThreeChannelSlopModel") as model:
            model.return_value.fit.return_value.score_paragraph.side_effect = (
                lambda text, *args: {"score": float(text), "style_score": float(text)}
            )
            rows = evaluate_leave_one_blog_out(records)
        for row in rows:
            self.assertEqual(row["true_label"], "MIXED")
            self.assertEqual(row["para_acc_total"], 1)
            self.assertEqual(row["post_acc_total"], 1)
            self.assertEqual(row["warn"]["fp"] + row["warn"]["fn"], 0)


class StyleTest(unittest.TestCase):
    def test_endings(self):
        for word in ("합니다.", "됩니다.", "씁니다.", "읽습니다.", "보십시오."):
            self.assertEqual(classify_ending(word), "formal")
        self.assertEqual(classify_ending("읽는다."), "plain")
        self.assertNotEqual(classify_ending("어머니가 다니다."), "formal")

    def test_instructional_prose(self):
        def features(text):
            return dict(zip(STYLE_DENSE_NAMES, extract_style_dense(text), strict=True))

        plain = features("시간 차이를 계산할 수 있습니다. 다음 값을 입력해야 합니다.")
        self.assertEqual(plain["reference_rate"], 0)
        self.assertEqual(plain["ai_elevated_rate"], 0)
        self.assertEqual(features("검증 자료와 확인 절차를 기록한다.")["evidence_rate"], 0)
        sample = features("이를 예로 들어 봅시다. 직접 확인하지 않으면 놓치기 쉽습니다.")
        for name in ("reference", "walkthrough", "negation", "evidence"):
            self.assertGreater(sample[name + "_rate"], 0)

    def test_channels(self):
        text = "앞서 입력한 값을 확인합니다."
        self.assertFalse(any(extract_punct_features(text)))
        self.assertFalse(any(extract_emoji_features(text)))
        for prefix in ("1️⃣", "⚠️", "👩‍💻"):
            self.assertEqual(extract_style_dense(prefix + text), extract_style_dense(text))
            self.assertTrue(any(extract_emoji_features(prefix + text)))


if __name__ == "__main__":
    unittest.main()
