import unittest

from korean_slop_killer.revision import candidates, choose


class RevisionTests(unittest.TestCase):
    def test_choose_rescores_complete_drafts_and_requires_strict_improvement(self):
        original = "신청 방법입니다. 여기서 확인이 가능해요."
        first = "신청 방법입니다. 여기서 확인할 수 있습니다."
        second = "신청 방법은 여기서 확인할 수 있습니다."
        def scores(texts):
            self.assertEqual(texts, [original, first, second])
            return [.93, .65, .58]
        result = choose(original, [first, second, first], scores)
        self.assertTrue(result.passed)
        self.assertEqual(result.text, second)
        self.assertFalse(choose(original, [first], lambda _: [.93, .65]).passed)
        self.assertIsNone(choose(original, [first], lambda _: [.8, .81]))
        with self.assertRaises(ValueError):
            choose(original, [first], lambda _: [.93, float("nan")])

    def test_preserve_facts_and_owners(self):
        text = "이번 모델의 가격은 50만 원입니다. 새 제품은 재고가 없습니다."
        for change in ("이번 모델의 가격은 30만 원입니다.", "이번 모델의 가격은 50만 원입니다."):
            draft = change + " 새 제품은 재고가 있습니다."
            self.assertNotIn(draft, candidates(text, draft))
        self.assertNotIn(text.replace("모델의 ", ""), candidates(text, text.replace("모델의 ", "")))
        for draft in candidates(text):
            self.assertIn("50만 원", draft)
            self.assertIn("없", draft)
        self.assertEqual(candidates("코드 `신청이 가능해요.`"), [])

    def test_numbered_heading_and_adjective(self):
        for draft in candidates("설정은 간단합니다. 원본 데이터는 그대로 남습니다."):
            self.assertNotIn("간단하는데", draft)
            self.assertNotIn("간단한다", draft)
        for draft in candidates("할인 기간은 바뀔 수 있습니다. 2. 신청 안내입니다."):
            self.assertNotIn(", 2.", draft)
