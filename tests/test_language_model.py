import unittest

import numpy as np

from korean_slop_killer.features import LM_VOCAB_SIZE, grammar_tokens, normalize_for_style
from korean_slop_killer.model import ThreeChannelSlopModel


class LanguageModelTest(unittest.TestCase):
    def test_tokenization(self):
        # 동사 어간과 조사 앞의 명사가 달라져도 같은 문법 기능을 공유한다.
        self.assertEqual(grammar_tokens("파일을 복사합니다"), grammar_tokens("문서를 저장한다"))
        self.assertNotEqual(grammar_tokens("문서에는"), grammar_tokens("문서는"))
        self.assertEqual(grammar_tokens("ABC 123"), [0, 0])
        self.assertEqual(grammar_tokens("문서"), [0, 1, 0])

    def test_learned_transitions_and_channel_isolation(self):
        items = [
            {"blog_id": str(i), "label": i % 2, "text": ("파일을 저장한다. " if i % 2 else "파일을 읽는다. ") * 4}
            for i in range(8)
        ]
        model = ThreeChannelSlopModel(use_suffix_ngrams=False).fit(items)
        lm = model.language_model
        self.assertEqual(lm.ratio.shape, (LM_VOCAB_SIZE, LM_VOCAB_SIZE))
        self.assertTrue(np.isfinite(lm.ratio).all())
        self.assertGreater(lm.adjust_style(items[1]["text"], 0), lm.adjust_style(items[0]["text"], 0))
        text = "파일을 저장한다. 원본을 남겨 두고 복사본을 편집한다."
        decorated = "⚠️ " + text
        self.assertEqual(normalize_for_style(text), normalize_for_style(decorated))
        self.assertEqual(model.score_paragraph(text)["logit_style"],
                         model.score_paragraph(decorated)["logit_style"])
        self.assertEqual(model.score_paragraph(text, w_style=0)["score"], 0.5)
        self.assertEqual(model.score_paragraph("123 ABC")["logit_style"], 0)
        model.use_language_model = False
        model.fit(items)
        self.assertIsNone(model.to_export_dict()["grammar_lm"])
