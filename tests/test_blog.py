import json
from pathlib import Path
import subprocess
import unittest

from korean_slop_killer.editor import LocalEditor, acceptable, recover_edits
from korean_slop_killer.features import blog_text, blog_style_logit
from korean_slop_killer.rewrite import rewrite_paragraph


class BlogTest(unittest.TestCase):
    def test_mask_topic_and_punctuation(self):
        self.assertEqual(blog_text("가격을 먼저 확인합니다."), blog_text("📌 색상을 먼저 확인해요."))
        self.assertNotIn("가격", blog_text("가격을 먼저 확인합니다."))
        self.assertEqual(blog_text("ABC 123"), blog_text("XYZ 456"))

    def test_context_is_bounded_and_style_only(self):
        sentence = "처음 보는 글입니다."
        for t in (sentence, sentence * 20, sentence + " " + sentence):
            self.assertEqual(blog_style_logit(t, 1), blog_style_logit("📌 " + t, 1))
            self.assertLessEqual(abs(blog_style_logit(t, 1, 20) - blog_style_logit(t, 1)), .5)
        self.assertEqual(blog_style_logit("글" * 120, 1, 10), 1)

    def test_protected_spans(self):
        spans = ['"신청이 가능해요."', '“신청이 가능해요.”', '`신청이 가능해요.`',
                 '[신청이 가능해요.](https://example.com)', 'https://example.org/신청이가능해요']
        for span in spans:
            self.assertEqual(rewrite_paragraph(span + " 확인이 가능해요."), span + " 확인할 수 있습니다.")
        for line in ("| 신청이 가능해요. |", "원문\n신청이 가능해요.", "일반 문단입니다."):
            self.assertEqual(rewrite_paragraph(line), line)

    def test_dates_and_negation(self):
        source = ("오늘은 신청 방법을 정리해 드릴게요. 신청 기간은 6월 1일부터 6월 30일까지예요. "
                  "공식 홈페이지에서 신청이 가능해요. 여기서 꼭 알아 둘 점은 별도 수수료가 없다는 것이에요.")
        self.assertEqual(rewrite_paragraph(source),
                         "6월 1일부터 6월 30일까지 공식 홈페이지에서 별도 수수료 없이 신청할 수 있습니다.")
        self.assertEqual(rewrite_paragraph("여기서 꼭 알아 둘 점은 원본이 삭제되지 않는다는 것이에요."),
                         "원본이 삭제되지 않습니다.")

    def test_reject_generator_changes(self):
        source = "할인율은 최대 50%입니다. 3개월 동안 이용료를 받지 않습니다."
        for token, new in (("50", "20"), ("최대", "최소"), ("개월", "일"), ("받지 않습니다", "받습니다")):
            self.assertFalse(acceptable(source, source.replace(token, new)))
        self.assertFalse(acceptable(source, "제가 직접 이용했습니다. " + source))
        self.assertTrue(acceptable(source, source.replace("할인율은", "할인율이")))

    def test_selective_edits(self):
        first = "월 이용료는 최대 5,000원입니다."
        second = "원본 파일은 삭제되지 않는다는 점을 기억하십시오."
        edited = "원본 파일은 삭제되지 않습니다."
        original = first + " " + second
        for bad in ("월 이용료는 최대 6,000원입니다.", "월 이용료는 최소 5,000원입니다."):
            self.assertEqual(recover_edits(original, bad + " " + edited), first + " " + edited)
        self.assertIsNone(recover_edits(original, first + " 원본 파일은 삭제됩니다."))
        self.assertIsNone(recover_edits(original, first + " " + second.replace("파일은", "파일은,")))

    def test_unit_spacing_and_scope(self):
        self.assertTrue(acceptable("요금은 월 5만 원입니다.", "월 요금은 5만원입니다."))
        self.assertFalse(acceptable("면적은 59㎡입니다.", "면적은 59입니다."))
        self.assertFalse(acceptable("12월 9일(수) 하루 접수합니다.", "12월 9일 하루 접수합니다."))
        self.assertFalse(acceptable("사업장이 있는 시군에 제출합니다.", "사업장이 있는 시군구에 제출합니다."))
        self.assertFalse(acceptable("신청할 수 있습니까?", "신청할 수 있습니다."))

    def test_retry_is_bounded(self):
        from unittest.mock import Mock
        editor = LocalEditor(None, "cpu")
        first = "파일을 보관하려면 원본을 별도로 복사하는 방법이 있습니다."
        second = "파일은 3개월 동안 보관합니다."
        editor._generate = Mock(side_effect=["", first.replace("방법이 있습니다", "방법도 있습니다")])
        result = editor.suggest(first + " " + second)
        self.assertEqual(result, first.replace("방법이 있습니다", "방법도 있습니다") + " " + second)
        self.assertEqual(editor._generate.call_count, 2)

    def test_browser_edits_match_python(self):
        cases = [
            "📌 결론적으로, 환불이 가능해요. 별도 비용이 없어요.",
            "신청 기간은 6월 1일부터 6월 30일까지예요. 공식 홈페이지에서 신청이 가능해요.",
            "오늘은 신청 방법을 정리해 드릴게요. 신청 기간은 3월 1일부터 5월 말까지입니다.",
            "기존 회원에게는 할인이 적용되지 않는다는 것이에요. [안내](https://example.org)",
            "‘결론적으로, 그대로 두세요.’ 확인이 가능해요.", "• 하나 • 둘", "`신청이 가능해요.`",
        ]
        script = """
        const fs = require("node:fs");
        const src = fs.readFileSync("js/korean-slop-killer.user.js", "utf8");
        const start = src.indexOf("const rewriteSpec");
        const end = src.indexOf("const STORAGE_KEY", start);
        const rewrite = new Function(src.slice(start, end) + "\\nreturn rewriteParagraph;")();
        process.stdout.write(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map(rewrite)));
        """
        js = subprocess.check_output(["node", "-e", script], cwd=Path(__file__).resolve().parents[1],
                                     input=json.dumps(cases).encode())
        self.assertEqual(json.loads(js), list(map(rewrite_paragraph, cases)))


if __name__ == "__main__":
    unittest.main()
