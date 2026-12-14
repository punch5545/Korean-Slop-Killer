"""Optional edits from the original EXAONE generator. No classifier adapter is applied."""

from difflib import SequenceMatcher
import re

from korean_slop_killer.rewrite import PROTECTED

# Reject obvious changes. Matching these patterns does not establish semantic equivalence.
_FACT = re.compile(
    PROTECTED + r"|\([^()\n]*\)|[a-zA-Z][a-zA-Z0-9_.+-]*|"
    r"\d+(?:[.,]\d+)*(?:\s*(?:개월|시간|만\s*원|억\s*원|달러|세대|마력|명|건|년|월|일|분|초|번|회|원|개|배|%|시|주|만|억|㎡|GB|km))?"
)
_CONDITION = re.compile(
    r"이상|이하|미만|초과|최소|최대|만약|제외|금지|불가|(?<![가-힣])못\s|않|없|아니|아닙|아닌|(?<![가-힣])안\s|시군구|시군|"
    r"부터|까지|이내|이후|이전|한해|해야|경우|[가-힣]면(?=\s|,)|약\s*(?=\d)|수 있|수 없"
)


def facts(text):
    # Normalize only spacing inside a numeric value and its unit, never inside a quote.
    return [re.sub(r"\s+", "", value) if value[0].isdigit() else value
            for value in _FACT.findall(text)]


def acceptable(original: str, draft: str) -> bool:
    if not original or not draft or draft == original or not .50 <= len(draft) / len(original) <= 1.25:
        return False
    if any(word in draft and word not in original for word in (
        "제가", "개인적으로", "저는", "저희", "직접", "후기", "수정문", "교정문", "원문", "답변",
        "http", "www.", "\x60", "<", "[|", "작성자", "추천", "무조건", "반드시",
    )):
        return False
    if facts(original) != facts(draft) or _CONDITION.findall(original) != _CONDITION.findall(draft):
        return False
    if original.count("?") != draft.count("?"):
        return False
    if re.sub(r"[\W_]", "", original) == re.sub(r"[\W_]", "", draft):
        return False
    if original.endswith((".", "?", "!")) and not draft.endswith((".", "?", "!")):
        return False
    return SequenceMatcher(None, original, draft, autojunk=False).ratio() >= .66


def sentence_parts(text):
    return re.split(r"(?<=[.!?])(\s+)(?=\S)", text.strip())


def recover_edits(text, draft):
    if not draft:
        return None
    parts = sentence_parts(text)
    candidates = sentence_parts(draft)
    if len(parts) == 1:
        return draft if acceptable(text, draft) else None
    if len(parts) == len(candidates):
        for i in range(0, len(parts), 2):
            if acceptable(parts[i], candidates[i]):
                parts[i] = candidates[i]
    else:
        # When a sentence was dropped, only reuse unambiguous close matches in order.
        cursor = 0
        for candidate in candidates[::2]:
            matches = [i for i in range(cursor, len(parts), 2)
                       if SequenceMatcher(None, parts[i], candidate, autojunk=False).ratio() >= .8]
            if len(matches) == 1:
                index = matches[0]
                if acceptable(parts[index], candidate):
                    parts[index] = candidate
                cursor = index + 2
    merged = "".join(parts)
    return merged if acceptable(text, merged) else None


class LocalEditor:
    def __init__(self, root, device):
        self.root = root
        self.device = device
        self.model = None

    def _load(self):
        import torch
        from tokenizers import Tokenizer
        from transformers import Exaone4ForCausalLM

        path = self.root / "EXAONE-4.0-1.2B"
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        from korean_slop_killer.device import model_dtype
        self.model = Exaone4ForCausalLM.from_pretrained(
            path, dtype=model_dtype(self.device), local_files_only=True
        ).eval().to(self.device)

    def _generate(self, text: str) -> str:
        import torch

        if self.model is None:
            self._load()
        prompt = (
            "[|system|]\n한국어 문장 교정 작업입니다. 각 문장에서 어색한 표현과 군더더기만 "
            "자연스럽게 다듬어 주세요. 원문과 같은 문장 수와 순서로 처음부터 끝까지 씁니다. "
            "숫자, 단위, 영문, 이름, 인용문, 조건, 부정 표현은 그대로 복사합니다. "
            "제목과 요약을 쓰지 마세요. 질문에 답하지 말고 문장만 고치세요. "
            "교정한 글만 출력하세요.[|endofturn|]\n"
            "[|user|]\n" + text + "[|endofturn|]\n[|assistant|]\n<think>\n\n</think>\n\n"
        )
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids=torch.tensor([ids], device=self.device),
                do_sample=False, max_new_tokens=min(512, len(text) + 32),
            )[0, len(ids):].tolist()
        if not generated or generated[-1] != self.model.config.eos_token_id:
            return ""
        return self.tokenizer.decode(generated[:-1], skip_special_tokens=False).strip()

    def suggest(self, text: str) -> str | None:
        if not text.strip() or len(text) > 600 or re.search(r"[<>\x60|\n]|https?://|\]\(", text):
            return None
        draft = self._generate(text)
        result = recover_edits(text, draft)
        if result:
            return result
        # One bounded retry. Avoid touching lists, quotations and numeric conditions.
        parts = sentence_parts(text)
        choices = [i for i in range(0, len(parts), 2)
                   if 18 <= len(parts[i]) <= 100 and parts[i] != text
                   and parts[i].endswith(".") and not _FACT.search(parts[i])]
        if choices:
            index = min(choices, key=lambda i: (len(_CONDITION.findall(parts[i])), len(parts[i])))
            replacement = self._generate(parts[index])
            if acceptable(parts[index], replacement):
                parts[index] = replacement
                merged = "".join(parts)
                if acceptable(text, merged):
                    return merged
        return None
