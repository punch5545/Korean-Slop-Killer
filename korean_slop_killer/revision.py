"""Generate bounded edits, then verify each whole paragraph with the active scorer."""

from dataclasses import dataclass
import math
import re

from korean_slop_killer.editor import acceptable, facts
from korean_slop_killer.rewrite import PROTECTED, rewrite_paragraph

# Quoted spans, identifiers and digits stay intact. Never edit inside links or code.
_SKIP = re.compile(r"[<>|\x60\n]|https?://|\]\(|[\ue000\ue001]")
_QUOTE = re.compile(PROTECTED + r"|\([^()\n]*\)")
_EDITS = [
    (r"([가-힣])(?:·|ㆍ)(?=[가-힣])", r"\1, "),
    (r"꼭 짚어야 할 포인트만 정리합니다", "중요한 내용만 추려 소개합니다"),
    (r"([가-힣])는요\?", r"\1는 어떻게 됩니까?"),
    (r"가 먼저입니다", "가 우선입니다"),
    (r"실제 최적 경로", "최적 경로"),
    (r"매우 중요한 역할을 합니다", "매우 중요합니다"),
    (r"꼭 확인하세요", "꼭 확인하십시오"),
    (r"정해지니, ", "정해지므로 "),
    (r"한 번쯤 고민할 문제입니다", "한 번쯤 고민할 만합니다"),
    (r"는 편이 영리할까요", "는 게 나을까요"),
    (r"하는 편이 맞을까요", "해야 할까요"),
    (r"기다리는 편이 맞을까요", "기다려야 할까요"),
    (r"이러한 ", "이런 "),
    (r"다만 (.{1,42})는 따져 볼 맹점입니다\.", r"다만 \1는 살펴볼 필요가 있습니다."),
    (r"한층 깔끔하게 정돈했습니다", "더 깔끔하게 다듬었습니다"),
    (r"만 빠지는 게 아닙니다", "만 빠지는 것은 아닙니다"),
    (r"무엇까지 못 받나요\?", "무엇까지 받지 못합니까?"),
    (r"먼저 공급한 뒤 추첨합니다", "우선 공급한 뒤 추첨합니다"),
    (r"크게 줄인 셈입니다", "크게 줄였다고 볼 수 있습니다"),
    (r"살펴볼 필요가 있습니다", "살펴봐야 합니다"),
    (r"검증이 필요합니다", "검증할 필요가 있습니다"),
    (r"절차 자체는 간단합니다", "절차는 간단합니다"),
    (r"이용이 가능합니다", "이용할 수 있습니다"),
    (r"안내를 확인하세요", "안내를 확인하십시오"),
    (r" 내요\.(?= |$)", " 냅니다."),
    (r"적혀 있어요", "적혀 있습니다"),
    (r"([0-9%])예요(?=[.!]|$)", r"\1입니다"),
    (r"필요가 없습니다", "필요는 없습니다"),
    (r"거의 동일합니다", "거의 같습니다"),
    (r"해당 (기능|파일|문서|상품|제품|메뉴|서비스)", r"이 \1"),
    (r"어깨를 나란히 하는 수준", "비슷한 수준"),
    (r" 셈이죠\.", " 셈입니다."),
    (r"정조준합니다\.", "겨냥합니다."),
    (r"무시하기 어렵습니다\.", "무시할 수 없습니다."),
    (r"의 합작 브랜드가 내놓은", "의 합작 브랜드가 선보인"),
    (r"위치로 내려온 만큼,", "위치로 내려왔으므로"),
    (r"가장 반가운 점은", "가장 반가운 부분은"),
    (r"우려를 크게 줄인 셈입니다", "우려가 크게 줄었다고 볼 수 있습니다"),
    (r"한층 깔끔하게 정돈했죠", "더 깔끔하게 다듬었습니다"),
    (r"기준을 넘긴 ", "기준을 초과한 "),
    (r"기준을 넘기면 ", "기준을 초과하면 "),
]
# Restricted mappings, not a general Korean stemmer.
_CONNECT = [
    ("했습니다", "했고"), ("됐습니다", "됐고"), ("있습니다", "있고"),
    ("없습니다", "없고"), ("않습니다", "않고"), ("입니다", "이고"),
    ("됩니다", "되고"), ("합니다", "하고"), ("줍니다", "주고"),
    ("습니다", "고"), ("씁니다", "쓰고"), ("냅니다", "내고"), ("했다", "했고"), ("있다", "있고"), ("이다", "이고"),
    ("한다", "하고"), ("된다", "되고"), ("없다", "없고"),
]
_PLAIN = [
    ("아닙니다", "아니다"), ("입니다", "이다"),
    ("됩니다", "된다"), ("줍니다", "준다"), ("씁니다", "쓴다"),
    ("납니다", "난다"), ("둡니다", "둔다"), ("냅니다", "낸다"),
    ("다릅니다", "다르다"), ("같습니다", "같다"), ("했습니다", "했다"), ("됐습니다", "됐다"), ("있습니다", "있다"),
    ("없습니다", "없다"), ("많습니다", "많다"), ("하지 않습니다", "하지 않는다"),
]


_BACKGROUND = [
    ("했습니다", "했는데"), ("됐습니다", "됐는데"), ("있습니다", "있는데"),
    ("없습니다", "없는데"), ("됩니다", "되는데"),
    ("입니다", "인데"), ("이다", "인데"), ("했다", "했는데"), ("씁니다", "쓰는데"),
    ("한다", "하는데"), ("된다", "되는데"), ("많습니다", "많은데"),
]
_PARALLEL = [
    ("했습니다", "했으며"), ("됐습니다", "됐으며"), ("있습니다", "있으며"),
    ("없습니다", "없으며"), ("합니다", "하며"), ("됩니다", "되며"),
    ("입니다", "이며"), ("이다", "이며"), ("했다", "했으며"),
    ("한다", "하며"), ("된다", "되며"), ("냅니다", "내며"),
]


def _ending(sentence, mappings):
    if not sentence.endswith("."):
        return None
    if sentence.endswith("합니다.") and mappings in (_PLAIN, _BACKGROUND):
        if re.search(r"(간단|필요|중요|가능|동일|비슷|충분|편리|안전|다양|유리|정확)합니다\.$", sentence):
            return sentence[:-4] + ("하다" if mappings is _PLAIN else "한데")
        if re.search(r"(확인|신청|접수|겨냥|저장|작성|선택|시작|이용|제출|사용|추첨|공개|진행|계산|설명|정리|검사)합니다\.$", sentence):
            return sentence[:-4] + ("한다" if mappings is _PLAIN else "하는데")
        return None
    for end, stem in mappings:
        if sentence.endswith(end + "."):
            return sentence[:-len(end)-1] + stem
    return None


def _forms(text):
    saved = []
    def stash(match):
        saved.append(match.group())
        return f"\ue000{len(saved)-1}\ue001"
    masked = _QUOTE.sub(stash, text)
    def restore(s):
        return re.sub(r"\ue000(\d+)\ue001", lambda m: saved[int(m[1])], s)
    for pattern, replacement in _EDITS:
        masked = re.sub(pattern, replacement, masked)
    yield restore(masked)
    # Break long compound sentences at a completed past action.
    for match in re.finditer(r"(했|됐|었|았)고, (?=[가-힣A-Za-z])", masked):
        if len(masked) >= 70:
            yield restore(masked[:match.start()] + match[1] + "습니다. " + masked[match.end():])

    if "\n" in masked:
        return
    lines = re.split(r"(?<=[.!?]) +", masked)
    for pos in range(len(lines)-1):
        a, b = lines[pos:pos+2]
        if (min(len(a), len(b)) < 8 or len(a)+len(b) > 145 or not b.endswith(".") or
                re.match(r"(?:하지만|그러나|다만|반면|그래서|따라서|그런데|\d+\. )", b)):
            continue
        for endings in (_CONNECT, _BACKGROUND, _PARALLEL):
            first = _ending(a, endings)
            if not first or (endings is _CONNECT and "고, " in a) or (endings is _BACKGROUND and "는데," in a):
                continue
            joined = first + ", " + b
            yield restore(" ".join(lines[:pos] + [joined] + lines[pos+2:]))
            if len(lines) == 2 and (last := _ending(b, _PLAIN)):
                yield restore(first + ", " + last + ".")
    plain = [_ending(s, _PLAIN) for s in lines]
    if all(plain):
        yield restore(" ".join(s+"." for s in plain))


def candidates(text, generated=None):
    if not text.strip() or len(text) > 600 or _SKIP.search(text):
        return []
    # A genitive often identifies the owner, product or source of a claim.
    owners = re.findall(r"(?<![가-힣])([가-힣]{2,})의(?=\s)", text)
    seen = {text}
    result = []
    for source in (text, generated):
        if not source or (source != text and not acceptable(text, source)):
            continue
        if any(word in source and word not in text for word in ("매우", "극대화", "현저히", "항상", "절대")):
            continue
        base = rewrite_paragraph(source)
        for draft in (source, base, *_forms(base)):
            if (draft in seen or not draft.strip() or facts(text) != facts(draft)
                    or draft.count("?") != text.count("?")):
                continue
            if any(word not in draft for word in owners):
                continue
            seen.add(draft)
            result.append(draft)
            if len(result) == 10 and source == text:
                break
            if len(result) == 20:
                return result
    return result


@dataclass(frozen=True)
class Revision:
    text: str
    score: float
    passed: bool


def choose(text, drafts, score_many, threshold=.65):
    unique = list(dict.fromkeys([text, *drafts]))
    scores = list(score_many(unique))
    if len(scores) != len(unique) or not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
        raise ValueError("Invalid paragraph scores")
    below = [(t, s) for t, s in zip(unique[1:], scores[1:]) if s < scores[0]]
    if not below:
        return None
    best, value = min(below, key=lambda pair: pair[1])
    return Revision(best, value, value < threshold)
