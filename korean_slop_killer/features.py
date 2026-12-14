"""3-채널(문체 / 구두점 / 이모지) 분리 피처 추출기.

Python 학습/평가와 Pure JS 유저스크립트 추론이 100% 동일한 숫자를 내도록
정규표현식과 패턴 리스트를 단일 명세(FEATURE_SPEC)로 관리한다.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

# Pure JS로 그대로 직렬화되는 패턴 명세 (Python re / JS RegExp 양쪽 호환 문법만 사용)
FEATURE_SPEC: dict[str, Any] = {
    "ai_contrast_patterns": [
        "와 달리",
        "과 달리",
        "반면",
        "뿐만 아니라",
        "가 아니라",
        "이 아니라",
        "보다는",
        "에 가까워",
        "에 가깝",
        "에 비해",
        "오히려",
        "이와 반대로",
        "한편으로는",
    ],
    "ai_elevated_patterns": [
        "차이를 보",
        "큰 무기",
        "승부수",
        "승부처",
        "이질감",
        "핵심은",
        "결론적으로",
        "종합하면",
        "요약하면",
        "주목할",
        "다음과 같",
        "에 있습니다",
        "할 수 있습니다",
        "해야 합니다",
        "피하려면",
        "경로를 밟",
        "확보할",
        "부각",
        "지연 시간",
        "끊김 없이",
        "실전 배치",
        "대표적인",
        "필수적",
        "효율적",
        "체계적",
        "실질적",
        "본격적",
        "전반적",
        "구체적",
        "유의해야",
        "고려해야",
        "역할을 합",
        "영향을 미",
        "것으로 분석",
        "것으로 보입",
        "것으로 예상",
        "할 전망",
        "최적화",
        "극대화",
        "가시화",
        "차별화",
    ],
    "ai_meta_patterns": [
        "정리해요",
        "정리했어요",
        "정리해 드",
        "정리하면",
        "이유가 있어요",
        "감을 잡아",
        "헷갈리기 쉬운",
        "알아 둘 점",
        "알아두면",
        "확인해 주세요",
        "참고하세요",
        "기준이에요",
        "부분이에요",
        "제도예요",
        "구조라서",
        "방식이 아니",
        "한 줄로",
        "공식 원문",
        "보도자료",
        "기준으로",
        "살펴보겠",
        "알아보겠",
        "핵심 포인트",
        "짚어보",
        "묶었어요",
        "가릅니다",
        "갈립니다",
        "축으로 나뉩니다",
        "축으로 나뉜다",
    ],
    "ai_geosieyo_patterns": [
        "것이에요",
        "것입니다",
        "는 것이",
        "라는 것이",
        "다는 것이",
    ],
    "connective_patterns": [
        "으며",
        "하며",
        "지만",
        "다면",
        "라면",
        "면서",
        "므로",
        "도록",
        "만큼",
        "더라도",
        "는데도",
        "있으며",
        "없으며",
    ],
    "hanja_suffix_patterns": [
        "적인",
        "적으로",
        "적 ",
        "성 ",
        "화 ",
        "형 ",
        "용 ",
        "별 ",
    ],
    "human_exp_patterns": [
        "갔어요",
        "갔습니다",
        "다녀왔",
        "먹었",
        "봤어요",
        "봤습니다",
        "느꼈",
        "느껴지",
        "샀어요",
        "샀습니다",
        "선택했",
        "구경",
        "방문했",
        "이용했",
        "예약했",
        "찍었",
        "걸었",
        "탔어요",
        "탔습니다",
        "들려주",
        "기억이",
        "후기",
        "꿀팁",
    ],
    "human_first_person_patterns": [
        "제가 ",
        "저도 ",
        "저는 ",
        "저희",
        "우리 ",
        "저라면",
        "개인적으로",
        "솔직히",
        "남편",
        "아들",
        "가족",
        "친구",
        "내가 ",
        "나는 ",
        "나도 ",
    ],
    "human_colloquial_patterns": [
        "딱 ",
        "진짜",
        "완전",
        "아무튼",
        "뭔가",
        "막 ",
        "좀 ",
        "쫌",
        "확 ",
        "엄청",
        "되게",
        "그냥",
        "일단",
        "근데",
        "어쨌든",
        "훨씬",
        "너낌",
        "폭풍",
        "이뻐",
        "예뻐",
        "강추",
        "대박",
        "가성비",
        "솔직",
    ],
    "human_informal_patterns": [
        "거 같",
        "것 같",
        "할거",
        "될거",
        "인데요",
        "거든요",
        "잖아요",
        "더라구요",
        "더라고요",
        "랍니다",
        "이랍니다",
        "던데요",
    ],
    "ai_structured_emojis": [
        "📌", "✅", "✔", "☑", "💡", "🔥", "👉", "✨", "🎯", "🔍",
        "📊", "📈", "📉", "⚡", "📝", "📋", "🗓", "⏰", "💰", "💳",
        "🎁", "📢", "🚨", "⚠", "▶", "▷", "🔹", "🔸", "⭐", "🌟",
        "1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "①", "②", "③", "④", "⑤",
    ],
}

STYLE_DENSE_NAMES: list[str] = [
    "end_dominant_ratio",
    "end_yeyo_ratio",
    "end_geosieyo_rate",
    "end_colloquial_ratio",
    "end_entropy",
    "end_max_run_ratio",
    "ai_contrast_rate",
    "ai_elevated_rate",
    "ai_meta_rate",
    "en_paren_rate",
    "avg_sent_len",
    "sent_len_std",
    "long_sent_ratio",
    "short_staccato_ratio",
    "comma_per_100",
    "connective_rate",
    "hanja_suffix_rate",
    "avg_eojeol_len",
    "question_ratio",
    "human_exp_rate",
    "human_first_person_rate",
    "human_colloquial_rate",
    "human_jamo_rate",
    "human_informal_rate",
    "digit_ratio",
    "ttr_eojeol",
]

PUNCT_FEATURE_NAMES: list[str] = [
    "punct_emdash",
    "punct_middot",
    "punct_corner_quote",
    "punct_curly_quote",
    "punct_bullet",
    "punct_colon_struct",
    "punct_ellipsis",
    "punct_exclam",
    "punct_tilde_style",
]

EMOJI_FEATURE_NAMES: list[str] = [
    "emoji_struct_lead",
    "emoji_struct_rate",
    "emoji_casual_rate",
    "emoji_total_rate",
]

# Precompiled regexes (JS-compatible character ranges)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2460-\u2473]")
AI_SPECIAL_PUNCT_RE = re.compile(r"[「」『』‘’“”—–•▪▸▶■◆◇·ㆍ]")
HUMAN_EXPRESSIVE_PUNCT_RE = re.compile(r"(\.{2,}|…+|!+|~+)")
EN_PAREN_RE = re.compile(r"\([A-Za-z][A-Za-z0-9\s\-&/]{2,}\)")
LONG_PAREN_RE = re.compile(r"\([^)]{12,}\)")
HANGUL_WORD_RE = re.compile(r"[가-힣]{2,}")
JAMO_RE = re.compile(r"[ㅋㅎㅠㅜㄷㅇ]{2,}")
TIME_OR_URL_COLON_RE = re.compile(r"(?:https?:|\d{1,2}:\d{2})")
NUM_TILDE_RE = re.compile(r"[\d월일시분원%]\s*~\s*[\d월일시분원%]")

ENDING_REGEXES: dict[str, re.Pattern[str]] = {
    "formal": re.compile(r"[가-힣]+(?:습니다|ㅂ니다|입니다)[.!?]?$"),
    "yeyo": re.compile(r"[가-힣]+(?:예요|이에요|거예요)[.!?]?$"),
    "colloquial": re.compile(
        r"[가-힣]+(?:거든요|잖아요|죠|네요|더라고요|더라구요|던데요|는데요|랍니다|나요|까요)[.!?]?$"
    ),
    "haeyo": re.compile(r"[가-힣]+(?:해요|어요|아요|워요|여요|돼요|려요|세요|져요|쳐요|봐요|줘요)[.!?]?$"),
    "plain": re.compile(r"[가-힣]+(?:한다|이다|된다|있다|없다|했다|됐다|왔다|갔다|본다)[.!?]?$"),
}


def count_patterns(text: str, patterns: list[str]) -> int:
    total = 0
    for p in patterns:
        total += text.count(p)
    return total


def normalize_for_style(text: str) -> str:
    """StyleModel이 이모지·특수구두점에 기대지 못하도록 제거/정규화한다."""
    s = EMOJI_RE.sub(" ", text)
    s = AI_SPECIAL_PUNCT_RE.sub(" ", s)
    # 말줄임표/느낌표/물결표는 일반 문장 종결/공백으로 중립화
    s = re.sub(r"\.{2,}|…+", ".", s)
    s = re.sub(r"!+", ".", s)
    s = re.sub(r"~+", " ", s)
    s = s.replace(":", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_sentences(norm_text: str) -> list[str]:
    parts = re.split(r"(?<=[.?])\s+", norm_text)
    return [p.strip() for p in parts if len(p.strip()) >= 6]


def classify_ending(sent: str) -> str:
    s = sent.strip()
    for name in ("formal", "yeyo", "colloquial", "haeyo", "plain"):
        if ENDING_REGEXES[name].search(s):
            return name
    return "other"


def extract_style_dense(raw_text: str) -> list[float]:
    """28차원 순수 문체 피처 벡터를 반환한다."""
    norm = normalize_for_style(raw_text)
    n_chars = max(len(norm), 1)
    per_100 = 100.0 / n_chars

    sents = split_sentences(norm)
    n_sents = max(len(sents), 1)

    end_labels = [classify_ending(s) for s in sents]
    end_counts = Counter(end_labels)

    formal_ratio = end_counts["formal"] / n_sents
    haeyo_ratio = end_counts["haeyo"] / n_sents
    yeyo_ratio = end_counts["yeyo"] / n_sents
    colloq_ratio = end_counts["colloquial"] / n_sents
    plain_ratio = end_counts["plain"] / n_sents
    # 특정 격식(합쇼체/해요체/평서체) 중 하나로 극단적으로 쏠리는 정도 (레지스터 중립!)
    dominant_ratio = max(formal_ratio, haeyo_ratio + yeyo_ratio, plain_ratio)

    # 어미 엔트로피 (2문장 이상에서만 의미 있음)
    if len(sents) >= 2:
        entropy = 0.0
        for cnt in end_counts.values():
            p = cnt / n_sents
            if p > 0:
                entropy -= p * math.log2(p)
        entropy /= math.log2(6.0)  # 0~1 정규화

        # 연속 동일 어미 최대 비율
        max_run = 1
        cur_run = 1
        for i in range(1, len(end_labels)):
            if end_labels[i] == end_labels[i - 1] and end_labels[i] != "other":
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 1
        max_run_ratio = max_run / n_sents
    else:
        entropy = 0.5
        max_run_ratio = 0.0

    sent_lens = [len(s) for s in sents]
    avg_sl = sum(sent_lens) / n_sents
    if len(sent_lens) >= 2:
        var = sum((x - avg_sl) ** 2 for x in sent_lens) / len(sent_lens)
        std_sl = math.sqrt(var)
    else:
        std_sl = 0.0

    long_ratio = sum(1 for x in sent_lens if x >= 65) / n_sents
    short_staccato = (
        sum(1 for x in sent_lens if 10 <= x <= 35) / n_sents if len(sents) >= 3 else 0.0
    )
    q_ratio = sum(1 for s in sents if s.endswith("?")) / n_sents

    words = HANGUL_WORD_RE.findall(norm)
    n_words = max(len(words), 1)
    avg_eojeol = sum(len(w) for w in words) / n_words
    ttr = len(set(words)) / n_words

    digits = sum(1 for ch in norm if "0" <= ch <= "9")
    digit_ratio = digits / n_chars

    en_paren_cnt = len(EN_PAREN_RE.findall(norm)) + 0.5 * len(LONG_PAREN_RE.findall(norm))
    jamo_cnt = len(JAMO_RE.findall(norm))

    return [
        dominant_ratio,
        yeyo_ratio,
        math.log1p(count_patterns(norm, FEATURE_SPEC["ai_geosieyo_patterns"]) * per_100),
        colloq_ratio,
        entropy,
        max_run_ratio,
        math.log1p(count_patterns(norm, FEATURE_SPEC["ai_contrast_patterns"]) * per_100),
        math.log1p(count_patterns(norm, FEATURE_SPEC["ai_elevated_patterns"]) * per_100),
        math.log1p(count_patterns(norm, FEATURE_SPEC["ai_meta_patterns"]) * per_100),
        math.log1p(en_paren_cnt * per_100),
        min(avg_sl / 100.0, 1.5),
        min(std_sl / 50.0, 1.5),
        long_ratio,
        short_staccato,
        math.log1p(norm.count(",") * per_100),
        math.log1p(count_patterns(norm, FEATURE_SPEC["connective_patterns"]) * per_100),
        math.log1p(count_patterns(norm, FEATURE_SPEC["hanja_suffix_patterns"]) * per_100),
        min(avg_eojeol / 6.0, 1.5),
        q_ratio,
        math.log1p(count_patterns(norm, FEATURE_SPEC["human_exp_patterns"]) * per_100),
        math.log1p(count_patterns(norm, FEATURE_SPEC["human_first_person_patterns"]) * per_100),
        math.log1p(count_patterns(norm, FEATURE_SPEC["human_colloquial_patterns"]) * per_100),
        math.log1p(jamo_cnt * per_100),
        math.log1p(count_patterns(norm, FEATURE_SPEC["human_informal_patterns"]) * per_100),
        digit_ratio,
        ttr,
    ]


# 문법적 어미·조사·연결어미 말미 화이트리스트(마지막 글자 기준)로 주제 명사 혼입을 원천 차단
GRAMMAR_TAIL_CHARS = set("다요죠까네며면고서나니지은는을를에의로와과도만께쯤든듯")


def extract_style_suffix_tokens(raw_text: str) -> list[str]:
    """주제 명사(미국/여행/공식 등)를 배제하고 4글자 이상 어절의 문법 말미와 문장 종결부만 추출한다."""
    norm = normalize_for_style(raw_text)
    tokens: list[str] = []

    words = HANGUL_WORD_RE.findall(norm)
    for w in words:
        # 2~3글자 단독 명사(미국, 여행, 공식, 주택 등)는 건너뛰고 4글자 이상 활용/조사 결합 어절만 사용
        if len(w) >= 4 and w[-1] in GRAMMAR_TAIL_CHARS:
            tokens.append("s2:" + w[-2:])
            tokens.append("s3:" + w[-3:])

    # 문장 끝 2~3글자 (종결어미 집중)
    for sent in split_sentences(norm):
        hw = HANGUL_WORD_RE.findall(sent)
        if hw:
            last = hw[-1]
            if len(last) >= 3 and last[-1] in ("다", "요", "죠", "까", "네"):
                tokens.append("e2:" + last[-2:])
                tokens.append("e3:" + last[-3:])

    return tokens


def extract_punct_features(raw_text: str) -> list[float]:
    """구두점 전용 채널 (유저스크립트에서 w_punct로 가중치 독립 조절)."""
    n_chars = max(len(raw_text), 1)
    per_100 = 100.0 / n_chars

    emdash = raw_text.count("—") + raw_text.count("–")
    middot = raw_text.count("·") + raw_text.count("ㆍ")
    corner = (
        raw_text.count("「")
        + raw_text.count("」")
        + raw_text.count("『")
        + raw_text.count("』")
    )
    curly = (
        raw_text.count("‘")
        + raw_text.count("’")
        + raw_text.count("“")
        + raw_text.count("”")
    )
    bullet = sum(raw_text.count(ch) for ch in ("•", "▪", "▸", "▶", "■", "◆", "◇"))

    # 시간(20:00)이나 URL(https:) 제외 콜론
    cleaned_colon = TIME_OR_URL_COLON_RE.sub("", raw_text)
    colon_struct = cleaned_colon.count(":")

    ellipsis = len(re.findall(r"\.{2,}|…", raw_text))
    exclam = raw_text.count("!")

    # 숫자·날짜 범위(3~5%, 11월~12월) 제외한 문체용 물결표
    cleaned_tilde = NUM_TILDE_RE.sub("", raw_text)
    tilde_style = cleaned_tilde.count("~")

    return [
        math.log1p(emdash * per_100),
        math.log1p(middot * per_100),
        math.log1p(corner * per_100),
        math.log1p(curly * per_100),
        math.log1p(bullet * per_100),
        math.log1p(colon_struct * per_100),
        math.log1p(ellipsis * per_100),
        math.log1p(exclam * per_100),
        math.log1p(tilde_style * per_100),
    ]


def extract_emoji_features(raw_text: str) -> list[float]:
    """이모지 전용 채널 (유저스크립트에서 w_emoji로 가중치 독립 조절)."""
    n_chars = max(len(raw_text), 1)
    per_100 = 100.0 / n_chars

    struct_set = FEATURE_SPEC["ai_structured_emojis"]
    struct_cnt = 0
    for em in struct_set:
        struct_cnt += raw_text.count(em)

    # 문단 시작부(앞 4자 이내)에 구조화 이모지가 오면 1.0
    head = raw_text.lstrip()[:4]
    struct_lead = 1.0 if any(em in head for em in struct_set) else 0.0

    all_emojis = len(EMOJI_RE.findall(raw_text))
    total_cnt = max(all_emojis, struct_cnt)
    casual_cnt = max(total_cnt - struct_cnt, 0)

    return [
        struct_lead,
        math.log1p(struct_cnt * per_100),
        math.log1p(casual_cnt * per_100),
        math.log1p(total_cnt * per_100),
    ]
