# Korean Slop Killer

블로그와 커뮤니티 게시글을 **문단 단위**로 분석해 AI 특유의 말투 점수를 매기고, **문체, 구두점, 이모지 가중치를 독립적으로 조절**해 차단하거나 흐림 처리하는 초경량 Pure JS 감지기입니다.

## 아키텍처 (3-채널 분리 스코어링)

```text
score = sigmoid(
    w_style * logit_style(이모지 및 특수구두점 제거된 순수 문체)
  + w_punct * logit_punct(구두점 채널, bias=0)
  + w_emoji * logit_emoji(이모지 채널, bias=0)
)
```

- **Style 채널**: 이모지와 특수 구두점(`—`, `·`, `「」`, `‘’`, `•`, `...`, `!`, `~`)을 정규화 및 제거한 뒤 어미 일관성(`end_dominant_ratio`, `end_max_run_ratio`), `~예요/이에요` 및 `~것이에요` 비율, 대조/과잉수사/메타해설 레토릭, 문장 호흡, 1인칭 체험 및 구어 신호 등 26개 문체 피처(+ 확장 시 문법 말미 suffix n-gram)만으로 학습합니다.
- **Punct 채널 (`w_punct` 조절)**: `—`, `·`, `「」`, `‘’`, `•`는 AI 가점, `...`, `!`, 문체용 `~`는 사람 감점 (`bias=0`이라 평범한 문단에서는 슬라이더 영향 없음).
- **Emoji 채널 (`w_emoji` 조절)**: 문두 및 구조화 이모지(`📌✅💡🔥👉` 등)와 일상/감정 이모지를 분리 평가 (`bias=0`).

## 실행 방법

```bash
# 1. config/sources.json 기준으로 수집 -> 교차검증 -> JS 모델 및 유저스크립트 생성 -> Python-JS 일치 검증
python3 scripts/run_pipeline.py --collect

# 기존 수집 데이터로 재학습, 평가, 익스포트만 실행
python3 scripts/run_pipeline.py
```

## 유저스크립트 설치

1. Tampermonkey 또는 Violentmonkey에서 새 스크립트 생성
2. `js/korean-slop-killer.user.js` 전체 붙여넣기 후 저장 (외부 CDN/WASM 의존성 없음, ~42KB 단일 파일)
3. **모든 웹페이지**(`http://*/*`, `https://*/*`)에서 한국어 문단이 감지되면 자동 작동합니다.
   - **프런티어 LLM 서비스 제외**: ChatGPT, Claude, Gemini/AI Studio/NotebookLM, Grok, Perplexity, DeepSeek, Mistral, Copilot, Meta AI, Poe, OpenRouter, LMArena, Qwen, Kimi, Cohere, Wrtn, CLOVA X 등은 `@exclude` 및 런타임 가드로 자동 제외됩니다.
   - 한국어 문단이 없는 영문/웹앱 페이지에서는 패널이 자동으로 숨겨집니다.
   - 우측 하단 `Korean Slop Killer` 패널에서 `w_style`, `w_punct`, `w_emoji`, `차단 임계값`, `이 사이트 제외`를 실시간으로 조절할 수 있습니다.

## 데이터 확장 방법

1. **브라우저에서 바로 수집 (Cloudflare 보호 사이트 포함 모든 웹사이트)**
   - 해당 페이지를 연 상태에서 우측 하단 `Korean Slop Killer` 패널 -> **`AI로 복사`** 또는 **`사람으로 복사`** 클릭 (또는 `.jsonl 저장` 후 `data/custom/`에 넣기)
   - 터미널에서 클립보드 내용을 병합하고 재학습:
     ```bash
     python3 scripts/add_captured.py && python3 scripts/run_pipeline.py
     ```
2. **네이버 블로그 일괄 수집**
   - `config/sources.json`에 `label: 0`(사람) 또는 `label: 1`(AI) 블로그를 추가하고 `python3 scripts/run_pipeline.py --collect`를 실행합니다. 블로그 다양성이 확보(클래스당 10~15개 이상)되면 `--with-suffix` 옵션으로 어미 suffix n-gram을 켤 수 있습니다.

## AI 에이전트 지침 및 문서 교정 스킬

- `AGENTS.md`: 저장소 개발 규칙 및 Anti-Slop 한국어 작성 지침
- `rules/GLOBAL_AGENTS.md`: 모든 프로젝트 공통 전역 에이전트 지침 템플릿
- `rules/STYLE_RULES.md`: 한국어 문체 전용 지침
- `.agents/skills/korean-deslop/`: 기존 한국어 문서의 AI 말투를 문단별로 진단(`scripts/score_doc.mjs`)하고 교정하는 에이전트 스킬
