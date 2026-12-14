# AGENTS.md — Korean Slop Killer 지침

이 문서는 (1) AI 에이전트가 한국어 글/설명을 작성할 때 **Korean Slop Killer 감지 규칙을 준수해 AI 특유의 말투(슬롭)를 피하는 문체 지침**과, (2) **Korean Slop Killer 코드베이스·파이프라인을 수정할 때 지켜야 하는 개발 규칙**을 정의한다.

---

## 1. 한국어 작성 문체 규칙 (Anti-Slop Rules)

Korean Slop Killer의 3-채널 감지기(`Style` / `Punct` / `Emoji`)가 AI 말투로 판별하는 패턴을 피해서 자연스러운 한국어로 작성한다.

### 1-1. 순수 문체 (`Style` 채널)
- **`~해요`체 사용 금지**
  - `~해요`, `~예요`, `~이에요`, `~어요`, `~아요`, `~거든요`, `~는데요`, `~더라고요`, `~죠` 등 해요체 종결어미를 쓰지 않는다.
  - 문서 성격에 맞춰 합쇼체(`~습니다`, `~합니다`) 또는 평서체(`~다`, `~한다`)를 사용한다.
- **단일 어미 반복 금지 (`end_max_run_ratio`, `short_staccato_ratio`)**
  - 한 문단에서 같은 형태 종결만 3문장 이상 기계적으로 반복하거나, 10~35자 단문을 스타카토처럼 끊어 나열하지 않는다.
  - 연결어미와 문장 길이, 능동/서술 구조를 자연스럽게 변주해 호흡을 맞춘다.
- **명사 정의형·직역 형태소 회피 (`end_yeyo_ratio`, `ai_geosieyo_patterns`)**
  - `~하는 제도입니다`, `~기준입니다`, `~부분입니다` 같은 명사 정의 문장을 연속 사용하지 않는다.
  - `~라는 것이에요`, `~하는 것입니다` 같은 직역투 대신 동사 중심의 직접 서술형(`~합니다`, `~한다`)을 쓴다.
- **AI 대조·과잉수사·메타 프레이밍 회피 (`ai_contrast_patterns`, `ai_elevated_patterns`, `ai_meta_patterns`)**
  - 금지/지양 표현:
    - 대조/재정의/분류 상투구: `~와 달리`, `A가 아니라 B`, `A보다는 B에 가깝다`, `~뿐만 아니라`, `반면` 남발, **`가릅니다`**, **`갈립니다`**, **`~축으로 나뉩니다`**
    - 과잉 수사/보고서 술어: `뚜렷한 차이를 보입니다`, `가장 큰 무기`, `승부수`, `승부처`, `이질감이 듭니다`, `결론적으로`, `종합하면`, `요약하면`, `주목할 만한`, `다음과 같습니다`, `확보할 수 있습니다`, `지연 시간 없이`, `끊김 없이`
    - 메타 해설/브리핑 화법: `오늘은 ~를 정리합니다`, `정리해 드립니다`, `이 글을 쓰는 이유가 있습니다`, `숫자로 감을 잡아 봅니다`, `헷갈리기 쉬운 부분입니다`, `한 줄로 정리`, `결론부터:`
- **불필요한 한자어 접미사·괄호 영문 병기 자제 (`hanja_suffix_patterns`, `en_paren_rate`)**
  - `실질적·효율적·체계적·전반적·참여형·설치형` 같은 추상 한자어와 불필요한 괄호 영문 병기(`휴머노이드 로봇(Humanoid Robot)`)를 남발하지 않는다.
- **구체적이고 직접적인 서술**
  - 공허한 총론 대신 실제 동작·수치·경험·제약 조건을 바로 말한다.

### 1-2. 구두점 (`Punct` 채널)
- **AI 특유 장식 구두점 사용 금지/최소화**:
  - `—`, `–` (em/en-dash)
  - `·`, `ㆍ` (가운뎃점 나열: `보도자료·공고·약관`)
  - `「」`, `『』` (낫표/겹낫표)
  - `‘’`, `“”` (둥근 따옴표 — 일반 직선 따옴표 `'` / `"` 사용)
  - `•`, `▪`, `▸`, `▶`, `■` (본문 문단 안의 인라인 불릿 나열)
- 일반 마침표(`.`), 쉼표(`,`), 물음표(`?`) 위주로 담백하게 쓴다.

### 1-3. 이모지 (`Emoji` 채널)
- **문두·소제목 구조화 이모지 금지 (`emoji_struct_lead`, `emoji_struct_rate`)**:
  - `📌`, `✅`, `💡`, `🔥`, `👉`, `✨`, `🎯`, `🔍`, `📊`, `⚡`, `📝`, `1️⃣` 등을 줄 첫머리나 목록 장식으로 붙이지 않는다.

### 1-4. 작성 문단 자체 검증 (선택)
한국어 장문/블로그/안내문을 작성한 뒤 아래 명령으로 Korean Slop Killer 점수를 직접 점검할 수 있다 (목표: `score < 0.65`, `logit_punct <= 0`, `logit_emoji <= 0`):

```bash
node --input-type=module -e '
import fs from "node:fs";
import { createSlopScorer } from "./js/scorer.js";
const scorer = createSlopScorer(JSON.parse(fs.readFileSync("./js/model_weights.json", "utf8")));
console.log(scorer.scoreParagraph("여기에 검증할 한국어 문단을 넣습니다."));
'
```

---

## 2. Korean Slop Killer 저장소 개발·운영 규칙

이 저장소에서 코드·모델·유저스크립트를 수정할 때는 아래 불변 조건을 반드시 유지한다.

### 2-1. 단일 진실 공급원 (Single Source of Truth)
- **생성 산출물 직접 편집 금지**: `js/korean-slop-killer.user.js`와 `js/model_weights.json`은 생성 파일이다.
  - 유저스크립트 UI/DOM 로직 수정 → `korean_slop_killer/export_js.py` (`USERSCRIPT_TEMPLATE`)
  - 추론/피처 로직 수정 → `korean_slop_killer/features.py`와 `js/scorer.js`를 **항상 함께 수정**
  - 패턴 리스트 추가/수정 → `korean_slop_killer/features.py`의 `FEATURE_SPEC` 수정 (JSON으로 JS에 자동 전달됨)
- 수정 후 반드시 `python3 scripts/run_pipeline.py`로 재생성한다.

### 2-2. 모델 아키텍처 불변 조건
1. **3-채널 완전 분리 유지**: `Style` / `Punct` / `Emoji` 채널을 섞지 않는다.
   - `Style` 채널은 반드시 `normalize_for_style()`로 이모지·특수구두점을 제거한 텍스트만 입력받는다.
   - `Punct`와 `Emoji` 채널은 반드시 `fit_intercept=False` (`bias=0`)를 유지해, 기호·이모지가 없는 문단에서 유저스크립트 가중치 슬라이더(`w_punct`, `w_emoji`)가 점수를 왜곡하지 않게 한다.
2. **주제 편향·레지스터 편향 방지**:
   - 특정 어미 방향(`~습니다` vs `~해요`)에 편향되지 않는 레지스터 중립 피처를 우선한다.
   - 학습 시 `compute_blog_balanced_weights()`로 소스(`blog_id`)별 문단 수 불균형을 보정한다.
   - 새 피처 추가 시 포스트 분할 지표뿐 아니라 **Leave-One-Blog-Out (LOBO)** 일반화 성능을 반드시 확인한다.
3. **Zero-dependency Pure JS 유지**:
   - 유저스크립트는 외부 CDN, WASM, ONNX 런타임 없이 단일 파일로 동작해야 한다.
   - JS 문자열 길이는 이모지 UTF-16 서러게이트 페어 오차를 막기 위해 `codepointLength()`(`Array.from(str).length`)를 사용한다.
4. **프런티어 LLM 서비스 제외 유지**:
   - `@match http://*/*`, `https://*/*` 전체 사이트 적용을 유지하되, `korean_slop_killer/export_js.py`의 `@exclude`와 `EXCLUDED_LLM_HOSTS` / `isExcludedLlmService()` 런타임 가드를 함께 관리한다.

### 2-3. 데이터 수집 및 재학습 흐름
- **웹페이지 수집 데이터 반영** (유저스크립트에서 `AI로 복사` / `사람으로 복사` 후):
  ```bash
  python3 scripts/add_captured.py && python3 scripts/run_pipeline.py
  ```
- **네이버 블로그 소스 추가**: `config/sources.json`에 `label: 0`(사람) 또는 `label: 1`(AI) 항목 추가 후:
  ```bash
  python3 scripts/run_pipeline.py --collect
  ```
- `data/raw/*.jsonl`과 `data/custom/*.jsonl`은 자동 병합·중복 제거되며 `.gitignore`로 커밋에서 제외된다.
- 봇 차단/Cloudflare 챌린지가 걸린 사이트는 크롤러로 우회 시도하지 않고 유저스크립트의 브라우저 수집 버튼을 사용한다.

### 2-4. 변경 후 필수 검증 체크리스트
코드나 피처를 수정한 뒤에는 반드시 아래를 모두 통과시켜야 한다:
1. `python3 scripts/run_pipeline.py` — 학습, LOBO 평가, `js/model_weights.json`·`js/korean-slop-killer.user.js` 생성, Python↔JS 150케이스 parity 검증 (`max_abs_diff < 1e-3`)
2. `node --check js/korean-slop-killer.user.js` — 생성된 유저스크립트 구문 검사
3. LLM 제외 규칙을 수정한 경우 `isExcludedLlmService` 단위 검증 실행
