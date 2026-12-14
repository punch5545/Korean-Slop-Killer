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

- **Style 채널**은 이모지와 특수 구두점을 걷어낸 뒤 어미 반복, 문장 길이 등 30개 항목과 한국어 소형 언어모델의 예측을 함께 씁니다. 어미 n-gram은 별도로 켤 수 있습니다.
- **Punct 채널 (`w_punct` 조절)**: `—`, `·`, `「」`, `‘’`, `•`는 AI 가점, `...`, `!`, 문체용 `~`는 사람 감점 (`bias=0`이라 평범한 문단에서는 슬라이더 영향 없음).
- **Emoji 채널 (`w_emoji` 조절)**: 문두 및 구조화 이모지(`📌✅💡🔥👉` 등)와 일상/감정 이모지를 분리 평가 (`bias=0`).

## Apple Silicon Mac에서 실행하기

터미널에서 프로젝트 폴더로 이동합니다. arm64 Python 3.12와 검사 창에 필요한 Tk를 준비합니다. 이 PC에서 만든 `ksk-adapters.zip`을 다운로드 폴더에 두고 아래 명령을 실행하십시오. 어댑터는 Git에 포함하지 않습니다. 다른 PC에서 옮길 때는 학습이 끝난 프로젝트의 `artifacts` 폴더를 그대로 복사해도 됩니다. 이때 압축 해제 명령은 건너뜁니다.

```sh
unzip -n ~/Downloads/ksk-adapters.zip
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-pretrained.txt
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/setup_mac.py
./browser-exaone.command
```

설치 스크립트는 Hugging Face에서 EXAONE 원본을 받은 뒤 일반 글과 네이버용 어댑터를 각각 불러 한 문단씩 검사합니다. Kanana도 쓰려면 설치 명령 끝에 `--kanana`를 붙입니다. [모델별 사용 조건](rules/PRETRAINED.md)을 확인하십시오.

브라우저를 쓸 때는 서버 창을 열어 둡니다. 별도 검사 창은 `./detect.command`로 실행합니다. MPS를 사용할 수 없으면 CPU로 실행합니다. GPU 연산 중 문제가 생기면 `KSK_DEVICE=cpu ./browser-exaone.command` 또는 `KSK_DEVICE=cpu ./detect.command`로 다시 실행합니다. 명령줄 검사에서는 `--device mps` 또는 `--device cpu`로 장치를 지정할 수 있습니다.

## PC에서 실시간으로 사용하기

**PC에서 검사하려면** Windows에서 [detect.cmd](detect.cmd)를 실행하고 한 줄에 한 문단씩 붙여 넣습니다. 네이버 글은 "네이버 블로그 / EXAONE 4.0 1.2B + 기존 감지기"를 선택하십시오. 경고 문단에 고칠 표현이 있으면 원문 아래에 수정안이 나타납니다. 원문에 커서를 놓고 다시 쓰기 버튼을 누르면 PC에서 EXAONE이 별도 초안을 작성합니다. 숫자와 조건이 원문과 일치하는지 확인한 뒤 사용하십시오.

위키독스용 EXAONE과 Kanana는 별도로 선택합니다. 설치와 학습 방법, 속도, 평가 결과는 [로컬 모델 안내](rules/PRETRAINED.md)에 있습니다. 비상업 연구용입니다. Powered by Kanana.

### 브라우저에서 EXAONE으로 자동 교정하기

1. Windows에서 [browser-exaone.cmd](browser-exaone.cmd), Mac에서 [browser-exaone.command](browser-exaone.command)를 열고 서버 창을 유지합니다. 새 PC에서는 [모델 준비 방법](rules/PRETRAINED.md)에 따라 원본과 두 EXAONE 어댑터를 먼저 준비합니다.
2. Tampermonkey 또는 Violentmonkey에서 [유저스크립트](js/korean-slop-killer.user.js)를 업데이트하고 127.0.0.1 연결을 허용합니다.
3. 웹페이지를 새로 열고 오른쪽 아래 패널의 "이 사이트에서 로컬 EXAONE 사용"을 켭니다. 사이트마다 한 번씩 설정합니다.
4. 재검사를 통과한 수정안은 경고 옆에 펼쳐집니다. 원문은 그대로 남습니다. 서버를 종료하려면 해당 창에서 Ctrl+C를 누릅니다.

처음 요청할 때 모델을 불러옵니다. 브라우저용 채점 결과가 먼저 나오고 EXAONE 점수와 수정안이 순서대로 표시됩니다. 한 문장에서 숫자나 조건이 달라지면 그 문장은 원문으로 두고 검사를 통과한 문장만 고칩니다. 필요하면 짧은 문장 한 개를 한 번 더 교정합니다. EXAONE 초안과 문구 교정으로 만든 후보를 문단 단위로 각각 다시 검사합니다. 원문보다 점수가 낮고 현재 경고와 차단 기준을 모두 밑돌 때만 "재검사 통과"로 표시합니다. 점수만 낮아졌으면 검토용으로 접어 두고, 개선된 후보가 없으면 생성을 보류합니다. 숫자, 고유명사, 조건은 원문과 대조하십시오.

연동은 기본으로 꺼져 있습니다. 이때 브라우저에서 CPU로 채점하며 Python이나 GPU가 필요 없습니다. 서버와 연결이 끊겨도 이 방식으로 계속 검사합니다.

처음 한국어 문단을 만나면 126가지 문법 토큰 사이의 전이 점수를 계산해 둡니다. 이후 본문이 바뀌면 200ms 단위로 변경을 모아 다시 검사합니다. 본문과 가중치가 그대로인 문단은 전에 계산한 값을 씁니다.

속도는 `node js/benchmark.mjs`로 재거나 인자로 문단 JSONL 파일을 지정합니다. 측정 범위는 모델 초기화와 채점이며 웹페이지에서 본문을 찾고 화면에 표시하는 시간은 따로 걸립니다. [언어모델의 구조와 평가 결과](rules/WIKIDOCS.md)를 참고하십시오.

## 재학습

```bash
python3 -m pip install numpy scipy

# 1. config/sources.json 기준으로 수집 -> 교차검증 -> JS 모델 및 유저스크립트 생성 -> Python-JS 일치 검증
python3 scripts/run_pipeline.py --collect

# 기존 수집 데이터로 재학습, 평가, 익스포트만 실행
python3 scripts/run_pipeline.py

# 같은 출처를 뺀 조건으로 언어모델 적용 전후 비교 (로컬 원문 필요)
python3 scripts/compare_lm.py
```

## 유저스크립트 설치

1. Tampermonkey 또는 Violentmonkey에서 새 스크립트 생성
2. [korean-slop-killer.user.js](js/korean-slop-killer.user.js) 전체 붙여넣기 후 저장 (외부 CDN/WASM 의존성 없음, 약 116KiB 단일 파일)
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

### 위키독스 기술 문서

[책별 설정](config/wikidocs.json)에 책 번호와 라벨을 넣고 본문 페이지 번호를 등록합니다. 예를 들어 `https://wikidocs.net/6`은 책 1의 학습 페이지이고, 같은 책의 13번은 검증용입니다. `pages`는 학습에 쓰고 `holdout`은 검증에만 씁니다. 책 번호와 페이지 번호는 모델 입력에 쓰지 않습니다.

AI 사용 여부를 판단하기 어려운 책은 `label`을 `null`로 둡니다. 해당 책의 원문은 보관하되 등록한 페이지나 책 번호로 식별한 문단은 가져오기, 학습, 평가에서 모두 건너뜁니다. 새 본문에 책 번호가 없으면 페이지 번호를 설정에 추가해야 합니다.

브라우저에서 본문을 열고 저장한 JSONL 파일을 아래처럼 가져옵니다. URL이 등록된 본문과 일치하면 책별로 묶고, 파일의 라벨이 설정과 다르면 충돌한 행을 알립니다. 출처를 식별할 수 없는 페이지는 일반 웹 수집 자료로 처리합니다.

```bash
python3 scripts/add_captured.py capture.jsonl
python3 scripts/run_pipeline.py
python3 -m unittest discover -s tests
node --check js/korean-slop-killer.user.js
```

검증 문단이 있으면 파이프라인이 해당 책 전체를 학습에서 빼고 경고와 차단 건수를 출력합니다. [8권의 평가 결과](rules/WIKIDOCS.md)에 표본 수와 오탐 건수를 기록했습니다. 원문은 로컬에만 남으므로 새로 복제한 저장소에서 `--collect`를 실행하면 네이버 블로그만 수집합니다.

## AI 에이전트 지침 및 문서 교정 스킬

- `AGENTS.md`: 저장소 개발 규칙 및 Anti-Slop 한국어 작성 지침
- `rules/GLOBAL_AGENTS.md`: 모든 프로젝트 공통 전역 에이전트 지침 템플릿
- `rules/STYLE_RULES.md`: 한국어 문체 전용 지침
- `.agents/skills/korean-deslop/`: 기존 한국어 문서의 AI 말투를 문단별로 진단(`scripts/score_doc.mjs`)하고 교정하는 에이전트 스킬
