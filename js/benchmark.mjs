// node js/benchmark.mjs [문단.jsonl]  (DOM 처리, 파일 읽기 시간 제외)
import fs from "node:fs";
import os from "node:os";
import { performance } from "node:perf_hooks";
import { createSlopScorer } from "./scorer.js";

const filename = process.argv[2];
const texts = filename
  ? fs.readFileSync(filename, "utf8").trim().split(/\r?\n/).filter(Boolean)
      .map(line => JSON.parse(line).text).filter(text => typeof text === "string" && text.trim())
  : [
      "앞에서 만든 함수에 빈 목록을 넘겨 보자. 이때 함수가 돌려준 값은 0이다. 목록에 숫자 하나를 넣으면 결과는 어떻게 바뀔까?",
      "저장 버튼을 누르면 같은 폴더에 복사본이 생깁니다. 파일명이 겹치면 이름 끝에 번호가 붙고 기존 파일은 그대로 남습니다.",
      "열차가 출발하고 한참 뒤에야 주머니에 넣어 둔 종이 표가 생각났다. 돌아오는 길에는 역 앞 작은 식당에서 저녁을 먹었다.",
    ];
if (!texts.length) throw new Error("채점할 문단이 없습니다.");
const json = fs.readFileSync(new URL("./model_weights.json", import.meta.url), "utf8");
const start = performance.now();
const scorer = createSlopScorer(JSON.parse(json));
let checksum = scorer.scoreParagraph(texts[0]).score;
const cold = performance.now() - start;
const batch = (offset) => {
  const t = performance.now();
  for (let i = 0; i < 100; i++) {
    checksum += scorer.scoreParagraph(texts[(offset + i) % texts.length]).score;
  }
  return performance.now() - t;
};
for (let i = 0; i < 5; i++) batch(i * 100);
const times = Array.from({ length: 100 }, (_, i) => batch(i * 100)).sort((a, b) => a - b);
if (!Number.isFinite(checksum)) throw new Error("점수에 유효하지 않은 값이 있습니다.");
const meanChars = texts.reduce((a, x) => a + Array.from(x).length, 0) / texts.length;
console.log(process.version, os.cpus()[0].model);
console.log(`inputs=${texts.length}, mean_chars=${meanChars.toFixed(1)}, cold_ms=${cold.toFixed(2)}`);
console.log(`100 paragraphs × 100 batches: median_ms=${times[49].toFixed(2)}, p95_ms=${times[94].toFixed(2)}`);
