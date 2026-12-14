/**
 * Python 모델 출력과 Pure JS 스코어러 출력의 수치 일치(Parity) 검증 스크립트.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createSlopScorer } from "./scorer.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const weights = JSON.parse(fs.readFileSync(path.join(__dirname, "model_weights.json"), "utf8"));
const fixture = JSON.parse(fs.readFileSync(path.join(__dirname, "parity_fixture.json"), "utf8"));

const scorer = createSlopScorer(weights);

let maxDiff = 0;
let checked = 0;
for (const item of fixture) {
  const jsRes = scorer.scoreParagraph(item.text, item.opts);
  for (const key of ["score", "style_score", "logit_total", "logit_style", "logit_punct", "logit_emoji"]) {
    const diff = Math.abs(jsRes[key] - item.expected[key]);
    if (diff > maxDiff) maxDiff = diff;
    if (!Number.isFinite(diff) || diff >= 1e-3) {
      console.error(`MISMATCH on #${checked} (${key}): py=${item.expected[key]}, js=${jsRes[key]}`);
      process.exit(1);
    }
  }
  checked += 1;
}

console.log(`[parity] PASS! Checked ${checked} cases across 3 channels (max_abs_diff=${maxDiff.toExponential(2)})`);
