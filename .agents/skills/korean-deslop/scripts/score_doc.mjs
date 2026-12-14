#!/usr/bin/env node
/**
 * Korean Slop Killer 문서 진단 스크립트 (Markdown / 일반 텍스트 문단별 채점 및 감지 사유 출력)
 *
 * 사용법:
 *   node score_doc.mjs <파일경로> [--all] [--threshold 0.65] [--json]
 *   cat doc.md | node score_doc.mjs --stdin [--all]
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const skillRoot = path.resolve(__dirname, "..");

function resolveAsset(relFromRepo, relFromSkill) {
  const repoCandidate = path.resolve(skillRoot, "..", "..", "..", relFromRepo);
  if (fs.existsSync(repoCandidate)) return repoCandidate;
  const localCandidate = path.resolve(skillRoot, relFromSkill);
  if (fs.existsSync(localCandidate)) return localCandidate;
  throw new Error(`Required Korean Slop Killer asset not found: ${relFromRepo} or ${relFromSkill}`);
}

const scorerPath = resolveAsset("js/scorer.js", "resources/scorer.js");
const weightsPath = resolveAsset("js/model_weights.json", "resources/model_weights.json");

const { createSlopScorer } = await import(pathToFileURL(scorerPath).href);
const weights = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const scorer = createSlopScorer(weights);

function parseArgs(argv) {
  const opts = { file: null, stdin: false, all: false, json: false, threshold: 0.65, minChars: 50 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--stdin") opts.stdin = true;
    else if (a === "--all") opts.all = true;
    else if (a === "--json") opts.json = true;
    else if (a === "--threshold" && argv[i + 1]) opts.threshold = parseFloat(argv[++i]);
    else if (a === "--min-chars" && argv[i + 1]) opts.minChars = parseInt(argv[++i], 10);
    else if (!a.startsWith("-")) opts.file = a;
  }
  return opts;
}

function stripInlineMarkdown(line) {
  let s = line;
  // 이미지 제거, 링크는 표시 텍스트만 남김
  s = s.replace(/!\[[^\]]*\]\([^)]+\)/g, "");
  s = s.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
  // 인라인 코드, 강조 기호, 인용 마커 제거
  s = s.replace(/`([^`]+)`/g, "$1");
  s = s.replace(/\*\*([^*]+)\*\*/g, "$1");
  s = s.replace(/__([^_]+)__/g, "$1");
  s = s.replace(/^>\s?/, "");
  return s.replace(/\s+/g, " ").trim();
}

function extractParagraphs(raw) {
  const lines = raw.replace(/\r\n/g, "\n").split("\n");
  const paras = [];
  let inFence = false;
  let inFrontmatter = false;
  let buf = [];
  let startLine = 1;

  const flush = (endLine) => {
    if (buf.length === 0) return;
    const text = buf.join(" ").replace(/\s+/g, " ").trim();
    if (text) paras.push({ startLine, endLine, text });
    buf = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const lineNo = i + 1;
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (lineNo === 1 && trimmed === "---") {
      inFrontmatter = true;
      continue;
    }
    if (inFrontmatter) {
      if (trimmed === "---" || trimmed === "...") inFrontmatter = false;
      continue;
    }

    if (/^(`{3,}|~{3,})/.test(trimmed)) {
      flush(lineNo - 1);
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;

    // 빈 줄, 수평선, 표, HTML 주석, 헤딩 구분
    if (
      !trimmed ||
      /^([-*_])\1{2,}$/.test(trimmed) ||
      /^\|.*\|$/.test(trimmed) ||
      /^<!--.*-->$/.test(trimmed)
    ) {
      flush(lineNo - 1);
      continue;
    }

    // 헤딩이나 목록 항목은 독립 단위로 분리해 줄 번호를 정확히 유지
    if (/^#{1,6}\s+/.test(trimmed) || /^([-*+]|\d+[.)])\s+/.test(trimmed)) {
      flush(lineNo - 1);
      const cleaned = stripInlineMarkdown(
        trimmed.replace(/^#{1,6}\s+/, "").replace(/^([-*+]|\d+[.)])\s+/, "")
      );
      if (cleaned) paras.push({ startLine: lineNo, endLine: lineNo, text: cleaned });
      continue;
    }

    const cleaned = stripInlineMarkdown(trimmed);
    if (!cleaned) {
      flush(lineNo - 1);
      continue;
    }
    if (buf.length === 0) startLine = lineNo;
    buf.push(cleaned);
  }
  flush(lines.length);
  return paras;
}

const RULE_BANNED_PHRASES = [
  "가릅니다",
  "갈립니다",
  "축으로 나뉩니다",
  "축으로 나뉜다",
];

const HAEYO_ENDING_RE =
  /[가-힣]*(?:해요|예요|이에요|거예요|어요|아요|워요|여요|돼요|려요|세요|져요|쳐요|봐요|줘요|와요|가요|거든요|잖아요|네요|더라고요|더라구요|던데요|는데요|랍니다|나요|까요|죠)(?=[.!?]?(?:\s|$))/g;

function detectRuleViolations(text) {
  const hits = [];
  const bannedFound = RULE_BANNED_PHRASES.filter((p) => text.includes(p));
  if (bannedFound.length > 0) {
    hits.push(`금지표현: ${bannedFound.join(", ")}`);
  }
  const haeyoFound = text.match(HAEYO_ENDING_RE) || [];
  if (haeyoFound.length > 0) {
    const uniq = Array.from(new Set(haeyoFound)).slice(0, 4);
    hits.push(`해요체금지: ${uniq.join(", ")}`);
  }
  return hits;
}

function detectTriggers(text) {
  const spec = weights.spec;
  const hits = detectRuleViolations(text);

  const checkGroup = (label, list) => {
    const found = list.filter((p) => text.includes(p));
    if (found.length > 0) hits.push(`${label}: ${found.slice(0, 4).join(", ")}`);
  };

  checkGroup("대조/재정의", spec.ai_contrast_patterns);
  checkGroup("과잉수사", spec.ai_elevated_patterns);
  checkGroup("메타화법", spec.ai_meta_patterns);
  checkGroup("직역형태소", spec.ai_geosieyo_patterns);
  // 기술 문서에서 흔한 어구도 표시하되 금지 표현으로 취급하지 않는다.
  const groupLabels = { negation: "부정", reference: "앞뒤 참조", walkthrough: "실습과 예시", evidence: "근거와 확인" };
  const padded = " " + text;
  for (const group of spec.style_rate_groups || []) {
    const matches = spec[group + "_patterns"].filter((p) => padded.includes(p));
    if (matches.length) hits.push(`${groupLabels[group]}: ${matches.slice(0, 4).map((p) => p.trim()).join(", ")}`);
  }

  const punctHits = [];
  if (/[—–]/.test(text)) punctHits.push("—/–");
  if (/[·ㆍ]/.test(text)) punctHits.push("·");
  if (/[「」『』]/.test(text)) punctHits.push("「」");
  if (/[‘’“”]/.test(text)) punctHits.push("‘’/“”");
  if (/[•▪▸▶■◆◇]/.test(text)) punctHits.push("•/▶");
  if (punctHits.length > 0) hits.push(`장식구두점: ${punctHits.join(" ")}`);

  const structEmojis = spec.ai_structured_emojis.filter((em) => text.includes(em));
  if (structEmojis.length > 0) {
    hits.push(`구조화이모지: ${structEmojis.slice(0, 4).join(" ")}`);
  }

  if (/\([A-Za-z][A-Za-z0-9\s\-&/]{2,}\)/.test(text)) {
    hits.push("괄호영문병기");
  }

  return hits;
}

const opts = parseArgs(process.argv.slice(2));
if (!opts.file && !opts.stdin) {
  console.error("Usage: node score_doc.mjs <file> [--all] [--threshold 0.65] [--json]");
  console.error("   or: cat doc.md | node score_doc.mjs --stdin [--all]");
  process.exit(1);
}

const rawText = opts.stdin
  ? fs.readFileSync(0, "utf8")
  : fs.readFileSync(path.resolve(opts.file), "utf8");

const rawParas = extractParagraphs(rawText);
const results = [];
const codepointLength = (text) => Array.from(text).length;

for (const p of rawParas) {
  const noSpace = p.text.replace(/\s+/g, "");
  const hangul = (noSpace.match(/[가-힣]/g) || []).length;
  const hangulRatio = hangul / Math.max(codepointLength(noSpace), 1);
  const length = codepointLength(p.text);

  // 구조화 이모지나 장식 구두점, 금지 규칙 위반이 들어간 짧은 문장/소제목도 잡아내기 위해,
  // 기본 50자 이상 또는 (5자 이상 & 표면 슬롭/규칙 위반 감지)를 진단 대상에 포함
  const res = scorer.scoreParagraph(p.text);
  const ruleViolations = detectRuleViolations(p.text);
  const hasSurfaceSlop = res.logit_punct > 0.1 || res.logit_emoji > 0.1;
  const hasRuleViolation = ruleViolations.length > 0;
  if (hangulRatio < 0.4) continue;
  if (length < opts.minChars && !(length >= 5 && (hasSurfaceSlop || hasRuleViolation))) {
    continue;
  }

  results.push({
    startLine: p.startLine,
    endLine: p.endLine,
    len: length,
    score: res.score,
    style_score: res.style_score,
    logit_style: res.logit_style,
    logit_punct: res.logit_punct,
    logit_emoji: res.logit_emoji,
    hasRuleViolation,
    triggers: detectTriggers(p.text),
    preview: p.text.slice(0, 110),
  });
}

const flagged = results.filter(
  (r) =>
    r.score >= opts.threshold ||
    r.logit_punct > 0.1 ||
    r.logit_emoji > 0.1 ||
    r.hasRuleViolation
);
const blocked = results.filter((r) => r.score >= 0.8);
const avgScore =
  results.length > 0 ? results.reduce((acc, r) => acc + r.score, 0) / results.length : 0;

if (opts.json) {
  console.log(
    JSON.stringify(
      {
        target: opts.stdin ? "<stdin>" : opts.file,
        total_paragraphs: results.length,
        avg_score: Number(avgScore.toFixed(4)),
        flagged_count: flagged.length,
        blocked_count: blocked.length,
        items: opts.all ? results : flagged,
      },
      null,
      2
    )
  );
  process.exit(0);
}

console.log(
  `[Korean Slop Killer Audit] target=${opts.stdin ? "<stdin>" : opts.file} | ` +
    `scored=${results.length} | avg=${(avgScore * 100).toFixed(1)}% | ` +
    `flagged(>=${Math.round(opts.threshold * 100)}% or surface)=${flagged.length} | ` +
    `blocked(>=80%)=${blocked.length}`
);

const list = opts.all ? results : flagged;
if (list.length === 0) {
  console.log("  -> 통과! 기준을 넘는 Slop 문단이 없습니다.");
  process.exit(0);
}

for (const r of list) {
  const loc = r.startLine === r.endLine ? `L${r.startLine}` : `L${r.startLine}-L${r.endLine}`;
  const isSurface = r.logit_punct > 0.1 || r.logit_emoji > 0.1;
  const tag =
    r.score >= 0.8
      ? "BLOCK"
      : r.score >= opts.threshold
        ? "WARN "
        : r.hasRuleViolation
          ? "RULE "
          : isSurface
            ? "SURF "
            : "PASS ";
  const pct = (r.score * 100).toFixed(1).padStart(5, " ");
  const stPct = (r.style_score * 100).toFixed(1).padStart(5, " ");
  const ls = (r.logit_style >= 0 ? "+" : "") + r.logit_style.toFixed(2);
  const lp = (r.logit_punct >= 0 ? "+" : "") + r.logit_punct.toFixed(2);
  const le = (r.logit_emoji >= 0 ? "+" : "") + r.logit_emoji.toFixed(2);
  console.log(
    `\n[${tag}] ${loc} | score=${pct}% (style=${stPct}% | ls=${ls} lp=${lp} le=${le})`
  );
  console.log(`  text    : ${r.preview}${r.len > 110 ? "..." : ""}`);
  if (r.triggers.length > 0) {
    console.log(`  triggers: ${r.triggers.join(" | ")}`);
  }
}
