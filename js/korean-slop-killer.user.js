// ==UserScript==
// @name         Korean Slop Killer - 한국어 AI 말투 감지기 (v0.3)
// @namespace    https://github.com/punch5545/Korean-Slop-Killer
// @version      0.3.0
// @description  모든 웹사이트의 한국어 문단에서 AI 특유 말투/구두점/이모지를 분리 점수화하여 차단·흐림 처리 (프런티어 LLM 서비스 제외 + 학습 데이터 원클릭 수집)
// @match        http://*/*
// @match        https://*/*
// @exclude      *://chatgpt.com/*
// @exclude      *://*.chatgpt.com/*
// @exclude      *://chat.openai.com/*
// @exclude      *://platform.openai.com/*
// @exclude      *://claude.ai/*
// @exclude      *://*.claude.ai/*
// @exclude      *://console.anthropic.com/*
// @exclude      *://platform.claude.com/*
// @exclude      *://gemini.google.com/*
// @exclude      *://aistudio.google.com/*
// @exclude      *://notebooklm.google.com/*
// @exclude      *://grok.com/*
// @exclude      *://*.grok.com/*
// @exclude      *://console.x.ai/*
// @exclude      *://x.com/i/grok*
// @exclude      *://perplexity.ai/*
// @exclude      *://*.perplexity.ai/*
// @exclude      *://chat.deepseek.com/*
// @exclude      *://*.deepseek.com/*
// @exclude      *://chat.mistral.ai/*
// @exclude      *://console.mistral.ai/*
// @exclude      *://copilot.microsoft.com/*
// @exclude      *://meta.ai/*
// @exclude      *://www.meta.ai/*
// @exclude      *://poe.com/*
// @exclude      *://openrouter.ai/*
// @exclude      *://lmarena.ai/*
// @exclude      *://*.lmarena.ai/*
// @exclude      *://chat.lmsys.org/*
// @exclude      *://huggingface.co/chat*
// @exclude      *://chat.qwen.ai/*
// @exclude      *://kimi.moonshot.cn/*
// @exclude      *://kimi.com/*
// @exclude      *://*.kimi.com/*
// @exclude      *://chat.z.ai/*
// @exclude      *://coral.cohere.com/*
// @exclude      *://dashboard.cohere.com/*
// @exclude      *://console.groq.com/*
// @exclude      *://api.together.ai/*
// @exclude      *://wrtn.ai/*
// @exclude      *://*.wrtn.ai/*
// @exclude      *://clova-x.naver.com/*
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        GM_setClipboard
// @run-at       document-idle
// ==/UserScript==

(function () {
  "use strict";

  // 프런티어 LLM 서비스 트래픽 런타임 2차 가드 (SPA 라우팅 및 매니저별 @exclude 편차 대응)
  const EXCLUDED_LLM_HOSTS = [
    /(^|\.)chatgpt\.com$/i,
    /^(chat|platform)\.openai\.com$/i,
    /(^|\.)claude\.ai$/i,
    /^console\.anthropic\.com$/i,
    /^platform\.claude\.com$/i,
    /^(gemini|aistudio|notebooklm)\.google\.com$/i,
    /(^|\.)grok\.com$/i,
    /^console\.x\.ai$/i,
    /(^|\.)perplexity\.ai$/i,
    /(^|\.)deepseek\.com$/i,
    /^(chat|console)\.mistral\.ai$/i,
    /^copilot\.microsoft\.com$/i,
    /^(www\.)?meta\.ai$/i,
    /^poe\.com$/i,
    /^openrouter\.ai$/i,
    /(^|\.)lmarena\.ai$/i,
    /^chat\.lmsys\.org$/i,
    /^chat\.qwen\.ai$/i,
    /(^|\.)kimi\.(com|moonshot\.cn)$/i,
    /^chat\.z\.ai$/i,
    /^(coral|dashboard)\.cohere\.com$/i,
    /^console\.groq\.com$/i,
    /^api\.together\.ai$/i,
    /(^|\.)wrtn\.ai$/i,
    /^clova-x\.naver\.com$/i,
  ];

  function isExcludedLlmService(loc) {
    const host = (loc.hostname || "").toLowerCase();
    const pathname = (loc.pathname || "").toLowerCase();
    for (let i = 0; i < EXCLUDED_LLM_HOSTS.length; i++) {
      if (EXCLUDED_LLM_HOSTS[i].test(host)) return true;
    }
    if ((host === "x.com" || host === "twitter.com") && pathname.startsWith("/i/grok")) {
      return true;
    }
    if (host === "huggingface.co" && pathname.startsWith("/chat")) {
      return true;
    }
    return false;
  }

  if (isExcludedLlmService(window.location)) return;

  const MODEL_WEIGHTS = {"version":"0.1.0","spec":{"ai_contrast_patterns":["와 달리","과 달리","반면","뿐만 아니라","가 아니라","이 아니라","보다는","에 가까워","에 가깝","에 비해","오히려","이와 반대로","한편으로는"],"ai_elevated_patterns":["차이를 보","큰 무기","승부수","승부처","이질감","핵심은","결론적으로","종합하면","요약하면","주목할","다음과 같","에 있습니다","할 수 있습니다","해야 합니다","피하려면","경로를 밟","확보할","부각","지연 시간","끊김 없이","실전 배치","대표적인","필수적","효율적","체계적","실질적","본격적","전반적","구체적","유의해야","고려해야","역할을 합","영향을 미","것으로 분석","것으로 보입","것으로 예상","할 전망","최적화","극대화","가시화","차별화"],"ai_meta_patterns":["정리해요","정리했어요","정리해 드","정리하면","이유가 있어요","감을 잡아","헷갈리기 쉬운","알아 둘 점","알아두면","확인해 주세요","참고하세요","기준이에요","부분이에요","제도예요","구조라서","방식이 아니","한 줄로","공식 원문","보도자료","기준으로","살펴보겠","알아보겠","핵심 포인트","짚어보","묶었어요","가릅니다","갈립니다","축으로 나뉩니다","축으로 나뉜다"],"ai_geosieyo_patterns":["것이에요","것입니다","는 것이","라는 것이","다는 것이"],"connective_patterns":["으며","하며","지만","다면","라면","면서","므로","도록","만큼","더라도","는데도","있으며","없으며"],"hanja_suffix_patterns":["적인","적으로","적 ","성 ","화 ","형 ","용 ","별 "],"human_exp_patterns":["갔어요","갔습니다","다녀왔","먹었","봤어요","봤습니다","느꼈","느껴지","샀어요","샀습니다","선택했","구경","방문했","이용했","예약했","찍었","걸었","탔어요","탔습니다","들려주","기억이","후기","꿀팁"],"human_first_person_patterns":["제가 ","저도 ","저는 ","저희","우리 ","저라면","개인적으로","솔직히","남편","아들","가족","친구","내가 ","나는 ","나도 "],"human_colloquial_patterns":["딱 ","진짜","완전","아무튼","뭔가","막 ","좀 ","쫌","확 ","엄청","되게","그냥","일단","근데","어쨌든","훨씬","너낌","폭풍","이뻐","예뻐","강추","대박","가성비","솔직"],"human_informal_patterns":["거 같","것 같","할거","될거","인데요","거든요","잖아요","더라구요","더라고요","랍니다","이랍니다","던데요"],"ai_structured_emojis":["📌","✅","✔","☑","💡","🔥","👉","✨","🎯","🔍","📊","📈","📉","⚡","📝","📋","🗓","⏰","💰","💳","🎁","📢","🚨","⚠","▶","▷","🔹","🔸","⭐","🌟","1️⃣","2️⃣","3️⃣","4️⃣","5️⃣","①","②","③","④","⑤"]},"dense_names":["end_dominant_ratio","end_yeyo_ratio","end_geosieyo_rate","end_colloquial_ratio","end_entropy","end_max_run_ratio","ai_contrast_rate","ai_elevated_rate","ai_meta_rate","en_paren_rate","avg_sent_len","sent_len_std","long_sent_ratio","short_staccato_ratio","comma_per_100","connective_rate","hanja_suffix_rate","avg_eojeol_len","question_ratio","human_exp_rate","human_first_person_rate","human_colloquial_rate","human_jamo_rate","human_informal_rate","digit_ratio","ttr_eojeol"],"punct_names":["punct_emdash","punct_middot","punct_corner_quote","punct_curly_quote","punct_bullet","punct_colon_struct","punct_ellipsis","punct_exclam","punct_tilde_style"],"emoji_names":["emoji_struct_lead","emoji_struct_rate","emoji_casual_rate","emoji_total_rate"],"dense_mean":[0.42968,0.0467,0.01236,0.11077,0.4278,0.19928,0.02893,0.02413,0.02757,0.05881,0.59441,0.12091,0.32941,0.06729,0.41944,0.18598,0.15453,0.52951,0.02857,0.06979,0.08469,0.06703,0.02496,0.08321,0.03666,0.96927],"dense_std":[0.4368,0.16538,0.08966,0.28538,0.15912,0.28374,0.1524,0.13746,0.13682,0.18488,0.21864,0.22999,0.43776,0.19326,0.54521,0.36898,0.32682,0.0634,0.13125,0.24892,0.2669,0.24177,0.15102,0.27623,0.05875,0.06325],"style_dense_w":[-0.04325,0.22725,-0.10383,-0.29668,0.17712,1.07518,-0.26721,0.02069,0.37961,0.20005,0.26093,-0.27297,0.04378,0.57572,0.04065,-0.19992,0.28212,-0.60998,0.15081,-0.69312,-0.1358,-0.19918,-0.45982,-1.40705,-0.05708,0.18724],"suffix_vocab":[],"suffix_idf":[],"style_suffix_w":[],"style_b":-0.90208,"punct_w":[1.43095,1.74428,1.66017,0.68931,1.33614,-0.04495,-1.02525,-1.38974,-0.66645],"emoji_w":[1.15961,0.95249,-0.50576,-0.15327],"defaults":{"w_style":1.0,"w_punct":1.0,"w_emoji":1.0,"threshold_warn":0.65,"threshold_block":0.8}};

  /**
 * Korean Slop Killer Pure JS 3-Channel Scorer (Zero-dependency, Browser & Node.js compatible)
 *
 * korean_slop_killer/features.py + korean_slop_killer/model.py 와 100% 동일한 수학식/피처 추출을 수행한다.
 */

const EMOJI_RE = /[\u{1F300}-\u{1FAFF}\u2600-\u27BF\u2460-\u2473]/gu;
const AI_SPECIAL_PUNCT_RE = /[「」『』‘’“”—–•▪▸▶■◆◇·ㆍ]/g;
const EN_PAREN_RE = /\([A-Za-z][A-Za-z0-9\s\-&/]{2,}\)/g;
const LONG_PAREN_RE = /\([^)]{12,}\)/g;
const HANGUL_WORD_RE = /[가-힣]{2,}/g;
const JAMO_RE = /[ㅋㅎㅠㅜㄷㅇ]{2,}/g;
const TIME_OR_URL_COLON_RE = /(?:https?:|\d{1,2}:\d{2})/g;
const NUM_TILDE_RE = /[\d월일시분원%]\s*~\s*[\d월일시분원%]/g;
const ELLIPSIS_RE = /\.{2,}|…/g;

const ENDING_REGEXES = {
  formal: /[가-힣]+(?:습니다|ㅂ니다|입니다)[.!?]?$/,
  yeyo: /[가-힣]+(?:예요|이에요|거예요)[.!?]?$/,
  colloquial: /[가-힣]+(?:거든요|잖아요|죠|네요|더라고요|더라구요|던데요|는데요|랍니다|나요|까요)[.!?]?$/,
  haeyo: /[가-힣]+(?:해요|어요|아요|워요|여요|돼요|려요|세요|져요|쳐요|봐요|줘요)[.!?]?$/,
  plain: /[가-힣]+(?:한다|이다|된다|있다|없다|했다|됐다|왔다|갔다|본다)[.!?]?$/,
};

const GRAMMAR_TAIL_CHARS = new Set("다요죠까네며면고서나니지은는을를에의로와과도만께쯤든듯".split(""));
const SENT_END_CHARS = new Set(["다", "요", "죠", "까", "네"]);

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

function countSubstr(text, sub) {
  if (!sub) return 0;
  let count = 0;
  let pos = 0;
  while (true) {
    const idx = text.indexOf(sub, pos);
    if (idx === -1) break;
    count += 1;
    pos = idx + sub.length;
  }
  return count;
}

function countPatterns(text, patterns) {
  let total = 0;
  for (let i = 0; i < patterns.length; i++) {
    total += countSubstr(text, patterns[i]);
  }
  return total;
}

function countRegex(text, re) {
  const m = text.match(re);
  return m ? m.length : 0;
}

function normalizeForStyle(text) {
  let s = text.replace(EMOJI_RE, " ");
  s = s.replace(AI_SPECIAL_PUNCT_RE, " ");
  s = s.replace(/\.{2,}|…+/g, ".");
  s = s.replace(/!+/g, ".");
  s = s.replace(/~+/g, " ");
  s = s.replace(/:/g, " ");
  s = s.replace(/\s+/g, " ").trim();
  return s;
}

function splitSentences(normText) {
  const parts = normText.split(/(?<=[.?])\s+/);
  const out = [];
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i].trim();
    if (p.length >= 6) out.push(p);
  }
  return out;
}

function classifyEnding(sent) {
  const s = sent.trim();
  const order = ["formal", "yeyo", "colloquial", "haeyo", "plain"];
  for (let i = 0; i < order.length; i++) {
    if (ENDING_REGEXES[order[i]].test(s)) return order[i];
  }
  return "other";
}

function extractStyleDense(rawText, spec) {
  const norm = normalizeForStyle(rawText);
  const nChars = Math.max(norm.length, 1);
  const per100 = 100.0 / nChars;

  const sents = splitSentences(norm);
  const nSents = Math.max(sents.length, 1);

  const endLabels = sents.map(classifyEnding);
  const endCounts = { formal: 0, haeyo: 0, yeyo: 0, colloquial: 0, plain: 0, other: 0 };
  for (let i = 0; i < endLabels.length; i++) {
    endCounts[endLabels[i]] = (endCounts[endLabels[i]] || 0) + 1;
  }

  const formalRatio = endCounts.formal / nSents;
  const haeyoRatio = endCounts.haeyo / nSents;
  const yeyoRatio = endCounts.yeyo / nSents;
  const colloqRatio = endCounts.colloquial / nSents;
  const plainRatio = endCounts.plain / nSents;
  const dominantRatio = Math.max(formalRatio, haeyoRatio + yeyoRatio, plainRatio);

  let entropy = 0.5;
  let maxRunRatio = 0.0;
  if (sents.length >= 2) {
    entropy = 0.0;
    for (const k of Object.keys(endCounts)) {
      const p = endCounts[k] / nSents;
      if (p > 0) entropy -= p * Math.log2(p);
    }
    entropy /= Math.log2(6.0);

    let maxRun = 1;
    let curRun = 1;
    for (let i = 1; i < endLabels.length; i++) {
      if (endLabels[i] === endLabels[i - 1] && endLabels[i] !== "other") {
        curRun += 1;
        if (curRun > maxRun) maxRun = curRun;
      } else {
        curRun = 1;
      }
    }
    maxRunRatio = maxRun / nSents;
  }

  const sentLens = sents.map((s) => s.length);
  const avgSl = sentLens.reduce((a, b) => a + b, 0) / nSents;
  let stdSl = 0.0;
  if (sentLens.length >= 2) {
    let varSum = 0.0;
    for (let i = 0; i < sentLens.length; i++) {
      const d = sentLens[i] - avgSl;
      varSum += d * d;
    }
    stdSl = Math.sqrt(varSum / sentLens.length);
  }

  let longCnt = 0;
  let shortCnt = 0;
  let qCnt = 0;
  for (let i = 0; i < sents.length; i++) {
    if (sentLens[i] >= 65) longCnt += 1;
    if (sentLens[i] >= 10 && sentLens[i] <= 35) shortCnt += 1;
    if (sents[i].endsWith("?")) qCnt += 1;
  }
  const longRatio = longCnt / nSents;
  const shortStaccato = sents.length >= 3 ? shortCnt / nSents : 0.0;
  const qRatio = qCnt / nSents;

  const words = norm.match(HANGUL_WORD_RE) || [];
  const nWords = Math.max(words.length, 1);
  let totalWordLen = 0;
  const uniqWords = new Set();
  for (let i = 0; i < words.length; i++) {
    totalWordLen += words[i].length;
    uniqWords.add(words[i]);
  }
  const avgEojeol = totalWordLen / nWords;
  const ttr = uniqWords.size / nWords;

  let digits = 0;
  for (let i = 0; i < norm.length; i++) {
    const c = norm.charCodeAt(i);
    if (c >= 48 && c <= 57) digits += 1;
  }
  const digitRatio = digits / nChars;

  const enParenCnt = countRegex(norm, EN_PAREN_RE) + 0.5 * countRegex(norm, LONG_PAREN_RE);
  const jamoCnt = countRegex(norm, JAMO_RE);

  return [
    dominantRatio,
    yeyoRatio,
    Math.log1p(countPatterns(norm, spec.ai_geosieyo_patterns) * per100),
    colloqRatio,
    entropy,
    maxRunRatio,
    Math.log1p(countPatterns(norm, spec.ai_contrast_patterns) * per100),
    Math.log1p(countPatterns(norm, spec.ai_elevated_patterns) * per100),
    Math.log1p(countPatterns(norm, spec.ai_meta_patterns) * per100),
    Math.log1p(enParenCnt * per100),
    Math.min(avgSl / 100.0, 1.5),
    Math.min(stdSl / 50.0, 1.5),
    longRatio,
    shortStaccato,
    Math.log1p(countSubstr(norm, ",") * per100),
    Math.log1p(countPatterns(norm, spec.connective_patterns) * per100),
    Math.log1p(countPatterns(norm, spec.hanja_suffix_patterns) * per100),
    Math.min(avgEojeol / 6.0, 1.5),
    qRatio,
    Math.log1p(countPatterns(norm, spec.human_exp_patterns) * per100),
    Math.log1p(countPatterns(norm, spec.human_first_person_patterns) * per100),
    Math.log1p(countPatterns(norm, spec.human_colloquial_patterns) * per100),
    Math.log1p(jamoCnt * per100),
    Math.log1p(countPatterns(norm, spec.human_informal_patterns) * per100),
    digitRatio,
    ttr,
  ];
}

function extractStyleSuffixTokens(rawText) {
  const norm = normalizeForStyle(rawText);
  const tokens = [];
  const words = norm.match(HANGUL_WORD_RE) || [];
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (w.length >= 4 && GRAMMAR_TAIL_CHARS.has(w[w.length - 1])) {
      tokens.push("s2:" + w.slice(-2));
      tokens.push("s3:" + w.slice(-3));
    }
  }
  const sents = splitSentences(norm);
  for (let i = 0; i < sents.length; i++) {
    const hw = sents[i].match(HANGUL_WORD_RE);
    if (hw && hw.length > 0) {
      const last = hw[hw.length - 1];
      if (last.length >= 3 && SENT_END_CHARS.has(last[last.length - 1])) {
        tokens.push("e2:" + last.slice(-2));
        tokens.push("e3:" + last.slice(-3));
      }
    }
  }
  return tokens;
}

function codepointLength(str) {
  return Array.from(str).length;
}

function extractPunctFeatures(rawText) {
  const nChars = Math.max(codepointLength(rawText), 1);
  const per100 = 100.0 / nChars;

  const emdash = countSubstr(rawText, "—") + countSubstr(rawText, "–");
  const middot = countSubstr(rawText, "·") + countSubstr(rawText, "ㆍ");
  const corner =
    countSubstr(rawText, "「") +
    countSubstr(rawText, "」") +
    countSubstr(rawText, "『") +
    countSubstr(rawText, "』");
  const curly =
    countSubstr(rawText, "‘") +
    countSubstr(rawText, "’") +
    countSubstr(rawText, "“") +
    countSubstr(rawText, "”");

  const bulletChars = ["•", "▪", "▸", "▶", "■", "◆", "◇"];
  let bullet = 0;
  for (let i = 0; i < bulletChars.length; i++) {
    bullet += countSubstr(rawText, bulletChars[i]);
  }

  const cleanedColon = rawText.replace(TIME_OR_URL_COLON_RE, "");
  const colonStruct = countSubstr(cleanedColon, ":");

  const ellipsis = countRegex(rawText, ELLIPSIS_RE);
  const exclam = countSubstr(rawText, "!");

  const cleanedTilde = rawText.replace(NUM_TILDE_RE, "");
  const tildeStyle = countSubstr(cleanedTilde, "~");

  return [
    Math.log1p(emdash * per100),
    Math.log1p(middot * per100),
    Math.log1p(corner * per100),
    Math.log1p(curly * per100),
    Math.log1p(bullet * per100),
    Math.log1p(colonStruct * per100),
    Math.log1p(ellipsis * per100),
    Math.log1p(exclam * per100),
    Math.log1p(tildeStyle * per100),
  ];
}

function extractEmojiFeatures(rawText, spec) {
  const nChars = Math.max(codepointLength(rawText), 1);
  const per100 = 100.0 / nChars;

  const structSet = spec.ai_structured_emojis;
  let structCnt = 0;
  for (let i = 0; i < structSet.length; i++) {
    structCnt += countSubstr(rawText, structSet[i]);
  }

  const head = Array.from(rawText.trimStart()).slice(0, 4).join("");
  let structLead = 0.0;
  for (let i = 0; i < structSet.length; i++) {
    if (head.includes(structSet[i])) {
      structLead = 1.0;
      break;
    }
  }

  const allEmojis = countRegex(rawText, EMOJI_RE);
  const totalCnt = Math.max(allEmojis, structCnt);
  const casualCnt = Math.max(totalCnt - structCnt, 0);

  return [
    structLead,
    Math.log1p(structCnt * per100),
    Math.log1p(casualCnt * per100),
    Math.log1p(totalCnt * per100),
  ];
}

function createSlopScorer(weights) {
  const vocabMap = new Map();
  if (weights.suffix_vocab) {
    for (let i = 0; i < weights.suffix_vocab.length; i++) {
      vocabMap.set(weights.suffix_vocab[i], i);
    }
  }

  function scoreParagraph(text, opts = {}) {
    const wStyle = opts.w_style ?? weights.defaults.w_style ?? 1.0;
    const wPunct = opts.w_punct ?? weights.defaults.w_punct ?? 1.0;
    const wEmoji = opts.w_emoji ?? weights.defaults.w_emoji ?? 1.0;

    // 1. Style dense
    const denseRaw = extractStyleDense(text, weights.spec);
    let logitStyle = weights.style_b;
    for (let i = 0; i < denseRaw.length; i++) {
      const z = (denseRaw[i] - weights.dense_mean[i]) / weights.dense_std[i];
      logitStyle += z * weights.style_dense_w[i];
    }

    // 2. Style suffix n-grams (optional)
    if (vocabMap.size > 0 && weights.style_suffix_w.length > 0) {
      const toks = extractStyleSuffixTokens(text);
      const counts = new Map();
      for (let i = 0; i < toks.length; i++) {
        const idx = vocabMap.get(toks[i]);
        if (idx !== undefined) {
          counts.set(idx, (counts.get(idx) || 0) + 1);
        }
      }
      if (counts.size > 0) {
        let normSq = 0.0;
        const tfidf = new Map();
        for (const [idx, cnt] of counts.entries()) {
          const v = (1.0 + Math.log(cnt)) * weights.suffix_idf[idx];
          tfidf.set(idx, v);
          normSq += v * v;
        }
        const invNorm = normSq > 0 ? 1.0 / Math.sqrt(normSq) : 0.0;
        for (const [idx, v] of tfidf.entries()) {
          logitStyle += v * invNorm * weights.style_suffix_w[idx];
        }
      }
    }

    // 3. Punct channel (bias = 0)
    const xPunct = extractPunctFeatures(text);
    let logitPunct = 0.0;
    for (let i = 0; i < xPunct.length; i++) {
      logitPunct += xPunct[i] * weights.punct_w[i];
    }

    // 4. Emoji channel (bias = 0)
    const xEmoji = extractEmojiFeatures(text, weights.spec);
    let logitEmoji = 0.0;
    for (let i = 0; i < xEmoji.length; i++) {
      logitEmoji += xEmoji[i] * weights.emoji_w[i];
    }

    const logitTotal = wStyle * logitStyle + wPunct * logitPunct + wEmoji * logitEmoji;
    return {
      score: sigmoid(logitTotal),
      style_score: sigmoid(logitStyle),
      logit_total: logitTotal,
      logit_style: logitStyle,
      logit_punct: logitPunct,
      logit_emoji: logitEmoji,
    };
  }

  return { scoreParagraph };
}


  const scorer = createSlopScorer(MODEL_WEIGHTS);

  const STORAGE_KEY = "ksk_settings_v2";
  const DEFAULT_SETTINGS = {
    enabled: true,
    w_style: MODEL_WEIGHTS.defaults.w_style,
    w_punct: MODEL_WEIGHTS.defaults.w_punct,
    w_emoji: MODEL_WEIGHTS.defaults.w_emoji,
    threshold_warn: MODEL_WEIGHTS.defaults.threshold_warn,
    threshold_block: MODEL_WEIGHTS.defaults.threshold_block,
    min_chars: 50,
    disabled_hosts: [],
  };

  function loadSettings() {
    try {
      const raw =
        typeof GM_getValue === "function"
          ? GM_getValue(STORAGE_KEY, null)
          : localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed.disabled_hosts)) parsed.disabled_hosts = [];
        return Object.assign({}, DEFAULT_SETTINGS, parsed);
      }
    } catch (_) {}
    return Object.assign({}, DEFAULT_SETTINGS);
  }

  function saveSettings(cfg) {
    const raw = JSON.stringify(cfg);
    try {
      if (typeof GM_setValue === "function") GM_setValue(STORAGE_KEY, raw);
      else localStorage.setItem(STORAGE_KEY, raw);
    } catch (_) {}
  }

  let settings = loadSettings();
  const currentHost = (window.location.hostname || "").toLowerCase();
  let isRendering = false;
  let lastValidGroups = [];

  function deriveSourceId(loc) {
    const host = (loc.hostname || "unknown").toLowerCase().replace(/^www\./, "");
    const parts = (loc.pathname || "/").split("/").filter(Boolean);
    // @author 패턴 (wikidocs.net/blog/@openwiki/..., velog.io/@user/..., brunch.co.kr/@user/...)
    for (let i = 0; i < parts.length; i++) {
      if (parts[i].startsWith("@")) {
        return `${host}/${decodeURIComponent(parts[i])}`;
      }
    }
    // 네이버 블로그: blog.naver.com/<blogId>/... 또는 PostView.naver?blogId=...
    if (host.endsWith("blog.naver.com")) {
      const sp = new URLSearchParams(loc.search || "");
      const qBlogId = sp.get("blogId");
      if (qBlogId) return qBlogId;
      if (parts.length > 0 && parts[0] !== "PostView.naver" && parts[0] !== "PostView.nhn") {
        return parts[0];
      }
    }
    return host;
  }

  function simpleHash(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return (h >>> 0).toString(36);
  }

  function buildCapturedJsonl(label) {
    const loc = window.location;
    const blogId = deriveSourceId(loc);
    const url = loc.href;
    const logNo = simpleHash(loc.origin + loc.pathname + loc.search);
    const title = (document.title || "").trim();
    const nowIso = new Date().toISOString();
    const groups = lastValidGroups.length > 0 ? lastValidGroups : collectParagraphGroups();

    const lines = [];
    const seen = new Set();
    for (let i = 0; i < groups.length; i++) {
      const text = (groups[i].text || "").trim();
      if (text.length < settings.min_chars || seen.has(text)) continue;
      const noSpace = text.replace(/\s+/g, "");
      const hangul = (noSpace.match(/[가-힣]/g) || []).length;
      if (hangul / Math.max(noSpace.length, 1) < 0.4) continue;
      seen.add(text);
      lines.push(
        JSON.stringify({
          platform: "web_capture",
          blog_id: blogId,
          label: label,
          category: "user_captured",
          log_no: logNo,
          title: title,
          url: url,
          pub_date: nowIso,
          para_idx: lines.length,
          text: text,
        })
      );
    }
    return { count: lines.length, blogId, jsonl: lines.join("\n") + (lines.length ? "\n" : "") };
  }

  async function copyToClipboard(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_) {}
    }
    if (typeof GM_setClipboard === "function") {
      try {
        GM_setClipboard(text, "text/plain");
        return true;
      } catch (_) {
        try {
          GM_setClipboard(text);
          return true;
        } catch (_) {}
      }
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_) {}
    ta.remove();
    return ok;
  }

  function downloadJsonl(filename, text) {
    const blob = new Blob([text], { type: "application/x-ndjson;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function isHostDisabled() {
    return Array.isArray(settings.disabled_hosts) && settings.disabled_hosts.includes(currentHost);
  }

  function setHostDisabled(disabled) {
    const set = new Set(settings.disabled_hosts || []);
    if (disabled) set.add(currentHost);
    else set.delete(currentHost);
    settings.disabled_hosts = Array.from(set);
    saveSettings(settings);
  }

  function injectStyles() {
    if (document.getElementById("ksk-style")) return;
    const style = document.createElement("style");
    style.id = "ksk-style";
    style.textContent = `
      .ksk-wrap { position: relative; transition: opacity 0.15s ease; }
      .ksk-warn { border-left: 3px solid #f59e0b !important; padding-left: 8px !important; }
      .ksk-badge {
        display: inline-block;
        margin: 0 0 4px 0;
        padding: 2px 7px;
        border-radius: 999px;
        font-size: 11px !important;
        line-height: 1.4 !important;
        font-weight: 500 !important;
        font-family: -apple-system, BlinkMacSystemFont, sans-serif !important;
        cursor: pointer;
        z-index: 9999;
      }
      .ksk-badge-warn { background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; }
      .ksk-badge-block { background: #fee2e2; color: #991b1b; border: 1px solid #ef4444; }
      #ksk-panel {
        position: fixed;
        right: 14px;
        bottom: 14px;
        z-index: 2147483647;
        background: rgba(17, 24, 39, 0.94);
        color: #f9fafb;
        border-radius: 10px;
        padding: 10px 12px;
        width: 256px;
        font-size: 12px;
        font-family: -apple-system, BlinkMacSystemFont, sans-serif;
        box-shadow: 0 8px 24px rgba(0,0,0,0.3);
      }
      #ksk-panel.hidden { display: none; }
      #ksk-panel.collapsed { width: auto; padding: 6px 10px; }
      #ksk-panel .ksk-hdr { display: flex; justify-content: space-between; align-items: center; cursor: pointer; font-weight: 700; gap: 8px; }
      #ksk-panel .ksk-body { margin-top: 8px; display: flex; flex-direction: column; gap: 6px; }
      #ksk-panel.collapsed .ksk-body { display: none; }
      #ksk-panel label { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: #d1d5db; }
      #ksk-panel input[type="range"] { width: 100%; accent-color: #ef4444; }
      #ksk-panel .ksk-sep { border-top: 1px solid rgba(255,255,255,0.12); margin: 4px 0 2px; padding-top: 6px; }
      #ksk-panel .ksk-btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-top: 4px; }
      #ksk-panel button.ksk-btn {
        border: 1px solid rgba(255,255,255,0.16);
        border-radius: 6px;
        padding: 4px 6px;
        font-size: 11px;
        cursor: pointer;
        color: #f9fafb;
        background: rgba(255,255,255,0.08);
      }
      #ksk-panel button.ksk-btn:hover { background: rgba(255,255,255,0.16); }
      #ksk-panel button.ksk-btn-ai { border-color: rgba(239,68,68,0.55); background: rgba(239,68,68,0.2); }
      #ksk-panel button.ksk-btn-human { border-color: rgba(34,197,94,0.55); background: rgba(34,197,94,0.2); }
      #ksk-panel .ksk-cap-msg { font-size: 10px; color: #93c5fd; min-height: 14px; margin-top: 2px; }
    `;
    (document.head || document.documentElement).appendChild(style);
  }

  const SKIP_ANCESTOR_SELECTOR = [
    "nav",
    "header",
    "footer",
    "aside",
    "script",
    "style",
    "noscript",
    "pre",
    "code",
    "textarea",
    "input",
    "select",
    "button",
    "form",
    "svg",
    "table",
    "[contenteditable='true']",
    "[contenteditable='']",
    "[role='navigation']",
    "[role='banner']",
    "[role='dialog']",
    "#ksk-panel",
  ].join(",");

  const BLOCK_CHILD_SELECTOR =
    "p,div,article,section,ul,ol,li,table,blockquote,h1,h2,h3,h4,h5,h6,pre,form";

  function isVisibleElement(el) {
    if (!el || !el.isConnected) return false;
    if (el.getClientRects().length === 0) return false;
    return true;
  }

  /**
   * 1) 네이버 블로그(SE3)는 빈 줄 기준으로 연속된 .se-text-paragraph 를 논리 문단으로 병합
   * 2) 그 외 모든 웹사이트는 UI 크롬/코드/입력창을 제외한 p, li, blockquote, dd 및 리프 div 를 수집
   */
  function collectParagraphGroups() {
    const groups = [];
    const seModules = document.querySelectorAll(".se-module-text");
    if (seModules.length > 0) {
      seModules.forEach((mod) => {
        if (mod.closest(".se-title-text")) return;
        const ps = mod.querySelectorAll("p.se-text-paragraph");
        let bufNodes = [];
        let bufText = [];
        ps.forEach((p) => {
          const t = (p.innerText || "").replace(/\u200b/g, "").trim();
          if (!t) {
            if (bufNodes.length > 0) {
              groups.push({ nodes: bufNodes, text: bufText.join(" ") });
              bufNodes = [];
              bufText = [];
            }
          } else {
            bufNodes.push(p);
            bufText.push(t);
          }
        });
        if (bufNodes.length > 0) {
          groups.push({ nodes: bufNodes, text: bufText.join(" ") });
        }
      });
      return groups;
    }

    const candidates = document.querySelectorAll("p, li, blockquote, dd, div");
    const picked = new Set();

    for (let i = 0; i < candidates.length; i++) {
      const el = candidates[i];
      if (!el.parentNode) continue;
      if (el.classList.contains("ksk-badge")) continue;
      if (el.closest(SKIP_ANCESTOR_SELECTOR)) continue;
      if (!isVisibleElement(el)) continue;

      const tag = el.tagName;
      // div/li/blockquote 는 내부에 하위 블록 요소가 없는 리프 문단만 대상으로 삼아 레이아웃 전체 블러 방지
      if (tag === "DIV" || tag === "LI" || tag === "BLOCKQUOTE") {
        if (el.querySelector(BLOCK_CHILD_SELECTOR)) continue;
      }

      // 이미 선택된 상위/하위 요소와 중복 방지
      let dup = false;
      let cur = el.parentElement;
      while (cur) {
        if (picked.has(cur)) {
          dup = true;
          break;
        }
        cur = cur.parentElement;
      }
      if (dup) continue;

      const t = (el.innerText || "").replace(/\u200b/g, "").replace(/\s+/g, " ").trim();
      if (t.length < settings.min_chars) continue;
      const noSpace = t.replace(/\s+/g, "");
      const hangul = (noSpace.match(/[가-힣]/g) || []).length;
      if (hangul / Math.max(noSpace.length, 1) < 0.4) continue;

      picked.add(el);
      groups.push({ nodes: [el], text: t });
    }
    return groups;
  }

  function clearAnnotations() {
    document.querySelectorAll(".ksk-badge").forEach((el) => el.remove());
    document.querySelectorAll("[data-ksk-blocked='1']").forEach((el) => {
      el.style.filter = "";
      el.style.opacity = "";
      delete el.dataset.kskBlocked;
    });
    document.querySelectorAll(".ksk-warn, .ksk-block, .ksk-wrap").forEach((el) => {
      el.classList.remove("ksk-warn", "ksk-block", "ksk-wrap");
    });
  }

  function scanAndRender() {
    if (isRendering) return;
    isRendering = true;
    try {
      clearAnnotations();

      if (isExcludedLlmService(window.location)) {
        setPanelVisible(false);
        return;
      }

      const groups = collectParagraphGroups();
      const validGroups = [];
      for (let i = 0; i < groups.length; i++) {
        const grp = groups[i];
        if (grp.text.length < settings.min_chars) continue;
        const noSpace = grp.text.replace(/\s+/g, "");
        const hangul = (noSpace.match(/[가-힣]/g) || []).length;
        if (hangul / Math.max(noSpace.length, 1) < 0.4) continue;
        validGroups.push(grp);
      }

      lastValidGroups = validGroups;

      // 한국어 문단이 없는 일반 영문/웹앱 페이지에서는 패널을 숨겨 방해하지 않음
      if (validGroups.length === 0) {
        setPanelVisible(false);
        return;
      }
      setPanelVisible(true);

      if (!settings.enabled || isHostDisabled()) {
        updateStats(validGroups.length, 0, 0, true);
        return;
      }

      let totalScored = 0;
      let blockedCnt = 0;
      let sumScore = 0;

      validGroups.forEach((grp) => {
        const res = scorer.scoreParagraph(grp.text, settings);
        totalScored += 1;
        sumScore += res.score;

        const isBlock = res.score >= settings.threshold_block;
        const isWarn = !isBlock && res.score >= settings.threshold_warn;
        if (!isBlock && !isWarn) return;
        if (isBlock) blockedCnt += 1;

        const firstNode = grp.nodes[0];
        if (!firstNode || !firstNode.parentNode) return;

        const badge = document.createElement("div");
        badge.className = "ksk-badge " + (isBlock ? "ksk-badge-block" : "ksk-badge-warn");
        const pct = Math.round(res.score * 100);
        const stP = (res.logit_style * settings.w_style).toFixed(2);
        const puP = (res.logit_punct * settings.w_punct).toFixed(2);
        const emP = (res.logit_emoji * settings.w_emoji).toFixed(2);
        badge.textContent = `${isBlock ? "AI 차단" : "AI 의심"} ${pct}% (문체 ${stP} · 구두점 ${puP} · 이모지 ${emP})${isBlock ? " [클릭해 보기]" : ""}`;

        firstNode.parentNode.insertBefore(badge, firstNode);

        grp.nodes.forEach((n) => {
          n.classList.add("ksk-wrap", isBlock ? "ksk-block" : "ksk-warn");
          if (isBlock) {
            n.style.filter = "blur(5px)";
            n.style.opacity = "0.35";
            n.dataset.kskBlocked = "1";
          }
        });

        if (isBlock) {
          let revealed = false;
          const toggle = () => {
            revealed = !revealed;
            grp.nodes.forEach((n) => {
              n.style.filter = revealed ? "" : "blur(5px)";
              n.style.opacity = revealed ? "" : "0.35";
            });
            badge.textContent = `${revealed ? "AI 원문 표시중" : "AI 차단"} ${pct}% (문체 ${stP} · 구두점 ${puP} · 이모지 ${emP}) [${revealed ? "다시 숨기기" : "클릭해 보기"}]`;
          };
          badge.addEventListener("click", toggle);
        }
      });

      const avg = totalScored > 0 ? Math.round((sumScore / totalScored) * 100) : 0;
      updateStats(totalScored, blockedCnt, avg, false);
    } finally {
      isRendering = false;
    }
  }

  function setPanelVisible(visible) {
    const panel = document.getElementById("ksk-panel");
    if (!panel) return;
    panel.classList.toggle("hidden", !visible);
  }

  function updateStats(total, blocked, avgPct, paused) {
    const el = document.getElementById("ksk-stats");
    if (el) {
      el.textContent = paused
        ? `일시정지 (${total}문단)`
        : `분석 ${total}문단 · 차단 ${blocked} · 평균 ${avgPct}%`;
    }
  }

  function createPanel() {
    if (document.getElementById("ksk-panel")) return;
    if (!document.body) return;
    // 네이버 데스크톱 최상위 프레임(mainFrame 바깥)에는 패널 중복 표시 방지
    if (window.top === window.self && document.getElementById("mainFrame")) return;
    // 일반 광고/소형 iframe 에는 패널 표시 방지 (네이버 mainFrame iframe 만 허용)
    if (window.top !== window.self && !document.querySelector(".se-module-text")) return;

    const panel = document.createElement("div");
    panel.id = "ksk-panel";
    panel.className = "collapsed hidden";
    panel.innerHTML = `
      <div class="ksk-hdr" id="ksk-toggle">
        <span>Korean Slop Killer</span>
        <span id="ksk-stats" style="font-weight:400;color:#9ca3af;">준비중</span>
      </div>
      <div class="ksk-body">
        <label><span>문체 가중치 (w_style)</span><span id="v-style">${settings.w_style.toFixed(2)}</span></label>
        <input id="r-style" type="range" min="0" max="2" step="0.05" value="${settings.w_style}" />

        <label><span>구두점 가중치 (w_punct)</span><span id="v-punct">${settings.w_punct.toFixed(2)}</span></label>
        <input id="r-punct" type="range" min="0" max="2.5" step="0.05" value="${settings.w_punct}" />

        <label><span>이모지 가중치 (w_emoji)</span><span id="v-emoji">${settings.w_emoji.toFixed(2)}</span></label>
        <input id="r-emoji" type="range" min="0" max="2.5" step="0.05" value="${settings.w_emoji}" />

        <label><span>차단 임계값 (block)</span><span id="v-block">${Math.round(settings.threshold_block * 100)}%</span></label>
        <input id="r-block" type="range" min="0.4" max="0.95" step="0.01" value="${settings.threshold_block}" />

        <label style="margin-top:2px;">
          <span>전체 감지기 활성화</span>
          <input id="c-enabled" type="checkbox" ${settings.enabled ? "checked" : ""} />
        </label>
        <label>
          <span>이 사이트 제외 (${currentHost})</span>
          <input id="c-site-off" type="checkbox" ${isHostDisabled() ? "checked" : ""} />
        </label>

        <div class="ksk-sep">
          <div style="font-size:11px;color:#9ca3af;">현재 페이지 학습 데이터 수집</div>
          <div class="ksk-btn-row">
            <button type="button" class="ksk-btn ksk-btn-ai" id="b-copy-ai">AI로 복사</button>
            <button type="button" class="ksk-btn ksk-btn-human" id="b-copy-hu">사람으로 복사</button>
          </div>
          <div class="ksk-btn-row">
            <button type="button" class="ksk-btn ksk-btn-ai" id="b-dl-ai">AI .jsonl 저장</button>
            <button type="button" class="ksk-btn ksk-btn-human" id="b-dl-hu">사람 .jsonl 저장</button>
          </div>
          <div class="ksk-cap-msg" id="ksk-cap-msg"></div>
        </div>
      </div>
    `;
    document.body.appendChild(panel);

    const setCapMsg = (msg) => {
      const el = panel.querySelector("#ksk-cap-msg");
      if (el) el.textContent = msg;
    };

    const handleCopy = async (label) => {
      const cap = buildCapturedJsonl(label);
      if (cap.count === 0) {
        setCapMsg("추출할 한국어 문단이 없습니다.");
        return;
      }
      const ok = await copyToClipboard(cap.jsonl);
      const tag = label === 1 ? "AI" : "사람";
      setCapMsg(ok ? `복사됨! ${tag} ${cap.count}문단 (${cap.blogId})` : "클립보드 복사 실패 (.jsonl 저장 이용)");
    };

    const handleDownload = (label) => {
      const cap = buildCapturedJsonl(label);
      if (cap.count === 0) {
        setCapMsg("추출할 한국어 문단이 없습니다.");
        return;
      }
      const tag = label === 1 ? "ai" : "human";
      const safeId = cap.blogId.replace(/[^a-zA-Z0-9._-]+/g, "_");
      const fname = `ksk_${tag}_${safeId}_${Date.now()}.jsonl`;
      downloadJsonl(fname, cap.jsonl);
      setCapMsg(`저장됨! ${tag.toUpperCase()} ${cap.count}문단 (${fname})`);
    };

    panel.querySelector("#b-copy-ai").addEventListener("click", () => handleCopy(1));
    panel.querySelector("#b-copy-hu").addEventListener("click", () => handleCopy(0));
    panel.querySelector("#b-dl-ai").addEventListener("click", () => handleDownload(1));
    panel.querySelector("#b-dl-hu").addEventListener("click", () => handleDownload(0));

    panel.querySelector("#ksk-toggle").addEventListener("click", () => {
      panel.classList.toggle("collapsed");
    });

    const bindSlider = (id, key, valId, fmt) => {
      const inp = panel.querySelector(id);
      inp.addEventListener("input", () => {
        settings[key] = parseFloat(inp.value);
        panel.querySelector(valId).textContent = fmt(settings[key]);
        saveSettings(settings);
        scanAndRender();
      });
    };

    bindSlider("#r-style", "w_style", "#v-style", (v) => v.toFixed(2));
    bindSlider("#r-punct", "w_punct", "#v-punct", (v) => v.toFixed(2));
    bindSlider("#r-emoji", "w_emoji", "#v-emoji", (v) => v.toFixed(2));
    bindSlider("#r-block", "threshold_block", "#v-block", (v) => `${Math.round(v * 100)}%`);

    panel.querySelector("#c-enabled").addEventListener("change", (e) => {
      settings.enabled = e.target.checked;
      saveSettings(settings);
      scanAndRender();
    });

    panel.querySelector("#c-site-off").addEventListener("change", (e) => {
      setHostDisabled(e.target.checked);
      scanAndRender();
    });
  }

  function isOwnMutation(mutations) {
    for (let i = 0; i < mutations.length; i++) {
      const m = mutations[i];
      if (m.target && m.target.closest && m.target.closest("#ksk-panel")) continue;
      const nodes = [...m.addedNodes, ...m.removedNodes];
      const hasExternal = nodes.some((n) => {
        if (n.nodeType !== 1) return true;
        if (n.id === "ksk-panel" || n.id === "ksk-style") return false;
        if (n.classList && n.classList.contains("ksk-badge")) return false;
        return true;
      });
      if (hasExternal) return false;
    }
    return true;
  }

  injectStyles();
  createPanel();
  scanAndRender();

  // 동적 로딩 페이지(SPA/무한스크롤) 대응 — 자체 DOM 변경은 무시
  let timer = null;
  const observer = new MutationObserver((mutations) => {
    if (isRendering || isOwnMutation(mutations)) return;
    if (timer) clearTimeout(timer);
    timer = setTimeout(scanAndRender, 700);
  });
  if (document.body) {
    observer.observe(document.body, { childList: true, subtree: true });
  }
})();
