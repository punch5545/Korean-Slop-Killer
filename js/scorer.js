/**
 * Korean Slop Killer Pure JS 3-Channel Scorer (Zero-dependency, Browser & Node.js compatible)
 *
 * korean_slop_killer/features.py + korean_slop_killer/model.py 와 100% 동일한 수학식/피처 추출을 수행한다.
 */

const EMOJI_RE = /[0-9#*]\ufe0f?\u20e3|[\u{1F300}-\u{1FAFF}\u2600-\u27BF\u2460-\u2473]/gu;
const AI_SPECIAL_PUNCT_RE = /[「」『』‘’“”—–•▪▸▶■◆◇·ㆍ]/g;
const EN_PAREN_RE = /\([A-Za-z][A-Za-z0-9\s\-&/]{2,}\)/g;
const LONG_PAREN_RE = /\([^)]{12,}\)/gu;
const HANGUL_WORD_RE = /[가-힣]{2,}/g;
const JAMO_RE = /[ㅋㅎㅠㅜㄷㅇ]{2,}/g;
const TIME_OR_URL_COLON_RE = /(?:https?:|\d{1,2}:\d{2})/g;
const NUM_TILDE_RE = /[\d월일시분원%]\s*~\s*[\d월일시분원%]/g;
const ELLIPSIS_RE = /\.{2,}|…/g;

const ENDING_REGEXES = {
  formal: /(?:습니다|십시오)[.!?]?$/,
  yeyo: /[가-힣]+(?:예요|이에요|거예요)[.!?]?$/,
  colloquial: /[가-힣]+(?:거든요|잖아요|죠|네요|더라고요|더라구요|던데요|는데요|랍니다|나요|까요)[.!?]?$/,
  haeyo: /[가-힣]+(?:해요|어요|아요|워요|여요|돼요|려요|세요|져요|쳐요|봐요|줘요)[.!?]?$/,
  plain: /(?:[가-힣](?:는다|었다|았다|겠다)|[한이된있없했됐왔갔본]다)[.!?]?$/,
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
  s = s.replace(/[\ufe0e\ufe0f\u200d]/g, "");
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
    if (codepointLength(p) >= 6) out.push(p);
  }
  return out;
}

function classifyEnding(sent) {
  const s = sent.trim().replace(/[.!?]+$/, "");
  // '합니다', '됩니다'의 종성 ㅂ
  if (/[가-힣]니다$/.test(s) && (s.slice(-3).charCodeAt(0) - 0xac00) % 28 === 17) {
    return "formal";
  }
  const order = ["formal", "yeyo", "colloquial", "haeyo", "plain"];
  for (let i = 0; i < order.length; i++) {
    if (ENDING_REGEXES[order[i]].test(s)) return order[i];
  }
  return "other";
}

function extractStyleDense(norm, spec) {
  const nChars = Math.max(codepointLength(norm), 1);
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

  const sentLens = sents.map(codepointLength);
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
    ...(spec.style_rate_groups || []).map((group) =>
      Math.log1p(countPatterns(" " + norm, spec[group + "_patterns"]) * per100)
    ),
  ];
}

function extractStyleSuffixTokens(norm) {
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

// 신경망이 예측하는 다음 토큰의 로그 확률 차이를 초기화할 때 한 번만 계산한다.
function createGrammarLM(lm, spec) {
  const suffixes = new Map();
  const words = new Map();
  spec.lm_suffix_groups.forEach((group, i) => {
    for (const s of group.split(" ")) suffixes.set(s, i + 2);
  });
  spec.lm_words.forEach((word, i) => words.set(word, i + 2 + spec.lm_suffix_groups.length));
  const sizes = [...new Set(Array.from(suffixes.keys(), codepointLength))].sort((a, b) => b - a);
  const vocab = lm.bias[0].length;
  const ratio = new Float64Array(vocab * vocab);
  const row = new Float64Array(vocab);
  for (let label = 0; label < 2; label++) {
    for (let i = 0; i < vocab; i++) {
      const hidden = lm.hidden[label][i];
      row.set(lm.bias[label]);
      for (let h = 0; h < hidden.length; h++) {
        const projection = lm.output[h];
        for (let j = 0; j < vocab; j++) row[j] += hidden[h] * projection[j];
      }
      const max = Math.max(...row);
      let sum = 0;
      for (let j = 0; j < vocab; j++) sum += Math.exp(row[j] - max);
      const logZ = max + Math.log(sum);
      for (let j = 0; j < vocab; j++) ratio[i * vocab + j] += (label ? 1 : -1) * (row[j] - logZ);
    }
  }

  return function adjustStyle(norm, style) {
    let previous = 0;
    let n = 0;
    let evidence = 0;
    for (const match of norm.matchAll(/[가-힣]+/g)) {
      const word = match[0];
      let token = words.get(word);
      if (token === undefined) {
        const length = codepointLength(word);
        for (const size of sizes) {
          if (size > length) continue;
          token = suffixes.get(word.slice(-size));
          if (token !== undefined) break;
        }
      }
      token ??= 1;
      evidence += ratio[previous * vocab + token];
      previous = token;
      n++;
    }
    if (!n) return 0;
    evidence = (evidence + ratio[previous * vocab]) / Math.sqrt(n + 1);
    let confidence = Math.min(1, n / lm.full_context);
    if (!/[가-힣][.?](?: |$)/.test(norm)) confidence *= lm.fragment_weight;
    return (style * lm.style_scale + evidence + lm.offset) * confidence;
  };
}

export function createSlopScorer(weights) {
  let adjustStyle;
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
    const norm = normalizeForStyle(text);
    const denseRaw = extractStyleDense(norm, weights.spec);
    let logitStyle = weights.style_b;
    for (let i = 0; i < denseRaw.length; i++) {
      const z = (denseRaw[i] - weights.dense_mean[i]) / weights.dense_std[i];
      logitStyle += z * weights.style_dense_w[i];
    }

    // 2. Style suffix n-grams (optional)
    if (vocabMap.size > 0 && weights.style_suffix_w.length > 0) {
      const toks = extractStyleSuffixTokens(norm);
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

    if (weights.grammar_lm) {
      adjustStyle ??= createGrammarLM(weights.grammar_lm, weights.spec);
      logitStyle = adjustStyle(norm, logitStyle);
    }

    if (opts.naver_blog) {
      const count = splitSentences(norm).length;
      const combined = logitStyle + 0.5 * Math.tanh((opts.blog_adapter ?? 0) / 2);
      const weight = Math.min(1, Math.max(0, (120 - codepointLength(norm)) / 60));
      logitStyle = count < 2 ? logitStyle + weight * (0.5 * combined - 0.45 - logitStyle)
        : combined + 0.75 + 0.25 * Math.min(count - 2, 2);
    }

    if (!opts.naver_blog && Number.isFinite(opts.exaone)) {
      logitStyle = (logitStyle + opts.exaone) / 2;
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
