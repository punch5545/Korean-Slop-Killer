"""학습된 3-채널 모델을 Pure JS 가중치 JSON과 유저스크립트(.user.js)로 익스포트한다."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from korean_slop_killer.evaluate import load_all_records, load_records
from korean_slop_killer.model import ThreeChannelSlopModel
from korean_slop_killer.rewrite import REWRITE_SPEC

USERSCRIPT_TEMPLATE = r"""// ==UserScript==
// @name         Korean Slop Killer - 한국어 AI 말투 감지기 (v0.3)
// @namespace    https://github.com/punch5545/Korean-Slop-Killer
// @version      0.7.0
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
// @grant        GM_xmlhttpRequest
// @connect      127.0.0.1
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

  const MODEL_WEIGHTS = __MODEL_WEIGHTS_JSON__;

  __SCORER_BODY__

  const scorer = createSlopScorer(MODEL_WEIGHTS);
  const rewriteSpec = __REWRITE_SPEC__;
  const protectedSpan = new RegExp(rewriteSpec.protected, "gu");
  const phraseRules = rewriteSpec.rules.map(([pattern, replacement]) => [new RegExp(pattern, "gu"), replacement]);

  function rewriteParagraph(text) {
    if (/[\ue000\ue001\n|]/u.test(text) || text.includes("```")) return text;
    const keep = [];
    let draft = text.replace(protectedSpan, value => "\ue000" + (keep.push(value) - 1) + "\ue001");
    for (const [pattern, replacement] of phraseRules) draft = draft.replace(pattern, replacement);
    draft = draft.replace(/\ue000(\d+)\ue001/gu, (_, index) => keep[Number(index)]);
    return draft.trim() ? draft : text;
  }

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
  const isNaverBlog = /(^|\.)blog\.naver\.com$/.test(currentHost);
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
      if (codepointLength(text) < settings.min_chars || seen.has(text)) continue;
      const noSpace = text.replace(/\s+/g, "");
      const hangul = (noSpace.match(/[가-힣]/g) || []).length;
      if (hangul / Math.max(codepointLength(noSpace), 1) < 0.4) continue;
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
      .ksk-badge:has(details[open]) { border-radius: 8px; max-width: 100%; }
      .ksk-badge details { display: inline-block; margin-left: 8px; vertical-align: top; }
      .ksk-badge details[open] { display: block; margin: 6px 0; }
      .ksk-badge details span { display: block; cursor: text; user-select: text; white-space: pre-wrap;
        overflow-wrap: anywhere; color: #1f2937; font-size: 14px; line-height: 1.65; }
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
      if (codepointLength(t) < settings.min_chars) continue;
      const noSpace = t.replace(/\s+/g, "");
      const hangul = (noSpace.match(/[가-힣]/g) || []).length;
      if (hangul / Math.max(codepointLength(noSpace), 1) < 0.4) continue;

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

  // 동적 페이지가 바뀌어도 본문과 채널 가중치가 같은 노드는 다시 채점하지 않는다.
  // Only the privileged userscript can opt a site in. Never read consent from page storage.
  const localKey = "ksk_exaone:" + location.origin;
  const canConnect = typeof GM_xmlhttpRequest === "function" && typeof GM_getValue === "function";
  let localEnabled = canConnect && GM_getValue(localKey, false) === true;
  let localRows = new WeakMap();
  let scoring = false, rewriting = false, offline = false, connected = false, retryTimer;
  const localAllowed = () => localEnabled && settings.enabled && !isHostDisabled() &&
    !isExcludedLlmService(location) && !!document.getElementById("ksk-local");

  function localStatus() {
    const el = document.getElementById("ksk-local-status");
    if (!el) return;
    el.textContent = !canConnect ? "스크립트 권한 필요" : !localEnabled ? "꺼짐" :
      !localAllowed() ? "중지" : offline ? "연결 실패, 기본 감지 중" :
      scoring ? "문단 검사 중" : rewriting ? "수정안 작성 중" : connected ? "연결됨" : "대기";
  }

  function requestLocal(route, texts) {
    return new Promise((resolve, reject) => {
      GM_xmlhttpRequest({
        method: "POST", url: "http://127.0.0.1:17864/" + route,
        anonymous: true, redirect: "error", timeout: route === "score" ? 90000 : 180000,
        headers: { "Content-Type": "application/json", "X-KSK-Local": "1" },
        data: JSON.stringify({ profile: isNaverBlog ? "exaone-blog" : "exaone", texts }),
        onload(response) {
          try {
            if (response.status !== 200) throw Error();
            resolve(JSON.parse(response.responseText));
          } catch (e) { reject(e); }
        },
        ontimeout: reject, onabort: reject, onerror: reject,
      });
    });
  }

  function localRow(grp) {
    const row = localRows.get(grp.nodes[0]);
    return row && row.text === grp.text ? row : null;
  }

  function pumpLocal() {
    if (!localAllowed() || offline || document.hidden) return;
    const visible = [];
    for (const grp of lastValidGroups) {
      if (codepointLength(grp.text) > 3000 || !grp.nodes[0].isConnected) continue;
      const rect = grp.nodes[0].getBoundingClientRect();
      if (rect.bottom < -200 || rect.top > innerHeight + 300) continue;
      let row = localRow(grp);
      if (!row) {
        row = {text: grp.text};
        localRows.set(grp.nodes[0], row);
      }
      visible.push(row);
    }
    if (!scoring) {
      const batch = visible.filter(r => r.logit === undefined).slice(0, 8);
      if (batch.length) {
        scoring = true;
        const cache = localRows;
        requestLocal("score", batch.map(r => r.text)).then(({logits}) => {
          if (!Array.isArray(logits) || logits.length !== batch.length || !logits.every(Number.isFinite)) throw Error();
          if (cache !== localRows) return;
          connected = true;
          batch.forEach((row, i) => { row.logit = logits[i]; });
        }).catch(() => {
          if (cache !== localRows) return;
          connected = false;
          offline = true;
          localRows = new WeakMap();
          retryTimer = setTimeout(() => { offline = false; pumpLocal(); }, 15000);
        }).finally(() => { scoring = false; scanAndRender(); });
      }
    }
    if (!rewriting) {
      const row = visible.find(r => r.logit !== undefined && r.edit && !r.done);
      if (row) {
        rewriting = true;
        requestLocal("rewrite", [row.text]).then(async ({options, draft}) => {
          if (!Array.isArray(options)) {
            // A previous version of the bridge returns just one draft.
            const variants = [...new Set([draft, rewriteParagraph(row.text)])]
              .filter(t => typeof t === "string" && t.trim() && t !== row.text);
            const {logits} = variants.length ? await requestLocal("score", variants) : {logits: []};
            options = variants.map((text, i) => ({text, logit: logits[i], generated: text === draft}));
          }
          row.options = options.filter(o => typeof o.text === "string" && o.text.trim() &&
            o.text !== row.text && Number.isFinite(o.logit));
        }).catch(() => { row.failed = true; }).finally(() => {
          row.done = true;
          rewriting = false;
          scanAndRender();
        });
      }
    }
    localStatus();
  }

  let scrollTimer;
  window.addEventListener("scroll", () => {
    if (!localEnabled || scrollTimer) return;
    scrollTimer = setTimeout(() => { scrollTimer = null; pumpLocal(); }, 120);
  }, {passive: true, capture: true});
  window.addEventListener("resize", pumpLocal);
  document.addEventListener("visibilitychange", pumpLocal);

  const scoreCache = new WeakMap();
  function scoreGroup(grp) {
    const node = grp.nodes[0];
    const row = localAllowed() && localRow(grp);
    const logit = row ? row.logit : undefined;
    const prev = scoreCache.get(node);
    const { w_style, w_punct, w_emoji } = settings;
    if (prev && prev.logit === logit && prev.text === grp.text && prev.w_style === w_style &&
        prev.w_punct === w_punct && prev.w_emoji === w_emoji) return prev.result;
    const result = scorer.scoreParagraph(grp.text, { ...settings, naver_blog: isNaverBlog, exaone: logit, blog_adapter: logit });
    scoreCache.set(node, { logit, text: grp.text, w_style, w_punct, w_emoji, result });
    return result;
  }

  function checkedEdit(grp, row, assisted, original) {
    const rules = rewriteParagraph(grp.text);
    if (assisted && !row.options) return null;
    const options = assisted ? row.options : [{text: rules}];
    let best = null;
    for (const option of options) {
      if (option.text === grp.text) continue;
      const result = scorer.scoreParagraph(option.text, {...settings, naver_blog: isNaverBlog,
        exaone: option.logit, blog_adapter: option.logit});
      if (result.score >= original || (best && best.score <= result.score)) continue;
      best = { ...option, score: result.score,
        passed: result.score < Math.min(settings.threshold_warn, settings.threshold_block) };
    }
    return best;
  }

  function scanAndRender() {
    if (isRendering) return;
    isRendering = true;
    try {
      clearAnnotations();
      if (!localAllowed()) {
        localRows = new WeakMap();
        offline = connected = false;
        clearTimeout(retryTimer);
      }
      localStatus();

      if (isExcludedLlmService(window.location)) {
        setPanelVisible(false);
        return;
      }

      const groups = collectParagraphGroups();
      const validGroups = [];
      for (let i = 0; i < groups.length; i++) {
        const grp = groups[i];
        if (codepointLength(grp.text) < settings.min_chars) continue;
        const noSpace = grp.text.replace(/\s+/g, "");
        const hangul = (noSpace.match(/[가-힣]/g) || []).length;
        if (hangul / Math.max(codepointLength(noSpace), 1) < 0.4) continue;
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

      const usingLocal = localAllowed();
      let totalScored = 0;
      let blockedCnt = 0;
      let sumScore = 0;

      validGroups.forEach((grp) => {
        const res = scoreGroup(grp);
        totalScored += 1;
        sumScore += res.score;

        const isBlock = res.score >= settings.threshold_block;
        const isWarn = !isBlock && res.score >= settings.threshold_warn;
        const row = usingLocal && localRow(grp);
        const safe = !grp.nodes.some(n => n.querySelector("code, pre, a"));
        if (row) row.edit = safe && (isBlock || isWarn) && codepointLength(grp.text) <= 600;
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
        const caption = document.createElement("span");
        caption.textContent = `${isBlock ? "AI 차단" : "AI 의심"} ${pct}% (문체 ${stP} · 구두점 ${puP} · 이모지 ${emP})${isBlock ? " [클릭해 보기]" : ""}`;
        badge.appendChild(caption);
        const assisted = row && Number.isFinite(row.logit);
        const edit = safe && (!usingLocal || assisted || offline) ? checkedEdit(grp, row, assisted, res.score) : null;
        const draft = edit?.text ?? grp.text;
        if (assisted) {
          const source = document.createElement("strong");
          source.textContent = " EXAONE" + (row.edit && !row.done ? " · 교정 중" :
            row.failed ? " · 교정 실패" : row.done && draft === grp.text ? " · 생성 보류" : "");
          badge.appendChild(source);
        }
        if (draft !== grp.text) {
          const details = document.createElement("details");
          const summary = document.createElement("summary");
          const label = edit.passed ? "재검사 통과" : "점수 하락, 경고 유지";
          const method = edit.generated ? "EXAONE" : "문구 교정";
          summary.textContent = method + " · " + label + " " + res.score.toFixed(3) + " → " + edit.score.toFixed(3);
          summary.title = "원문과 같은 설정으로 전체 문단을 다시 검사했습니다. 사용 전 내용을 대조하십시오.";
          if (assisted) {
            details.open = row.open ?? edit.passed;
            details.addEventListener("toggle", () => { if (details.isConnected) row.open = details.open; });
          }
          const preview = document.createElement("span");
          preview.textContent = draft;
          details.append(summary, preview);
          badge.appendChild(details);
        }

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
          let revealed = !!row?.revealed;
          const display = () => {
            grp.nodes.forEach((n) => {
              n.style.filter = revealed ? "" : "blur(5px)";
              n.style.opacity = revealed ? "" : "0.35";
            });
            caption.textContent = `${revealed ? "AI 원문 표시중" : "AI 차단"} ${pct}% (문체 ${stP} · 구두점 ${puP} · 이모지 ${emP}) [${revealed ? "다시 숨기기" : "클릭해 보기"}]`;
          };
          if (revealed) display();
          badge.addEventListener("click", event => {
            if (event.target.closest("details")) return;
            revealed = !revealed;
            if (row) row.revealed = revealed;
            display();
          });
        }
      });

      const avg = totalScored > 0 ? Math.round((sumScore / totalScored) * 100) : 0;
      updateStats(totalScored, blockedCnt, avg, false);
      pumpLocal();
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
        <label><span>이 사이트에서 로컬 EXAONE 사용</span>
          <input type="checkbox" id="ksk-local" />
        </label>
        <div id="ksk-local-status" style="color:#9ca3af;font-size:11px"></div>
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
    const localBox = panel.querySelector("#ksk-local");
    localBox.checked = localEnabled;
    localBox.disabled = !canConnect;
    localBox.addEventListener("change", event => {
      if (!event.isTrusted) { localBox.checked = localEnabled; return; }
      localEnabled = localBox.checked;
      GM_setValue(localKey, localEnabled);
      scanAndRender();
    });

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
      const el = m.target.nodeType === 1 ? m.target : m.target.parentElement;
      if (el && el.closest("#ksk-panel, .ksk-badge")) continue;
      if (m.type === "characterData") return false;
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
    if (timer !== null || isRendering || isOwnMutation(mutations)) return;
    timer = setTimeout(() => {
      timer = null;
      scanAndRender();
    }, 200);
  });
  if (document.body) {
    observer.observe(document.body, { childList: true, characterData: true, subtree: true });
  }
})();
"""


def export_model_and_userscript(
    data_path: Path,
    weights_out: Path,
    userscript_out: Path,
    scorer_js_path: Path,
    use_suffix_ngrams: bool = False,
) -> dict[str, Any]:
    records = load_all_records(data_path) if data_path.is_dir() else load_records(data_path)
    model = ThreeChannelSlopModel(use_suffix_ngrams=use_suffix_ngrams).fit(records)
    export_dict = model.to_export_dict()

    weights_out.parent.mkdir(parents=True, exist_ok=True)
    weights_json = json.dumps(export_dict, ensure_ascii=False, separators=(",", ":"))
    weights_out.write_text(weights_json + "\n", encoding="utf-8")

    # scorer.js에서 ES module export 문만 제거해 유저스크립트 IIFE 내부에 인라인 삽입
    scorer_src = scorer_js_path.read_text(encoding="utf-8")
    scorer_inline = scorer_src.replace("export function createSlopScorer", "function createSlopScorer")

    template = USERSCRIPT_TEMPLATE.replace("__REWRITE_SPEC__", json.dumps(REWRITE_SPEC, ensure_ascii=False))
    userscript_src = template.replace("__MODEL_WEIGHTS_JSON__", weights_json).replace(
        "__SCORER_BODY__", scorer_inline
    )
    userscript_out.write_text(userscript_src, encoding="utf-8")

    print(
        f"[export] weights={weights_out} ({weights_out.stat().st_size / 1024:.1f} KB), "
        f"userscript={userscript_out} ({userscript_out.stat().st_size / 1024:.1f} KB)"
    )
    return export_dict


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    export_model_and_userscript(
        data_path=root / "data",
        weights_out=root / "js" / "model_weights.json",
        userscript_out=root / "js" / "korean-slop-killer.user.js",
        scorer_js_path=root / "js" / "scorer.js",
        use_suffix_ngrams=False,
    )
