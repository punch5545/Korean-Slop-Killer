"""네이버 블로그 RSS + 모바일 HTML 논리 문단 수집기."""

from __future__ import annotations

import concurrent.futures
import html
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

USER_AGENT = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
)

SE_MODULE_TEXT_RE = re.compile(
    r'<div[^>]*class="[^"]*se-module-text[^"]*"[^>]*>(.*?)</div>', re.S
)
SE_PARA_RE = re.compile(
    r'<p[^>]*class="[^"]*se-text-paragraph[^"]*"[^>]*>(.*?)</p>', re.S
)
TAG_RE = re.compile(r"<[^>]+>")
HANGUL_RE = re.compile(r"[가-힣]")
URL_RE = re.compile(r"https?://\S+")


def fetch_text(url: str, timeout: int = 12) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def clean_line(raw_html: str) -> str:
    text = TAG_RE.sub("", raw_html)
    text = html.unescape(text)
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text


def extract_logical_paragraphs(mobile_html: str) -> list[str]:
    """네이버 스마트에디터(SE3) 모바일 HTML에서 빈 줄 기준으로 논리 문단을 병합한다."""
    modules = SE_MODULE_TEXT_RE.findall(mobile_html)
    paragraphs: list[str] = []

    for mod in modules:
        # 제목 모듈은 제외하기 위해 se-title-text가 섞여 있으면 건너뜀
        if "se-title-text" in mod:
            continue
        p_blocks = SE_PARA_RE.findall(mod)
        buf: list[str] = []
        for raw_p in p_blocks:
            line = clean_line(raw_p)
            if not line:
                if buf:
                    paragraphs.append(" ".join(buf))
                    buf = []
            else:
                buf.append(line)
        if buf:
            paragraphs.append(" ".join(buf))

    return paragraphs


def is_valid_prose_paragraph(text: str, min_chars: int = 50, min_hangul_ratio: float = 0.45) -> bool:
    """URL, 단순 표/시세 나열, 너무 짧은 소제목/캡션을 걸러낸다."""
    stripped = URL_RE.sub("", text).strip()
    if len(stripped) < min_chars:
        return False
    # 공백 제외 글자 대비 한글 비율
    no_space = re.sub(r"\s+", "", stripped)
    if not no_space:
        return False
    hangul_cnt = len(HANGUL_RE.findall(no_space))
    if hangul_cnt / len(no_space) < min_hangul_ratio:
        return False
    # 해시태그 나열 제외
    if stripped.count("#") >= 4 and stripped.startswith("#"):
        return False
    return True


def fetch_rss_items(blog_id: str, max_posts: int = 20) -> list[dict[str, str]]:
    rss_xml = fetch_text(f"https://rss.blog.naver.com/{blog_id}.xml")
    root = ET.fromstring(rss_xml)
    items: list[dict[str, str]] = []
    for item in root.findall(".//item")[:max_posts]:
        guid = (item.findtext("guid") or "").strip()
        log_no = guid.rstrip("/").split("/")[-1]
        if not log_no.isdigit():
            continue
        items.append(
            {
                "log_no": log_no,
                "title": (item.findtext("title") or "").strip(),
                "pub_date": (item.findtext("pubDate") or "").strip(),
                "url": f"https://m.blog.naver.com/{blog_id}/{log_no}",
            }
        )
    return items


def collect_blog_posts(
    source: dict[str, Any],
    max_posts: int = 20,
    min_chars: int = 50,
    workers: int = 4,
) -> list[dict[str, Any]]:
    blog_id = source["blog_id"]
    rss_items = fetch_rss_items(blog_id, max_posts=max_posts)
    records: list[dict[str, Any]] = []

    def _fetch_one(item: dict[str, str]) -> list[dict[str, Any]]:
        try:
            mhtml = fetch_text(item["url"])
            raw_paras = extract_logical_paragraphs(mhtml)
            out: list[dict[str, Any]] = []
            for idx, para in enumerate(raw_paras):
                if not is_valid_prose_paragraph(para, min_chars=min_chars):
                    continue
                out.append(
                    {
                        "platform": source["platform"],
                        "blog_id": blog_id,
                        "label": int(source["label"]),
                        "category": source.get("category", ""),
                        "log_no": item["log_no"],
                        "title": item["title"],
                        "pub_date": item["pub_date"],
                        "para_idx": idx,
                        "text": para,
                    }
                )
            return out
        except Exception as exc:
            print(f"  [WARN] {blog_id}/{item['log_no']} failed: {exc}")
            return []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_fetch_one, rss_items):
            records.extend(res)

    return records


def collect_all(
    sources_path: Path,
    output_path: Path,
    max_posts_per_blog: int = 20,
    min_chars: int = 50,
) -> list[dict[str, Any]]:
    config = json.loads(sources_path.read_text(encoding="utf-8"))
    all_records: list[dict[str, Any]] = []
    t0 = time.time()

    for src in config["sources"]:
        bid = src["blog_id"]
        label_str = "AI" if src["label"] == 1 else "HUMAN"
        print(f"[collect] {bid} ({label_str}, max_posts={max_posts_per_blog})...")
        recs = collect_blog_posts(src, max_posts=max_posts_per_blog, min_chars=min_chars)
        print(f"  -> {len(recs)} paragraphs collected")
        all_records.extend(recs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[collect] Done: {len(all_records)} total paragraphs saved to {output_path} "
        f"({time.time() - t0:.1f}s)"
    )
    return all_records


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    collect_all(
        sources_path=root / "config" / "sources.json",
        output_path=root / "data" / "raw" / "naver_paragraphs.jsonl",
        max_posts_per_blog=20,
    )
