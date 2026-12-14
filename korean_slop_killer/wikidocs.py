"""브라우저로 수집한 위키독스 본문을 책과 페이지 단위로 묶는다."""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit


@cache
def _books() -> dict:
    path = Path(__file__).resolve().parents[1] / "config" / "wikidocs.json"
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def page_index() -> dict[str, tuple[str, int | None, bool]]:
    pages = {}
    for book, info in _books().items():
        if not book.isdecimal() or info["label"] not in (0, 1, None):
            raise ValueError(f"위키독스 책 번호 또는 라벨 오류: {book}")
        for split in ("pages", "holdout"):
            for page in info.get(split, []):
                if not page.isdecimal() or page in pages:
                    raise ValueError(f"위키독스 페이지 번호 오류 또는 중복: {page}")
                pages[page] = (book, info["label"], split == "holdout")
    return pages


def normalize_capture(record: dict) -> dict | None:
    """판단을 보류한 책은 기존 라벨과 무관하게 수집과 학습, 평가에서 제외한다."""
    url = urlsplit(record.get("url") or "")
    wiki_url = url.hostname in ("wikidocs.net", "www.wikidocs.net")
    source = str(record.get("blog_id", ""))
    book_url = re.fullmatch(r"/book/([0-9]+)/?", url.path) if wiki_url else None
    if source.startswith("wikidocs.net/book/"):
        book_id = source.removeprefix("wikidocs.net/book/").rstrip("/")
    elif book_url:
        book_id = book_url[1]
    elif wiki_url or record.get("platform") == "wikidocs":
        book_id = str(record.get("book_id", ""))
    else:
        return record
    if book_id in _books() and _books()[book_id]["label"] is None:
        return None
    if not wiki_url:
        return record
    match = re.fullmatch(r"/([0-9]+)/?", url.path)
    if not match or match[1] not in page_index():
        return record
    page = match[1]
    book, label, holdout = page_index()[page]
    if label is None:
        return None
    if record.get("label", label) != label or str(record.get("book_id", book)) != book:
        raise ValueError(f"위키독스 {page}의 책 번호 또는 라벨이 config/wikidocs.json과 다릅니다.")
    return {
        **record, "platform": "wikidocs", "blog_id": f"wikidocs.net/book/{book}",
        "book_id": book, "label": label, "log_no": page, "wikidocs_holdout": holdout,
    }
