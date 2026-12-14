"""Korean Slop Killer 전체 파이프라인 실행 스크립트 (수집 -> 평가 -> JS 익스포트 -> Parity 검증)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from korean_slop_killer.collector import collect_all
from korean_slop_killer.evaluate import load_all_records, print_report
from korean_slop_killer.export_js import export_model_and_userscript
from korean_slop_killer.model import ThreeChannelSlopModel


def generate_parity_fixture(data_dir: Path, out_path: Path, use_suffix_ngrams: bool) -> None:
    records = load_all_records(data_dir)
    model = ThreeChannelSlopModel(use_suffix_ngrams=use_suffix_ngrams).fit(records)

    # 각 블로그에서 10개씩 샘플링 + 다양한 (w_style, w_punct, w_emoji) 조합 검증
    by_blog: dict[str, list[dict]] = {}
    for r in records:
        by_blog.setdefault(r["blog_id"], []).append(r)

    weight_combos = [
        {"w_style": 1.0, "w_punct": 0.0, "w_emoji": 0.0},
        {"w_style": 1.0, "w_punct": 1.0, "w_emoji": 1.0},
        {"w_style": 1.0, "w_punct": 2.0, "w_emoji": 0.5},
        {"naver_blog": True},
        {"exaone": 1.25, "w_style": 0.7},
        {"naver_blog": True, "blog_adapter": -1.2, "w_punct": 0.0, "w_emoji": 0.0},
    ]

    cases = []
    for bid, recs in sorted(by_blog.items()):
        for r in recs[:10]:
            for opts in weight_combos:
                exp = model.score_paragraph(r["text"], **opts)
                cases.append({"blog_id": bid, "text": r["text"], "opts": opts, "expected": exp})

    out_path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Korean Slop Killer pipeline runner")
    parser.add_argument("--collect", action="store_true", help="네이버 블로그 재수집")
    parser.add_argument("--max-posts", type=int, default=20, help="블로그당 수집 포스트 수")
    parser.add_argument(
        "--with-suffix",
        action="store_true",
        help="어미 suffix n-gram을 JS 익스포트에 포함 (블로그 수가 충분할 때 권장)",
    )
    args = parser.parse_args()

    data_dir = ROOT / "data"
    raw_path = data_dir / "raw" / "naver_paragraphs.jsonl"
    if args.collect or not raw_path.exists():
        collect_all(
            sources_path=ROOT / "config" / "sources.json",
            output_path=raw_path,
            max_posts_per_blog=args.max_posts,
        )

    print_report(data_dir)

    export_model_and_userscript(
        data_path=data_dir,
        weights_out=ROOT / "js" / "model_weights.json",
        userscript_out=ROOT / "js" / "korean-slop-killer.user.js",
        scorer_js_path=ROOT / "js" / "scorer.js",
        use_suffix_ngrams=args.with_suffix,
    )

    fixture_path = ROOT / "js" / "parity_fixture.json"
    generate_parity_fixture(data_dir, fixture_path, use_suffix_ngrams=args.with_suffix)

    try:
        subprocess.run(["node", str(ROOT / "js" / "verify_parity.mjs")], check=True)
    finally:
        fixture_path.unlink(missing_ok=True)

    # 저장소 밖에서 쓰는 교정 스킬도 검증을 마친 추론기와 가중치를 사용한다.
    resources = ROOT / ".agents" / "skills" / "korean-deslop" / "resources"
    if resources.is_dir():
        for filename in ("scorer.js", "model_weights.json"):
            shutil.copyfile(ROOT / "js" / filename, resources / filename)


if __name__ == "__main__":
    main()
