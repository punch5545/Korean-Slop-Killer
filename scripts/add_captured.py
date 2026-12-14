"""유저스크립트에서 복사한 JSONL(클립보드 또는 파일)을 data/custom/captured.jsonl에 병합한다."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from korean_slop_killer.wikidocs import normalize_capture

OUT_PATH = ROOT / "data" / "custom" / "captured.jsonl"


def read_input_text(file_arg: str | None) -> str:
    if file_arg:
        if file_arg == "-":
            return sys.stdin.read()
        return Path(file_arg).read_text(encoding="utf-8")
    # 기본값: macOS pbpaste로 클립보드 읽기
    proc = subprocess.run(["pbpaste"], capture_output=True, text=True, check=True)
    return proc.stdout


def main() -> None:
    parser = argparse.ArgumentParser(
        description="클립보드 또는 .jsonl 파일의 수집 문단을 data/custom/captured.jsonl에 추가"
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=None,
        help="입력 파일 경로 ('-'면 stdin, 생략 시 macOS 클립보드 pbpaste 사용)",
    )
    parser.add_argument(
        "--label",
        type=int,
        choices=[0, 1],
        default=None,
        help="라벨을 강제로 덮어쓰기 (0=사람, 1=AI)",
    )
    args = parser.parse_args()

    raw = read_input_text(args.input).lstrip("\ufeff").strip()
    if not raw:
        print("[add_captured] 입력(클립보드)이 비어 있습니다.", file=sys.stderr)
        sys.exit(1)

    existing_keys: set[tuple[str, str]] = set()
    if OUT_PATH.exists():
        with OUT_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = normalize_capture(json.loads(line))
                    if obj is None:
                        continue
                    existing_keys.add((str(obj.get("blog_id", "")), str(obj.get("text", "")).strip()))
                except json.JSONDecodeError:
                    continue

    added = 0
    skipped = 0
    new_records: list[dict] = []
    for idx, line in enumerate(raw.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            preview = line[:80].replace("\n", " ")
            print(
                f"[add_captured] {idx}행 JSON 파싱 실패: {exc}\n"
                f"  -> 클립보드/입력 내용 앞부분: {preview!r}\n"
                f"  -> 유저스크립트에서 'AI로 복사'가 정상 복사됐는지 확인하거나, '.jsonl 저장' 파일 경로를 인자로 넘겨주세요.",
                file=sys.stderr,
            )
            sys.exit(1)
        if not isinstance(rec, dict) or not rec.get("text"):
            skipped += 1
            continue
        if args.label is not None:
            rec["label"] = args.label
        try:
            rec = normalize_capture(rec)
        except ValueError as exc:
            parser.error(f"{idx}행: {exc}")
        if rec is None:
            skipped += 1
            continue
        if rec.get("label") not in (0, 1):
            print(f"[add_captured] {idx}행에 유효한 label(0/1)이 없습니다.", file=sys.stderr)
            sys.exit(1)

        key = (str(rec.get("blog_id", "custom")), str(rec["text"]).strip())
        if key in existing_keys:
            skipped += 1
            continue
        existing_keys.add(key)
        new_records.append(rec)
        added += 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("a", encoding="utf-8") as f:
        for rec in new_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    sources = sorted({str(r.get("blog_id", "")) for r in new_records})
    labels = sorted({int(r["label"]) for r in new_records})
    print(
        f"[add_captured] 추가 {added}문단 / 중복·스킵 {skipped}문단 -> {OUT_PATH} "
        f"(sources={sources}, labels={labels})"
    )


if __name__ == "__main__":
    main()
