"""Download pinned base models and check locally transferred adapters on Apple Silicon."""

import argparse
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kanana", action="store_true", help="Also install the Kanana text model")
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("Apple Silicon용 arm64 Python으로 실행하십시오.")

    from huggingface_hub import snapshot_download
    from korean_slop_killer.device import resolve_device
    from korean_slop_killer.pretrained import MODELS, NAMES, StyleClassifier

    profiles = ["exaone", "exaone-blog"]
    if args.kanana:
        profiles.append("kanana")
    for key in profiles:
        path = ROOT / "artifacts" / NAMES[key] / "adapter.safetensors"
        if not path.is_file():
            parser.error(f"어댑터 압축을 프로젝트 폴더에 풀어 주십시오. 누락 파일 {path}")
    base = ROOT / ".venv/pretrained"
    device = resolve_device()
    print(f"장치 {device}", flush=True)
    for key in profiles:
        repo, revision = MODELS[key]
        if key != "exaone-blog":
            files = ["config.json", "tokenizer.json", "model.safetensors", "LICENSE"]
            files += ["modeling_text.py", "rope.py"] if key == "kanana" else ["generation_config.json"]
            snapshot_download(repo, revision=revision, allow_patterns=files,
                              local_dir=base / repo.split("/")[-1])
        model = StyleClassifier(key, base, device)
        model.restore(ROOT / "artifacts" / NAMES[key] / "adapter.safetensors")
        import math
        if not math.isfinite(model.predict_logits(["설치 후 문장을 검사합니다."])[0]):
            raise RuntimeError(f"{key} 검사 오류. KSK_DEVICE=cpu로 다시 시도하십시오.")
        print(f"{key} 검사 완료", flush=True)
        del model


if __name__ == "__main__":
    main()
