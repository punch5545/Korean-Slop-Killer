"""Score UTF-8 paragraphs locally, keeping the model loaded between lines."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from korean_slop_killer.device import resolve_device

from korean_slop_killer.language_model import GrammarLM
from korean_slop_killer.model import ThreeChannelSlopModel, sigmoid
from korean_slop_killer.pretrained import MODELS, NAMES, StyleClassifier, blend_logit
from korean_slop_killer.revision import candidates, choose
from korean_slop_killer.editor import LocalEditor


def load_baseline():
    obj = json.loads((ROOT / "js/model_weights.json").read_text("utf8"))
    if obj["suffix_vocab"]:
        raise ValueError("Blend evaluation requires the default model without suffix n-grams")
    model = ThreeChannelSlopModel(use_suffix_ngrams=False)
    for key in ("dense_mean", "dense_std", "punct_w", "emoji_w"):
        setattr(model, key, np.asarray(obj[key]))
    model.style_w = np.asarray(obj["style_dense_w"])
    model.style_b = obj["style_b"]
    lm = obj["grammar_lm"]
    for key in ("hidden", "output", "bias"):
        lm[key] = np.asarray(lm[key])
    model.language_model = GrammarLM(**lm)
    return model


def score(model, baseline, text):
    logit, = model.predict_logits([text])
    return score_logit(model, baseline, text, logit)


def score_logit(model, baseline, text, logit):
    result = {"lora": sigmoid(logit)}
    if baseline:
        b = baseline.score_paragraph(text)
        if model.spec.get("profile") == "naver-grammar-v1":
            blended = baseline.score_paragraph(text, naver_blog=True, blog_adapter=logit)["score"]
        else:
            blended = sigmoid(blend_logit(logit, b))
        result.update(baseline=b["score"], blend=blended)
    return result


def checked_revision(text, model, baseline, generated=None):
    def score_many(texts):
        if model is None:
            return [baseline.score_paragraph(t)["score"] for t in texts]
        # Match a manual recheck even on devices where padding affects BF16 rounding.
        results = [score(model, baseline, t) for t in texts]
        return [r.get("blend", r["lora"]) for r in results]
    return choose(text, candidates(text, generated), score_many)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--base", type=Path, default=ROOT / ".venv/pretrained")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--text", help="One paragraph. Otherwise read stdin line by line.")
    parser.add_argument("--benchmark", type=int, metavar="RUNS", help="Time repeated scoring of --text")
    parser.add_argument("--blend", action="store_true", help="Also score with browser weights")
    parser.add_argument("--rewrite", action="store_true", help="Suggest phrase edits on warnings")
    parser.add_argument("--generate", action="store_true", help="Also try a local EXAONE draft")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    if args.benchmark is not None and (args.benchmark < 1 or not args.text):
        parser.error("--benchmark requires a positive count and --text")
    if args.device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    if args.model == "kanana":
        print("Powered by Kanana", file=sys.stderr)
    start = time.perf_counter()
    model = StyleClassifier(args.model, args.base, args.device)
    model.restore(args.output / NAMES[args.model] / "adapter.safetensors")
    baseline = load_baseline() if args.blend or args.model == "exaone-blog" else None
    editor = LocalEditor(args.base, args.device) if args.generate else None
    lines = [args.text] if args.text is not None else sys.stdin
    for line in lines:
        if not line.strip():
            continue
        text = line.strip()
        result = score(model, baseline, text)
        if args.benchmark:
            first = time.perf_counter() - start
            for _ in range(3):
                score(model, baseline, text)
            times = []
            for _ in range(args.benchmark):
                before = time.perf_counter()
                score(model, baseline, text)
                times.append(1000 * (time.perf_counter() - before))
            result.update(device=args.device, runs=len(times), chars=len(text),
                          tokens=model.encode([text])[1][0], first_s=first,
                          p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))
        if (args.rewrite or editor) and result.get("blend", result["lora"]) >= .65:
            generated = editor.suggest(text) if editor else None
            edit = checked_revision(text, model, baseline, generated)
            result.update(original=text, rewrite=edit.text if edit and edit.passed else None,
                          review=edit.text if edit and not edit.passed else None,
                          revised_score=edit.score if edit else None, passed=bool(edit and edit.passed))
        print(json.dumps(result, allow_nan=False, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
