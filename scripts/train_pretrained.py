"""Fit a local LoRA classifier, optionally retraining for each held-out source."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from korean_slop_killer.device import resolve_device

from korean_slop_killer.evaluate import compute_metrics, load_all_records, load_records
from korean_slop_killer.model import ThreeChannelSlopModel, compute_blog_balanced_weights, sigmoid
from korean_slop_killer.pretrained import MODELS, NAMES, StyleClassifier, blend_logit

SEED = 42
EPOCHS = 2
LR = 0.0005


def dataset(data, evaluate):
    train = load_all_records(data)
    if not train:
        raise ValueError("No local training records")
    rows = list(train)
    groups = ["books" if r.get("platform") == "wikidocs" else "blogs" for r in rows]
    if evaluate:
        posts = {(r["blog_id"], r["log_no"]) for r in train}
        seen = {r["text"].strip() for r in train}
        for name in ("holdout", "lm_test", "lm_final"):
            extra = (load_all_records(data, holdout=True) if name == "holdout" else
                     load_records(data / "processed" / f"{name}.jsonl"))
            keys = {(r["blog_id"], r["log_no"]) for r in extra}
            texts = {r["text"].strip() for r in extra}
            if posts & keys or seen & texts:
                raise ValueError(f"Repeated pages or paragraphs in {name}")
            posts.update(keys)
            seen.update(texts)
            rows.extend(extra)
            groups.extend([name] * len(extra))
    return rows, groups, len(train)


def splits(rows, n):
    posts = defaultdict(list)
    for row in rows[:n]:
        group = posts[row["blog_id"]]
        if row["log_no"] not in group:
            group.append(row["log_no"])
    test = {k: set(v[:max(1, round(len(v) * .25))]) for k, v in posts.items()}
    held = [i for i, r in enumerate(rows[:n]) if r["log_no"] in test[r["blog_id"]]]
    yield "post", sorted(set(range(n)) - set(held)), held
    for source in sorted({r["blog_id"] for r in rows}):
        yield source, [i for i in range(n) if rows[i]["blog_id"] != source], [
            i for i, r in enumerate(rows) if r["blog_id"] == source
        ]


class Trainer:
    def __init__(self, model, rows, batch):
        self.model, self.rows, self.batch = model, rows, batch
        self.params = model.adapters()
        self.initial = {k: p.detach().clone() for k, p in self.params.items()}
        d = model.device
        self.labels = torch.tensor([int(r["label"]) for r in rows], device=d, dtype=torch.float)
        ids, self.sizes = model.encode([r["text"] for r in rows])
        self.lengths = torch.tensor(self.sizes, device=d)
        self.cache = torch.zeros((*ids.shape, model.config.hidden_size), device=d,
                                 dtype=model.base.embed_tokens.weight.dtype)
        for ix, width in self.batches(range(len(rows))):
            self.cache[ix, :width] = model.prefix(ids[ix, :width])
        if d.type == "cuda":
            torch.cuda.synchronize()
        elif d.type == "mps":
            torch.mps.synchronize()

    def batches(self, indices, rng=None):
        order = list(indices)
        if rng is not None:
            rng.shuffle(order)
        else:
            order.sort(key=self.sizes.__getitem__)
        for start in range(0, len(order), self.batch):
            batch = order[start:start+self.batch]
            yield torch.tensor(batch, device=self.model.device), max(self.sizes[i] for i in batch)

    def fit(self, train):
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        with torch.no_grad():
            for k, p in self.params.items():
                p.copy_(self.initial[k])
        local = [self.rows[i] for i in train]
        if {int(r["label"]) for r in local} != {0, 1}:
            raise ValueError("Both classes are required in each training split")
        weights = torch.zeros_like(self.labels)
        weights[train] = torch.as_tensor(compute_blog_balanced_weights(local),
                                         device=weights.device, dtype=weights.dtype)
        opt = torch.optim.AdamW(self.params.values(), lr=LR)
        self.model.head.train()
        history = []
        for _ in range(EPOCHS):
            total = weights.new_zeros(())
            for ix, width in self.batches(train, rng):
                opt.zero_grad(set_to_none=True)
                logits = self.model(self.cache[ix, :width], self.lengths[ix])
                loss = F.binary_cross_entropy_with_logits(logits, self.labels[ix], weight=weights[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params.values(), 1.0)
                opt.step()
                total += loss.detach() * len(ix)
            history.append(total.item() / len(train))
        self.model.eval()
        if not np.isfinite(history).all() or any(
            not torch.isfinite(p).all() or torch.equal(p, self.initial[k])
            for k, p in self.params.items()
        ):
            raise RuntimeError("Invalid or unchanged trainable weights")
        return history

    @torch.no_grad()
    def logits(self, test):
        out = torch.empty_like(self.labels)
        for ix, width in self.batches(test):
            out[ix] = self.model(self.cache[ix, :width], self.lengths[ix])
        return out[test].tolist()


def blog_splits(rows):
    # Reserve the last quarter of posts per source, without breaking up posts.
    posts = defaultdict(dict)
    for r in rows:
        group = posts[r["blog_id"]]
        group.setdefault(r["log_no"], len(group))
    dev = set()
    for i, r in enumerate(rows):
        group = posts[r["blog_id"]]
        if group[r["log_no"]] < len(group) - max(1, round(len(group) * .25)):
            dev.add(i)
    for part in range(4):
        held = []
        for i, r in enumerate(rows):
            group = posts[r["blog_id"]]
            if 4 * group[r["log_no"]] // len(group) == part:
                held.append(i)
        if held:
            yield "post", sorted(set(range(len(rows))) - set(held)), held
    for source, train, test in splits(rows, len(rows)):
        if source == "post":
            continue
        yield "reserved", [i for i in train if i in dev], [i for i in test if i not in dev]
        yield source, train, test


def evaluate(trainer, groups, n, other=None):
    results = defaultdict(list)
    blog = other is not None
    folds = blog_splits(trainer.rows) if blog else splits(trainer.rows, n)
    for source, train, test in folds:
        loss = trainer.fit(train)
        baseline = ThreeChannelSlopModel(use_suffix_ngrams=False).fit(
            [trainer.rows[i] for i in train] + (other or [])
        )
        before = after = 0
        for i, logit in zip(test, trainer.logits(test)):
            row = trainer.rows[i]
            b = baseline.score_paragraph(row["text"])
            key = source if source in ("post", "reserved") else groups[i]
            values = [int(row["label"]), b["score"], sigmoid(logit)]
            if blog:
                for adapter in (logit, 0.0):
                    values.append(baseline.score_paragraph(
                        row["text"], naver_blog=True, blog_adapter=adapter
                    )["score"])
            else:
                values.append(sigmoid(blend_logit(logit, b)))
            results[key].append(values)
            before += int(values[1] >= .65)
            after += int(values[3] >= .65)
        print(source, len(train), len(test), loss, before, after, flush=True)
    metrics = {}
    for group, values in results.items():
        labels, *columns = np.array(values).T
        metrics[group] = {}
        for name, scores in zip(("baseline", "lora", "blend", "context_only"), columns):
            metrics[group][name] = {str(t): compute_metrics(labels, scores, t) for t in (.65, .8)}
            m = metrics[group][name]["0.65"]
            print(group, name, "FP", m["fp"], "TP", m["tp"], "AUC", round(m["auroc"], 4))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--base", type=Path, default=ROOT / ".venv/pretrained")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    rows, groups, n = dataset(ROOT / "data", args.evaluate)
    other = None
    if args.model == "exaone-blog":
        other = [r for r in rows[:n] if r.get("platform") != "naver_blog"]
        rows = [r for r in rows[:n] if r.get("platform") == "naver_blog"]
        n = len(rows)
        groups = ["blogs"] * n
        if not n:
            raise ValueError("No Naver blog training records")
    torch.manual_seed(SEED)
    model = StyleClassifier(args.model, args.base, resolve_device())
    print(args.model, n, len(rows), model.device, flush=True)
    trainer = Trainer(model, rows, args.batch)
    print("prefix cached", time.perf_counter() - start, flush=True)
    loss = trainer.fit(list(range(n)))
    dest = args.output / NAMES[args.model]
    dest.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(args.base / model.spec["repo"].split("/")[-1] / "LICENSE", dest / "LICENSE")
    if args.model == "kanana":
        (dest / "Notice.txt").write_text(
            "Kanana is licensed in accordance with the Kanana Open License Agreement. "
            "Copyright © KAKAO Corp. All Rights Reserved.\n", encoding="utf8"
        )
    model.save(dest / "adapter.safetensors")
    report = dict(**model.spec, seed=SEED, epochs=EPOCHS, lr=LR, batch=args.batch, train=n,
                  parameters=sum(p.numel() for p in trainer.params.values()), loss=loss,
                  training_seconds=time.perf_counter() - start)
    print(report, flush=True)
    manifest = dest / "report.json"
    manifest.write_text(json.dumps(report, indent=2), encoding="utf8")
    if args.evaluate:
        report["metrics"] = evaluate(trainer, groups, n, other)
        report["total_seconds"] = time.perf_counter() - start
        manifest.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
