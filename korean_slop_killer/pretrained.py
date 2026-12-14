"""Optional local style classifiers. No dependencies on this module in the browser pipeline."""

import hashlib
import json
import sys
import types
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from korean_slop_killer.features import blog_text, normalize_for_style


MODELS = {
    "exaone": ("LGAI-EXAONE/EXAONE-4.0-1.2B", "3abf2810673c7c0778df64a73c2d52eab32d91c4"),
    "kanana": ("kakaocorp/kanana-2-o-1.3b", "5112669c1f031c13c2e648c23fdaaa6e33ad88e3"),
}
NAMES = {"exaone": "EXAONE-KSK-1.2B", "kanana": "Kanana-KSK-1.3B"}
MODELS["exaone-blog"] = MODELS["exaone"]
NAMES["exaone-blog"] = "EXAONE-KSK-Blog-1.2B"
LIMIT = 128
RANK = 8
DEPTH = 2


def kanana_text(path):
    # Execute only the two reviewed files from the pinned release, from the verified bytes.
    package = "_ksk_kanana"
    sys.modules[package] = types.ModuleType(package)
    sys.modules[package].__path__ = []
    for name, digest in [
        ("rope", "5fc3519e98b332e0cf841ca03999ac15c744230fac04dd7e5c1ce512a91777d0"),
        ("modeling_text", "b264d5b98ffd904752fe65aaa9f82a2320a164fd23f69b605cfb84a8061333d9"),
    ]:
        file = path / (name + ".py")
        source = file.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"Unexpected Kanana source: {file}")
        mod = types.ModuleType(f"{package}.{name}")
        mod.__package__ = package
        sys.modules[mod.__name__] = mod
        exec(compile(source, str(file), "exec"), mod.__dict__)

    config = json.loads((path / "config.json").read_text("utf8"))["text_config"]
    with torch.device("meta"):
        model = mod.Kanana2OTextModel(types.SimpleNamespace(**config))
    prefix = "model.language_model."
    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        state = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        model.load_state_dict(state, assign=True, strict=True)
    return model, mod.AttentionMasks


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, RANK, bias=False, device=base.weight.device)
        self.up = nn.Linear(RANK, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        delta = self.up(self.down(x.float()))
        return self.base(x) + (2 * delta).to(x.dtype)


class StyleClassifier(nn.Module):
    def __init__(self, key: str, root: Path, device: str):
        super().__init__()
        repo, revision = MODELS[key]
        path = root / repo.split("/")[-1]
        self.spec = dict(repo=repo, revision=revision, rank=RANK, depth=DEPTH, limit=LIMIT, version=1)
        self.prepare = normalize_for_style
        if key == "exaone-blog":
            self.spec["profile"] = "naver-grammar-v1"
            self.prepare = blog_text
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=LIMIT - 2)
        from korean_slop_killer.device import model_dtype
        dtype = model_dtype(device)
        self.masks = None
        if key in ("exaone", "exaone-blog"):
            from transformers import Exaone4Model

            model, info = Exaone4Model.from_pretrained(
                path, local_files_only=True, dtype=dtype, attn_implementation="sdpa",
                output_loading_info=True,
            )
            if info.get("missing_keys") or info.get("mismatched_keys"):
                raise ValueError(str(info))
        else:
            model, self.masks = kanana_text(path)
        self.base = model.to(device=device, dtype=dtype).requires_grad_(False).eval()
        self.config = model.config
        for layer in model.layers[-DEPTH:]:
            attn = layer.self_attn
            attn.q_proj = LoRALinear(attn.q_proj)
            attn.v_proj = LoRALinear(attn.v_proj)
        self.head = nn.Linear(model.config.hidden_size * 2, 1, device=device)
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.zeros_(self.head.bias)
        self.eval()

    @property
    def device(self):
        return self.head.weight.device

    def adapters(self):
        return {k: p for k, p in self.named_parameters() if p.requires_grad}

    def save(self, path):
        weights = {k: p.detach().cpu() for k, p in self.adapters().items()}
        save_file(weights, str(path), metadata={"spec": json.dumps(self.spec)})

    @torch.no_grad()
    def restore(self, path):
        with safe_open(str(path), framework="pt") as f:
            if json.loads(f.metadata()["spec"]) != self.spec:
                raise ValueError("Adapter and base model do not match")
        weights = load_file(str(path))
        params = self.adapters()
        if weights.keys() != params.keys():
            raise ValueError("Incomplete adapter")
        for k, p in params.items():
            p.copy_(weights[k])
        self.eval()

    def encode(self, texts):
        cfg = self.config
        encoded = self.tokenizer.encode_batch(
            [self.prepare(t) for t in texts], add_special_tokens=False
        )
        rows = [[cfg.bos_token_id, *item.ids, cfg.eos_token_id] for item in encoded]
        lengths = [len(row) for row in rows]
        width = max(lengths)
        ids = [row + [cfg.pad_token_id] * (width - len(row)) for row in rows]
        return torch.tensor(ids, device=self.device), lengths

    def layers(self, x, start, stop):
        # Only right padding. Causal attention never sees padding from a valid token.
        b, length, _ = x.shape
        pos = torch.arange(length, device=x.device)[None]
        layers = self.base.layers
        if self.masks is None:
            rope = self.base.rotary_emb(x, pos)
            for i in range(start, stop):
                x = layers[i](x, position_ids=pos, position_embeddings=rope,
                              attention_mask=None, use_cache=False)
        else:
            pos = pos.unsqueeze(0).expand(3, b, length)
            masks = self.masks(None, 0, length, self.config.sliding_window, x.device)
            rope = {k: v(x, pos) for k, v in self.base.rotary_emb.items()}
            for i in range(start, stop):
                x = layers[i](x, rope[layers[i].attention_type], masks)
        return x

    @torch.no_grad()
    def prefix(self, ids):
        return self.layers(self.base.embed_tokens(ids), 0, len(self.base.layers) - DEPTH)

    def suffix(self, x):
        n = len(self.base.layers)
        return self.base.norm(self.layers(x, n - DEPTH, n))

    def forward(self, x, lengths):
        x = self.suffix(x).float()
        mask = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        mean = (x * mask[..., None]).sum(1) / lengths[:, None]
        end = x[torch.arange(x.shape[0], device=x.device), lengths - 1]
        features = torch.cat([F.layer_norm(t, t.shape[-1:]) for t in (mean, end)], dim=1)
        return self.head(F.dropout(features, 0.1, self.head.training)).flatten()

    @torch.inference_mode()
    def predict_logits(self, texts):
        ids, lengths = self.encode(texts)
        logits = self(self.prefix(ids), torch.tensor(lengths, device=self.device))
        return logits.tolist()


def blend_logit(style_logit, baseline):
    style = (style_logit + baseline["logit_style"]) / 2
    return style + baseline["logit_punct"] + baseline["logit_emoji"]
