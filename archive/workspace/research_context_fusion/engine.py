"""Sharma-style explicit context route, adapted to DistilBERT and binary labels.

The frozen C encoder has no trainable connection to the R encoder. Every
context-input influence on either output passes through one bias-free A vector.
g=0 invariance is an architectural property, NOT a discovered semantic result.
"""
from __future__ import annotations
import hashlib
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from torch import nn
from transformers import DistilBertModel

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class SingleCrossAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        for linear in (self.q, self.k, self.v):
            nn.init.normal_(linear.weight, mean=0., std=.02)
        nn.init.zeros_(self.o.weight)

    def forward(self, response_cls, context_hidden, context_mask, uniform=False):
        q, k, v = self.q(response_cls), self.k(context_hidden), self.v(context_hidden)
        valid = context_mask.bool()
        assert valid.ndim == 2 and bool(valid.any(1).all())
        with torch.autocast(device_type=response_cls.device.type, enabled=False):
            if uniform:
                attention = valid.float() / valid.sum(1, keepdim=True)
            else:
                scores = torch.einsum("bd,bld->bl", q.float(), k.float()) / math.sqrt(self.dim)
                attention = scores.masked_fill(~valid, -torch.inf).softmax(-1)
            pooled = torch.einsum("bl,bld->bd", attention, v.float())
        return self.o(pooled), attention


class FusionModel(nn.Module):
    def __init__(self, pretrained_path, seed, training_gate, *, encoder_modules=None):
        super().__init__()
        seed_all(seed)
        if encoder_modules is None:
            self.response_encoder = DistilBertModel.from_pretrained(Path(pretrained_path), local_files_only=True, attn_implementation="sdpa")
            self.context_encoder = DistilBertModel.from_pretrained(Path(pretrained_path), local_files_only=True, attn_implementation="sdpa")
            assert self.response_encoder.config.dim == 768
        else:  # Tiny CPU-only engineering fixture, never used by training_runner.
            self.response_encoder, self.context_encoder = encoder_modules
        dim = self.response_encoder.config.dim
        self.training_gate = float(training_gate)
        assert self.training_gate in (0., 1.)
        self.context_encoder.requires_grad_(False)
        self.context_encoder.eval()
        assert {p.data_ptr() for p in self.response_encoder.parameters()}.isdisjoint({p.data_ptr() for p in self.context_encoder.parameters()})
        self.cross = SingleCrossAttention(dim)
        self.pre_classifier = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(.2)
        self.classifier = nn.Linear(dim, 2)
        self.membership = nn.Linear(dim, 2)
        for layer in (self.pre_classifier, self.classifier, self.membership):
            nn.init.normal_(layer.weight, mean=0., std=.02)
            nn.init.zeros_(layer.bias)

    def train(self, mode=True):
        super().train(mode)
        self.context_encoder.eval()  # requires_grad=False alone does not disable dropout.
        return self

    def encode_response(self, response_input_ids, response_attention_mask):
        return self.response_encoder(input_ids=response_input_ids, attention_mask=response_attention_mask, return_dict=True).last_hidden_state[:, 0]

    @torch.no_grad()
    def encode_context(self, context_input_ids, context_attention_mask):
        assert not self.context_encoder.training
        return self.context_encoder(input_ids=context_input_ids, attention_mask=context_attention_mask, return_dict=True).last_hidden_state

    def classify(self, response_cls, contribution, gate=None):
        gate = self.training_gate if gate is None else float(gate)
        # Actual bypass, so unused fusion parameters have grad=None in R-only arm.
        fused = response_cls if gate == 0. else response_cls + gate*contribution
        features = self.dropout(torch.relu(self.pre_classifier(fused)))
        return {"empathy": self.classifier(features), "membership": self.membership(features), "features": features}

    def forward(self, response_input_ids, response_attention_mask, context_input_ids, context_attention_mask,
                gate=None, contribution_override=None, return_components=False):
        r = self.encode_response(response_input_ids, response_attention_mask)
        c = self.encode_context(context_input_ids, context_attention_mask)
        a, attention = self.cross(r, c, context_attention_mask)
        out = self.classify(r, a if contribution_override is None else contribution_override, gate)
        if return_components:
            out.update(response_cls=r, context_hidden=c, context_contribution=a, attention=attention)
        return out


def prepare_encoded(rows, cls_id=101, sep_id=102, pad_id=0):
    """Extract original body IDs by explicit positions; never decode/retokenize."""
    result = {k: [] for k in ("response_input_ids", "response_attention_mask", "context_input_ids", "context_attention_mask")}
    for row in rows:
        ids = row["input_ids"]
        for name, width in (("response", 162), ("context", 255)):
            mask = row[name+"_mask"]
            assert len(ids) == len(mask) == 256
            body = [int(t) for t, present in zip(ids, mask) if present]
            seq = [cls_id] + body + [sep_id]
            assert len(seq) <= width
            result[name+"_input_ids"].append(seq + [pad_id]*(width-len(seq)))
            result[name+"_attention_mask"].append([1]*len(seq) + [0]*(width-len(seq)))
    return {k: torch.tensor(v, dtype=torch.long) for k, v in result.items()}


def batch(encoded, indices, device="cuda"):
    return {k: value[indices].to(device) for k, value in encoded.items()}


@torch.inference_mode()
def predict(model, encoded, batch_size=32, gate=None):
    model.eval()
    values = {"empathy_logits": [], "membership_logits": []}
    for start in range(0, len(encoded["response_input_ids"]), batch_size):
        out = model(**batch(encoded, slice(start, start+batch_size), next(model.parameters()).device), gate=gate)
        for head in ("empathy", "membership"):
            values[head+"_logits"].append(out[head].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in values.items()}


def deterministic_random(row_id, seed, dim, device):
    generator = torch.Generator(device="cpu")
    digest = hashlib.sha256(f"fusion_random|{seed}|{row_id}".encode()).digest()
    generator.manual_seed(int.from_bytes(digest[:8], "big") % (2**63-1))
    vector = torch.randn(dim, generator=generator, dtype=torch.float32).to(device)
    return vector / vector.norm().clamp_min(1e-12)


def blind_contribution(model, response_cls, blind_hidden, blind_mask, return_parts=False):
    """Response-dependent route with only eight fixed TRAIN contexts available."""
    parts = []
    for hidden, mask in zip(blind_hidden, blind_mask):
        b = len(response_cls)
        contribution, _ = model.cross(response_cls, hidden[None].expand(b, -1, -1), mask[None].expand(b, -1))
        parts.append(contribution)
    stacked = torch.stack(parts, dim=0)
    mean = stacked.mean(0)
    return (mean, stacked.transpose(0, 1)) if return_parts else mean


@torch.inference_mode()
def predict_condition(model, encoded, condition, blind_hidden=None, blind_mask=None, batch_size=32):
    assert condition in ("gate0", "blind_context_mean", "uniform_context")
    model.eval()
    values = {"empathy_logits": [], "membership_logits": []}
    for start in range(0, len(encoded["response_input_ids"]), batch_size):
        inputs = batch(encoded, slice(start, start+batch_size), next(model.parameters()).device)
        r = model.encode_response(inputs["response_input_ids"], inputs["response_attention_mask"])
        if condition == "gate0":
            out = model.classify(r, torch.zeros_like(r), gate=0)
        elif condition == "blind_context_mean":
            out = model.classify(r, blind_contribution(model, r, blind_hidden, blind_mask))
        else:
            context = model.encode_context(inputs["context_input_ids"], inputs["context_attention_mask"])
            uniform, _ = model.cross(r, context, inputs["context_attention_mask"], uniform=True)
            out = model.classify(r, uniform)
        for head in ("empathy", "membership"):
            values[head+"_logits"].append(out[head].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in values.items()}


def self_check():
    class TinyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(dim=12)
            self.emb = nn.Embedding(30, 12)
            self.dropout = nn.Dropout(.3)
        def forward(self, input_ids, attention_mask, return_dict=True):
            h = self.dropout(self.emb(input_ids))
            pooled = (h*attention_mask[..., None]).sum(1)/attention_mask.sum(1, keepdim=True)
            return SimpleNamespace(last_hidden_state=h+pooled[:, None])
    seed_all(17)
    model = FusionModel(None, 17, 1, encoder_modules=(TinyEncoder(), TinyEncoder()))
    model.train()
    assert not model.context_encoder.training and model.response_encoder.training
    assert all(not p.requires_grad for p in model.context_encoder.parameters())
    model.eval()
    r = torch.tensor([[1, 2, 3], [1, 2, 3]])
    c = torch.tensor([[1, 4, 5, 0], [1, 6, 7, 8]])
    inputs = dict(response_input_ids=r, response_attention_mask=torch.ones_like(r), context_input_ids=c, context_attention_mask=(c != 0).long())
    out = model(**inputs, return_components=True)
    assert torch.equal(out["empathy"][0], out["empathy"][1])  # zero output init
    nn.init.normal_(model.cross.o.weight, std=.02)
    out = model(**inputs, gate=0, return_components=True)
    assert torch.equal(out["empathy"][0], out["empathy"][1]) and torch.equal(out["membership"][0], out["membership"][1])
    assert out["attention"][0, 3] == 0
    model.train()
    out = model(**inputs, gate=0)
    out["empathy"].sum().backward()
    assert all(p.grad is None for p in model.cross.parameters())
    assert all(p.grad is None for p in model.context_encoder.parameters())
    assert all(p.grad is None for p in model.membership.parameters())
    return {"status": "PASS", "checks": 9, "scope": "Tiny random CPU modules only; no pretrained model/GPU loaded"}


if __name__ == "__main__":
    import json
    print(json.dumps(self_check()))
