"""Transfer of a trained pairing feature to a response-only empathy classifier.

All current-context influence enters raw h256 BEFORE it branches to the two
readouts. Main uses h/RMS; the fixed source pair readout uses unscaled raw h.
"""
from __future__ import annotations
import copy
import hashlib
import os
import random
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file
from transformers import DistilBertModel
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class PairMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(3072, 256)
        self.output = nn.Linear(256, 2)
    def forward(self, x):
        return self.output(torch.relu(self.hidden(x)))


class TransferModel(nn.Module):
    def __init__(self, pretrained_path, response_checkpoint, source_pair_checkpoint, h_scale, sigma, seed, training_gate):
        super().__init__()
        seed_all(seed)
        self.training_gate = float(training_gate)
        self.response_encoder = DistilBertModel.from_pretrained(Path(pretrained_path), local_files_only=True, attn_implementation="sdpa")
        self.pre_classifier = nn.Linear(768, 768)
        self.classifier = nn.Linear(768, 2)
        self.dropout = nn.Dropout(.2)
        ro = load_file(response_checkpoint)
        for name in ("response_encoder", "pre_classifier", "classifier"):
            getattr(self, name).load_state_dict({k[len(name)+1:]: v for k, v in ro.items() if k.startswith(name+".")})
        pair = load_file(source_pair_checkpoint)
        self.hidden = nn.Linear(3072, 256)
        self.hidden.load_state_dict({k[len("hidden."):]: v for k, v in pair.items() if k.startswith("hidden.")})
        self.initial_hidden = copy.deepcopy(self.hidden).requires_grad_(False)
        self.fixed_pair_head = nn.Linear(256, 2)
        self.fixed_pair_head.load_state_dict({k[len("output."):]: v for k, v in pair.items() if k.startswith("output.")})
        self.fixed_pair_head.requires_grad_(False)
        self.context_projection = nn.Linear(256, 768, bias=False)
        nn.init.zeros_(self.context_projection.weight)
        self.register_buffer("h_scale", torch.as_tensor(h_scale, dtype=torch.float32))
        self.register_buffer("retention_sigma", torch.as_tensor(float(sigma), dtype=torch.float32))
        assert self.h_scale.shape == (256,) and bool((self.h_scale > 0).all())

    def encode_response(self, ids, mask):
        return self.response_encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state[:, 0]

    def h(self, pair_features, initial=False):
        return torch.relu((self.initial_hidden if initial else self.hidden)(pair_features))

    def classify(self, response_cls, raw_h, gate=None):
        gate = self.training_gate if gate is None else float(gate)
        used = torch.zeros_like(raw_h) if gate == 0 else raw_h*gate
        preactivation = self.pre_classifier(response_cls)
        if gate != 0:
            preactivation = preactivation + self.context_projection(used/self.h_scale)
        main = self.classifier(self.dropout(torch.relu(preactivation)))
        pair = self.fixed_pair_head(used)
        return dict(main=main, pair=pair)

    def forward(self, response_input_ids, response_attention_mask, pair_features, auxiliary_features=None,
                gate=None, raw_h_override=None, return_components=False):
        n = len(pair_features)
        all_features = pair_features if auxiliary_features is None else torch.cat((pair_features, auxiliary_features), dim=0)
        all_h = self.h(all_features)
        r = self.encode_response(response_input_ids, response_attention_mask)
        actual_h = all_h[:n]
        out = self.classify(r, actual_h if raw_h_override is None else raw_h_override, gate)
        if auxiliary_features is not None:
            # Raw functional preservation loss; caller attaches it only in retain arm.
            out["aux_pair"] = self.fixed_pair_head(all_h[n:])
        if return_components:
            out.update(response_cls=r, current_h=actual_h, initial_h=self.h(pair_features, initial=True))
        return out


def prepare_encoded(rows):
    values = {k: [] for k in ("response_input_ids", "response_attention_mask", "context_input_ids", "context_attention_mask")}
    for row in rows:
        for segment, width in (("response", 162), ("context", 255)):
            body = [int(t) for t, m in zip(row["input_ids"], row[segment+"_mask"]) if m]
            seq = [101]+body+[102]
            assert len(seq) <= width
            values[segment+"_input_ids"].append(seq+[0]*(width-len(seq)))
            values[segment+"_attention_mask"].append([1]*len(seq)+[0]*(width-len(seq)))
    return {k: torch.tensor(v, dtype=torch.long) for k, v in values.items()}


def feature_matrix(u, v, center, scale):
    a = np.concatenate((u, v, np.abs(u-v), u*v), axis=-1)
    return ((a-center)/scale).astype(np.float32)


def random_h(row_id, seed, dim=256):
    generator = torch.Generator(device="cpu")
    digest = hashlib.sha256(f"context_transfer_random|{seed}|{row_id}".encode()).digest()
    generator.manual_seed(int.from_bytes(digest[:8], "big") % (2**63-1))
    x = torch.randn(dim, generator=generator, dtype=torch.float32)
    return x/x.norm().clamp_min(1e-12)


def self_check():
    seed_all(17)
    h = torch.randn(16, 256)
    scale = torch.rand(256)+.1
    pair = nn.Linear(256, 2)
    projected = nn.Linear(256, 768, bias=False)
    nn.init.zeros_(projected.weight)
    r = torch.randn(16, 768)
    assert torch.equal(r+projected(h/scale), r)
    zero = pair(torch.zeros_like(h))
    assert torch.equal(zero[0], zero[-1])
    u, v = np.zeros((2, 768), np.float32), np.ones((2, 768), np.float32)
    x = feature_matrix(u, v, np.zeros(3072), np.ones(3072))
    assert x.shape == (2, 3072) and np.all(x[:, :768] == 0) and np.all(x[:, 768:2304] == 1)
    assert torch.equal(random_h("a", 101), random_h("a", 101))
    assert not torch.equal(random_h("a", 101), random_h("a", 202))
    m=TransferModel.__new__(TransferModel);nn.Module.__init__(m)
    m.training_gate=1.;m.pre_classifier=nn.Linear(768,768);m.classifier=nn.Linear(768,2)
    m.dropout=nn.Dropout(.2);m.fixed_pair_head=nn.Linear(256,2).requires_grad_(False)
    m.context_projection=projected;m.register_buffer("h_scale",scale);m.eval()
    g0=m.classify(r,h,gate=0);other=m.classify(r,h.flip(0),gate=0);full=m.classify(r,h)
    assert torch.equal(g0["main"],other["main"]) and torch.equal(g0["pair"],other["pair"])
    assert torch.equal(full["main"],g0["main"])
    m.zero_grad(set_to_none=True);g0["main"].sum().backward()
    assert m.context_projection.weight.grad is None and all(p.grad is None for p in m.fixed_pair_head.parameters())
    return dict(status="PASS", checks=8, pretrained_loaded=False, gpu_used=False)
