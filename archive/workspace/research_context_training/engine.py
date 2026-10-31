"""Shared-encoder, two-readout DistilBERT for the original EPITOME project.

The first readout is the existing, trained Interpretations (2 vs0/1) classifier.
The second predicts observed conversation membership, not empathy or suitability.
"""
from __future__ import annotations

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
from transformers import DistilBertForSequenceClassification

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def state_hash(model, include_aux=True):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not include_aux and name.startswith("membership."):
            continue
        h.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class DualReadout(nn.Module):
    def __init__(self, checkpoint, seed):
        super().__init__()
        seed_all(seed)
        self.empathy_model = DistilBertForSequenceClassification.from_pretrained(
            Path(checkpoint), local_files_only=True, attn_implementation="sdpa")
        assert self.empathy_model.config.num_labels == 2
        assert self.empathy_model.config.dim == 768
        assert self.empathy_model.config.n_layers == 6
        self.membership = nn.Linear(768, 2)
        self._features = None
        self.empathy_model.dropout.register_forward_hook(self._capture_readout)

    def _capture_readout(self, module, args, output):
        self._features = output

    def forward(self, input_ids, attention_mask):
        self._features = None
        out = self.empathy_model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        assert self._features is not None
        features = self._features
        return {"empathy": out.logits, "membership": self.membership(features), "features": features}

    @property
    def layers(self):
        return self.empathy_model.distilbert.transformer.layer


def encode_rows(rows, tokenizer, max_length=256, response_budget=160):
    """Exactly the old proposal pilot's response-first truncation convention."""
    responses = tokenizer([x["response_post"] for x in rows], add_special_tokens=False)["input_ids"]
    contexts = tokenizer([x["seeker_post"] for x in rows], add_special_tokens=False)["input_ids"]
    inputs, masks, truncation = [], [], []
    for response, context in zip(responses, contexts):
        nr, nc = len(response), len(context)
        response = response[:response_budget]
        seq = [tokenizer.cls_token_id] + response + [tokenizer.sep_token_id]
        context = context[:max_length - len(seq) - 1]
        seq += context + [tokenizer.sep_token_id]
        n = len(seq)
        inputs.append(seq + [tokenizer.pad_token_id] * (max_length - n))
        masks.append([1] * n + [0] * (max_length - n))
        truncation.append([nr > len(response), nc > len(context)])
    return {"input_ids": torch.tensor(inputs, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "truncation": np.asarray(truncation, dtype=bool)}


def batch(encoded, indices, device="cuda"):
    return {k: encoded[k][indices].to(device) for k in ("input_ids", "attention_mask")}


@torch.inference_mode()
def predict(model, encoded, batch_size=32, return_features=False):
    model.eval()
    main, auxiliary, features = [], [], []
    for start in range(0, len(encoded["input_ids"]), batch_size):
        out = model(**batch(encoded, slice(start, start + batch_size)))
        main.append(out["empathy"].float().cpu().numpy())
        auxiliary.append(out["membership"].float().cpu().numpy())
        if return_features:
            features.append(out["features"].float().cpu().numpy())
    result = {"empathy_logits": np.concatenate(main), "membership_logits": np.concatenate(auxiliary)}
    if return_features:
        result["features"] = np.concatenate(features)
    return result


@torch.inference_mode()
def cache_head_outputs(model, encoded, layers=range(6), batch_size=32):
    """Pre-output-projection attention head vectors at CLS, not attention weights."""
    model.eval()
    collected = {int(layer): [] for layer in layers}
    handles = []
    try:
        for layer in collected:
            def hook(module, inputs, layer=layer):
                values = inputs[0][:, 0, :]
                assert values.shape[-1] == 768
                collected[layer].append(values.detach().float().cpu().reshape(-1, 12, 64).clone())
            handles.append(model.layers[layer].attention.out_lin.register_forward_pre_hook(hook))
        for start in range(0, len(encoded["input_ids"]), batch_size):
            model(**batch(encoded, slice(start, start + batch_size)))
    finally:
        for handle in handles:
            handle.remove()
    return {layer: torch.cat(values) for layer, values in collected.items()}


@torch.inference_mode()
def predict_with_heads(model, encoded, donor_cache, selection, batch_size=32):
    """Interchange selected CLS head outputs; both readouts see the same change.

    All donors must be explicitly aligned by the caller. Replacing CLS head
    outputs does not erase a named concept or isolate a semantic neuron.
    """
    model.eval()
    main, auxiliary = [], []
    for start in range(0, len(encoded["input_ids"]), batch_size):
        end = min(start + batch_size, len(encoded["input_ids"]))
        handles = []
        try:
            for layer, heads in selection.items():
                layer = int(layer)
                heads = tuple(int(h) for h in heads)
                assert all(0 <= h < 12 for h in heads)
                donor = donor_cache[layer][start:end].to("cuda")
                def patch(module, inputs, heads=heads, donor=donor):
                    value = inputs[0].clone()
                    for head in heads:
                        value[:, 0, head * 64:(head + 1) * 64] = donor[:, head, :].to(value.dtype)
                    return (value,) + tuple(inputs[1:])
                handles.append(model.layers[layer].attention.out_lin.register_forward_pre_hook(patch))
            out = model(**batch(encoded, slice(start, end)))
            main.append(out["empathy"].float().cpu().numpy())
            auxiliary.append(out["membership"].float().cpu().numpy())
        finally:
            for handle in handles:
                handle.remove()
    return {"empathy_logits": np.concatenate(main), "membership_logits": np.concatenate(auxiliary)}
