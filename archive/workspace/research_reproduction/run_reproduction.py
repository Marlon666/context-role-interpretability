"""Small, auditable HF port of mixing-mechs residual-input interventions.

No training, no adaptive layer selection, and no imports of executable upstream
training code. Prepared prompts and all candidate identities precede inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
TAIL = [-1, -4, -6, -8]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_pairs(split):
    return [json.loads(x) for x in (ROOT / "data" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]


def parameter_hash(model):
    h = hashlib.sha256()
    for kind, items in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, tensor in items:
            h.update(f"{kind}:{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
            h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Engine:
    def __init__(self, protocol):
        path = WORK / protocol["model"]["path"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa").to("cuda").eval()
        self.model.requires_grad_(False)
        self.model.config.use_cache = False
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        assert len(self.model.model.layers) == 36
        assert self.model.config.hidden_size == 2048

    def inputs(self, items):
        width = max(len(x["input_ids"]) for x in items)
        ids = torch.full((len(items), width), self.pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros_like(ids)
        for i, x in enumerate(items):
            n = len(x["input_ids"])
            ids[i, -n:] = torch.tensor(x["input_ids"], device="cuda")
            mask[i, -n:] = 1
        pos = mask.cumsum(-1) - 1
        pos.masked_fill_(mask == 0, 0)
        return {"input_ids": ids, "attention_mask": mask, "position_ids": pos}

    @torch.inference_mode()
    def forward(self, items, capture_layers=(), patch=None):
        enc = self.inputs(items)
        cached, handles, hook_info = {}, [], {}
        width = enc["input_ids"].shape[1]
        try:
            for layer in capture_layers:
                def capture(module, inputs, layer=layer):
                    hidden = inputs[0]
                    assert hidden.shape[:2] == enc["input_ids"].shape
                    cached[layer] = hidden[:, TAIL, :].detach().clone()
                handles.append(self.model.model.layers[layer].register_forward_pre_hook(capture))
            if patch is not None:
                layer, offsets, replacement = patch
                assert replacement.shape == (len(items), len(offsets), 2048)
                def intervene(module, inputs):
                    hidden = inputs[0]
                    assert hidden.shape[:2] == enc["input_ids"].shape
                    updated = hidden.clone()
                    values = replacement.to(device=hidden.device, dtype=hidden.dtype)
                    updated[:, offsets, :] = values
                    hook_info["copied_maxdiff"] = float((updated[:, offsets, :] - values).abs().max().item())
                    hook_info["calls"] = hook_info.get("calls", 0) + 1
                    return (updated,) + tuple(inputs[1:])
                handles.append(self.model.model.layers[layer].register_forward_pre_hook(intervene))
            output = self.model(**enc, use_cache=False, logits_to_keep=1, return_dict=True)
            logits = output.logits[:, -1, :].float().cpu()
            if patch is not None:
                assert hook_info["calls"] == 1 and hook_info["copied_maxdiff"] == 0
            assert set(cached) == set(capture_layers)
            return logits, cached, {"padded_width": width, **hook_info}
        finally:
            for handle in handles:
                handle.remove()


def scores(logits, item):
    cids = item["candidate_token_ids"]
    vals = logits[cids]
    lse = float(torch.logsumexp(logits, 0))
    maximum = float(logits.max())
    top_ids = torch.nonzero(logits == maximum).flatten().tolist()
    alias_scores = []
    variants = dict(item["answer_variants"])
    if "novel_answer" in item:
        variants[item["novel_answer"]] = item["novel_answer_variants"]
    for word, data in variants.items():
        ids = sorted({v["token_id"] for v in data.values() if v["single_token"]})
        alias_scores.append({"word": word, "one_token_ids": ids,
                             "logits": logits[ids].tolist(),
                             "all_variants_single_token": all(v["single_token"] for v in data.values())})
    aug_ids = item.get("augmented_candidate_token_ids", cids)
    return {"candidate_words": item["candidates"], "candidate_token_ids": cids,
            "candidate_logits": vals.tolist(), "candidate_argmax": int(vals.argmax()),
            "candidate_tie_count": int((vals == vals.max()).sum()),
            "candidate_mass": float(torch.exp(torch.logsumexp(vals, 0) - lse)),
            "alias_scores": alias_scores,
            "augmented_candidate_words": item.get("augmented_candidates", item["candidates"]),
            "augmented_candidate_token_ids": aug_ids,
            "augmented_candidate_logits": logits[aug_ids].tolist(),
            "full_vocab_top_id": top_ids[0], "full_vocab_top_ids": top_ids,
            "full_vocab_top_logit": maximum, "full_vocab_logsumexp": lse,
            "full_vocab_tie_count": len(top_ids)}


def record(pair, fmt, method, item, logits, layer=None, position_set=None, donor_id=None, patch_meta=None):
    return {"pair_id": pair["id"], "task": pair["task"], "split": pair["split"],
            "format": fmt, "method": method, "layer": layer,
            "position_set": position_set, "donor_id": donor_id,
            "gold": item["gold"], "scores": scores(logits, item),
            "patch_meta": patch_meta}


def controls(engine, pairs, protocol):
    """Fixed first four smoke pairs per task, both formats, all fixed sites.

    Unrelated donor is the next pair (cyclic) in the same task's complete smoke
    list. Its output is reported, never used to select a mechanism or sample.
    """
    output = {"status": "PASS", "design": "first4_per_task_both_formats_all3layers_both_position_sets",
              "self_patch": [], "batch_single": [], "unrelated_donor": [], "hook_removal_replay": [],
              "limits": "Unrelated-donor changes are engineering specificity diagnostics, not a semantic intervention target."}
    for task in protocol["sampling"]["tasks"]:
        group = [p for p in pairs if p["task"] == task]
        selected = group[:4]
        for fmt in protocol["formats"]:
            items = [p["branches"][fmt]["recipient"] for p in selected]
            baseline, own_cache, _ = engine.forward(items, [31, 32, 33])
            for i, item in enumerate(items):
                single, _, _ = engine.forward([item])
                ids = item["candidate_token_ids"]
                output["batch_single"].append({"pair_id": selected[i]["id"], "format": fmt,
                    "max_candidate_logit_diff": float((baseline[i, ids] - single[0, ids]).abs().max()),
                    "candidate_argmax_same": int(baseline[i, ids].argmax()) == int(single[0, ids].argmax()),
                    "full_vocab_argmax_same": int(baseline[i].argmax()) == int(single[0].argmax())})
            unrelated = [group[(p["pair_index"] + 1) % len(group)] for p in selected]
            other_items = [p["branches"][fmt]["donor"] for p in unrelated]
            _, other_cache, other_info = engine.forward(other_items, [31])
            for layer in (31, 32, 33):
                for name, offsets in protocol["interventions"]["position_sets"].items():
                    columns = [TAIL.index(x) for x in offsets]
                    changed, _, info = engine.forward(items, patch=(layer, offsets, own_cache[layer][:, columns, :]))
                    exact = torch.equal(changed, baseline)
                    output["self_patch"].append({"task": task, "format": fmt, "layer": layer,
                        "position_set": name, "exact_logits": exact,
                        "max_full_vocab_logit_diff": float((changed - baseline).abs().max()), **info})
                    if not exact:
                        output["status"] = "FAIL_SELF_PATCH"
                    if layer == 31:
                        altered, _, info = engine.forward(items, patch=(31, offsets, other_cache[31][:, columns, :]))
                        for i, pair in enumerate(selected):
                            meta = patch_metadata(items[i], other_items[i], info, other_info, offsets)
                            rec = record(pair, fmt, "unrelated_donor", items[i], altered[i], 31, name,
                                         unrelated[i]["id"], meta)
                            rec["donor_mechanism_answers_in_its_own_recipient"] = unrelated[i]["mechanism_answers"]
                            rec["donor_baseline_gold"] = unrelated[i]["donor"]["gold"]
                            output["unrelated_donor"].append(rec)
            replay, _, _ = engine.forward(items)
            output["hook_removal_replay"].append({"task": task, "format": fmt,
                "exact_logits": torch.equal(baseline, replay),
                "max_full_vocab_logit_diff": float((baseline - replay).abs().max())})
            if not torch.equal(baseline, replay):
                output["status"] = "FAIL_HOOK_REMOVAL_REPLAY"
    return output


def patch_metadata(rec, donor, recipient_info, donor_info, offsets):
    return {"relative_offsets": offsets,
            "recipient_length": rec["n_tokens"], "donor_length": donor["n_tokens"],
            "recipient_padded_width": recipient_info["padded_width"],
            "donor_padded_width": donor_info["padded_width"],
            "recipient_unpadded_indices": [rec["n_tokens"] + x for x in offsets],
            "donor_unpadded_indices": [donor["n_tokens"] + x for x in offsets],
            "recipient_padded_indices": [recipient_info["padded_width"] + x for x in offsets],
            "donor_padded_indices": [donor_info["padded_width"] + x for x in offsets],
            "copied_maxdiff": recipient_info["copied_maxdiff"], "hook_calls": recipient_info["calls"]}


def validate_manifest():
    m = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "PASS"
    for key in ("source_hashes", "tokenizer_hashes"):
        for name, expected in m[key].items():
            assert sha(WORK / name) == expected, name
    for name, expected in m["data_hashes"].items():
        assert sha(ROOT / name) == expected, name
    assert sha(ROOT / "data" / "preparation_audit.json") == m["audit_sha256"]
    return m


def run(args):
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    prepared = validate_manifest()
    result_dir = ROOT / "results" / args.split
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / "records.jsonl"
    if result_path.exists():
        raise RuntimeError(f"Refusing to overwrite existing observations: {result_path}")
    def event(name, **kwargs):
        value = {"event": name, "time": time.time(), "split": args.split, **kwargs}
        dump(result_dir / "status.json", value)
        with (result_dir / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(value) + "\n")
        print(json.dumps(value), flush=True)
    manifest = {"frozen_before_inference_utc_epoch": time.time(),
                "runner_sha256": sha(__file__), "protocol_sha256": sha(ROOT / "protocol.json"),
                "data_manifest_sha256": sha(ROOT / "data" / "manifest.json"),
                "args": vars(args), "torch": torch.__version__,
                "model_revision": protocol["model"]["revision"],
                "control_design": "first4_per_task_smoke_both_formats_layers31_32_33_both_positions; unrelated donor next smoke pair cyclic",
                "batch_policy": "left padding, explicit nonpadding position_ids, full-vocabulary float32 logits after BF16 forward"}
    model_path = WORK / protocol["model"]["path"]
    manifest["model_files"] = {}
    for path in sorted(model_path.glob("*.safetensors")):
        metadata_path = model_path / ".cache" / "huggingface" / "download" / (path.name + ".metadata")
        metadata = metadata_path.read_text(encoding="utf-8").splitlines()
        actual_hash = sha(path)
        assert metadata[0] == protocol["model"]["revision"], path.name
        assert metadata[1] == actual_hash, "HF LFS SHA256 mismatch: " + path.name
        manifest["model_files"][path.name] = {"sha256": actual_hash, "hf_revision": metadata[0],
                                              "download_metadata_sha256": sha(metadata_path)}
    assert len(manifest["model_files"]) == 2
    dump(result_dir / "execution_manifest.json", manifest)
    torch.manual_seed(20261030)
    event("model_loading")
    engine = Engine(protocol)
    initial_hash = parameter_hash(engine.model)
    event("model_loaded", parameter_sha256=initial_hash,
          gpu=torch.cuda.get_device_name(0), allocated_bytes=torch.cuda.memory_allocated())
    smoke = load_pairs("smoke")
    if args.split == "smoke":
        check = controls(engine, smoke, protocol)
        dump(result_dir / "hook_controls.json", check)
        assert check["status"] == "PASS", check["status"]
    else:
        check_path = ROOT / "results" / "smoke" / "hook_controls.json"
        check = json.loads(check_path.read_text(encoding="utf-8"))
        assert check["status"] == "PASS"
        old_manifest = json.loads((check_path.parent / "execution_manifest.json").read_text(encoding="utf-8"))
        assert old_manifest["runner_sha256"] == manifest["runner_sha256"], "Rerun smoke if runner changed"
        assert old_manifest["protocol_sha256"] == manifest["protocol_sha256"]
    pairs = smoke if args.split == "smoke" else load_pairs(args.split)
    total_records = 0
    with result_path.open("x", encoding="utf-8", newline="\n") as sink:
        def write(rec):
            nonlocal total_records
            sink.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            total_records += 1
        for task in protocol["sampling"]["tasks"]:
            group = [p for p in pairs if p["task"] == task]
            if not group:
                continue
            # A boundary at256 ensures every late-layer batch is a fixed subset.
            chunks = [group[:256], group[256:]] if args.split == "confirmation" else [group]
            for fmt in protocol["formats"]:
                for chunk in chunks:
                    for start in range(0, len(chunk), args.batch_size):
                        batch = chunk[start:start + args.batch_size]
                        is_boxes = task.startswith("boxes_")
                        late = is_boxes and (args.split != "confirmation" or batch[0]["pair_index"] < 256)
                        layers = [31, 32, 33] if late else [31]
                        rec_items = [p["branches"][fmt]["recipient"] for p in batch]
                        don_items = [p["branches"][fmt]["donor"] for p in batch]
                        baseline, _, rec_info = engine.forward(rec_items)
                        donor_logits, donor_cache, don_info = engine.forward(don_items, layers)
                        for i, pair in enumerate(batch):
                            write(record(pair, fmt, "recipient", rec_items[i], baseline[i]))
                            write(record(pair, fmt, "donor", don_items[i], donor_logits[i]))
                        for layer in layers:
                            for name, offsets in protocol["interventions"]["position_sets"].items():
                                columns = [TAIL.index(x) for x in offsets]
                                logits, _, info = engine.forward(rec_items, patch=(layer, offsets, donor_cache[layer][:, columns, :]))
                                for i, pair in enumerate(batch):
                                    meta = patch_metadata(rec_items[i], don_items[i], info, don_info, offsets)
                                    write(record(pair, fmt, "patch", rec_items[i], logits[i], layer, name, pair["id"], meta))
                        del donor_cache
                        sink.flush()
                        if start == 0 or (start + len(batch)) % 128 == 0:
                            event("progress", task=task, format=fmt, last_pair=batch[-1]["pair_index"], records=total_records)
    final_hash = parameter_hash(engine.model)
    integrity = {"status": "PASS" if initial_hash == final_hash else "FAIL", "initial_parameter_sha256": initial_hash,
                 "final_parameter_sha256": final_hash, "records_sha256": sha(result_path),
                 "record_count": total_records, "execution_manifest_sha256": sha(result_dir / "execution_manifest.json"),
                 "runner_unchanged": sha(__file__) == manifest["runner_sha256"],
                 "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(), "completed_epoch": time.time()}
    if not integrity["runner_unchanged"]:
        integrity["status"] = "FAIL"
    validate_manifest()
    dump(result_dir / "integrity.json", integrity)
    assert integrity["status"] == "PASS"
    event("complete", records=total_records, integrity=integrity["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("smoke", "confirmation", "missing_payload"), required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    run(parser.parse_args())
