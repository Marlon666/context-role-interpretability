"""Fixed three-arm continuation on the original, grouped EPITOME split."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from engine import DualReadout, batch, predict, seed_all, state_hash

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
P = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
OLD = Path(P["old_root"])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]


def event(name, **kwargs):
    value = {"event": name, "time": time.time(), **kwargs}
    RESULTS.mkdir(exist_ok=True)
    dump(RESULTS / "status.json", value)
    with (RESULTS / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(value) + "\n")
    print(json.dumps(value), flush=True)


def encoded(rows):
    return {k: torch.tensor([r[k] for r in rows], dtype=torch.bool if k == "response_mask" else torch.long)
            for k in ("input_ids", "attention_mask", "response_mask")}


def data(split):
    natural = read_jsonl(ROOT / "data" / f"natural_{split}.jsonl")
    quartets = read_jsonl(ROOT / "data" / f"quartets_{split}.jsonl")
    cells = [r for q in quartets for r in q["rows"]]
    return {"natural": natural, "quartets": quartets, "cells": cells,
            "natural_enc": encoded(natural), "cells_enc": encoded(cells)}


def main_metrics(labels, logits):
    margin = logits[:, 1] - logits[:, 0]
    pred = margin > 0
    return {"n": len(labels), "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(labels, pred)), "auc": float(roc_auc_score(labels, margin)),
            "per_class_f1": f1_score(labels, pred, labels=[0, 1], average=None, zero_division=0).tolist()}


def quartet_metrics(quartets, margin):
    margin = np.asarray(margin).reshape(-1, 4)
    result = {}
    for policy in P["quartets"]["policies"]:
        ix = [i for i, q in enumerate(quartets) if q["policy"] == policy]
        x = margin[ix]
        interaction = x[:, 0] + x[:, 3] - x[:, 1] - x[:, 2]
        y = np.tile([1, 0, 0, 1], len(ix))
        result[policy] = {"n_quartets": len(ix), "quartet_accuracy": float(np.mean((interaction > 0) + .5 * (interaction == 0))),
                          "ties": int(np.sum(interaction == 0)), "mean_interaction": float(interaction.mean()),
                          "row_auc": float(roc_auc_score(y, x.reshape(-1)))}
    return result


def validate_preparation():
    m = json.loads((ROOT / "preparation_manifest.json").read_text(encoding="utf-8"))
    for key in ("source_hashes", "data_hashes"):
        for filename, expected in m[key].items():
            assert sha(filename) == expected, filename
    assert sha(ROOT / "preparation_audit.json") == m["audit_hash"]
    assert sha(ROOT / "lexical_baselines.json") == m["lexical_summary_hash"]
    return m


def make_schedule(seed, train):
    rng = np.random.default_rng(seed + 20261104)
    policy_ix = {p: np.asarray([i for i, q in enumerate(train["quartets"]) if q["policy"] == p])
                 for p in P["quartets"]["policies"]}
    rows = []
    main_queue, queues = [], {p: [] for p in policy_ix}
    for step in range(1, P["training"]["steps"] + 1):
        while len(main_queue) < P["training"]["main_batch_size"]:
            main_queue.extend(rng.permutation(len(train["natural"])).tolist())
        n = P["training"]["main_batch_size"]
        mains, main_queue = main_queue[:n], main_queue[n:]
        quads = []
        for policy, count in P["training"]["aux_policy_counts"].items():
            while len(queues[policy]) < count:
                queues[policy].extend(rng.permutation(policy_ix[policy]).tolist())
            quads.extend(queues[policy][:count])
            queues[policy] = queues[policy][count:]
        rows.append({"step": step, "main_indices": mains, "quartet_indices": quads,
                     "aux_cell_indices": [4 * q + cell for q in quads for cell in range(4)]})
    return rows


def frozen_sources():
    names = ["protocol.json", "preparation_manifest.json", "engine.py", "run_training.py",
             "causal_protocol.json", "source_channel.py"]
    return {name: sha(ROOT / name) for name in names}


def verify_execution_manifest():
    m = json.loads((RESULTS / "execution_manifest.json").read_text(encoding="utf-8"))
    assert frozen_sources() == m["sources"], "Frozen source changed"
    validate_preparation()
    for relative, expected in m["schedules"].items():
        assert sha(ROOT / relative) == expected, relative
    for name, expected in m["starting_checkpoints"].items():
        assert sha(name) == expected, name
    return m


def gradient_diagnostic(model, main_loss, aux_loss):
    # A fixed, small set, not a search for whichever parameters explain results.
    names = ["empathy_model.distilbert.transformer.layer.0.attention.q_lin.weight",
             "empathy_model.distilbert.transformer.layer.5.attention.q_lin.weight",
             "empathy_model.pre_classifier.weight"]
    named = dict(model.named_parameters())
    parameters = [named[n] for n in names]
    gm = torch.autograd.grad(main_loss, parameters, retain_graph=True, allow_unused=False)
    ga = torch.autograd.grad(aux_loss, parameters, retain_graph=True, allow_unused=False)
    result = {}
    for name, a, b in zip(names, gm, ga):
        a, b = a.detach().float().flatten(), b.detach().float().flatten()
        na, nb = a.norm(), b.norm()
        result[name] = {"main_norm": float(na), "aux_norm": float(nb),
                        "cosine": float(torch.dot(a, b) / (na * nb).clamp_min(1e-12))}
    return result


def fit_arm(seed, arm, train, dev, schedule, initial_hash):
    tag = f"{arm}_s{seed}"
    checkpoint = ROOT / "checkpoints" / f"{tag}.safetensors"
    if checkpoint.exists():
        raise RuntimeError(f"Refusing to overwrite completed checkpoint: {tag}")
    model = DualReadout(OLD / P["start_checkpoint_pattern"].format(seed=seed), seed).to("cuda")
    assert state_hash(model) == initial_hash
    cfg = P["training"]
    optimizer = torch.optim.AdamW([
        {"params": model.empathy_model.parameters(), "lr": cfg["encoder_preclassifier_empathy_head_learning_rate"]},
        {"params": model.membership.parameters(), "lr": cfg["new_auxiliary_head_learning_rate"]}],
        weight_decay=cfg["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, cfg["warmup_steps"], cfg["steps"])
    ymain = torch.tensor([r["label"] for r in train["natural"]], device="cuda")
    label_key = "shuffled_label" if arm == "shuffled_correspondence" else "correspondence_label"
    yaux = torch.tensor([r[label_key] for r in train["cells"]], device="cuda")
    logs, validations = [], []
    aux_before = {k: v.detach().cpu().clone() for k, v in model.membership.state_dict().items()}
    probe_names = ["distilbert.transformer.layer.0.attention.q_lin.weight",
                   "distilbert.transformer.layer.5.attention.q_lin.weight", "pre_classifier.weight", "classifier.weight"]
    params = dict(model.empathy_model.named_parameters())
    before = {n: params[n].detach().cpu().clone() for n in probe_names}
    start = time.time()
    event("training_start", tag=tag)
    for row in schedule:
        step = row["step"]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        main_ix, aux_ix = row["main_indices"], row["aux_cell_indices"]
        inputs = {k: torch.cat((train["natural_enc"][k][main_ix], train["cells_enc"][k][aux_ix])).to("cuda")
                  for k in ("input_ids", "attention_mask")}
        nmain = len(main_ix)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inputs)
            main_loss = F.cross_entropy(out["empathy"][:nmain].float(), ymain[main_ix])
            aux_loss = F.cross_entropy(out["membership"][nmain:].float(), yaux[aux_ix])
            loss = main_loss if arm == "main_only" else main_loss + cfg["auxiliary_weight"] * aux_loss
        diag = gradient_diagnostic(model, main_loss, aux_loss) if step in (1, 100, 200, 300, 400) else None
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"]))
        if arm == "main_only":
            assert all(p.grad is None for p in model.membership.parameters())
        optimizer.step()
        scheduler.step()
        logs.append({"step": step, "main_loss": float(main_loss.detach()), "aux_loss": float(aux_loss.detach()),
                     "combined_loss": float(loss.detach()), "gradient_norm_before_clip": grad_norm,
                     "gradient_diagnostic": diag, "learning_rates_after_step": scheduler.get_last_lr()})
        if step % 100 == 0:
            dp = predict(model, dev["natural_enc"])
            qp = predict(model, dev["cells_enc"])
            d = {"step": step, "main": main_metrics([r["label"] for r in dev["natural"]], dp["empathy_logits"]),
                 "auxiliary": quartet_metrics(dev["quartets"], np.diff(qp["membership_logits"], axis=1).ravel()),
                 "empathy_interaction": quartet_metrics(dev["quartets"], np.diff(qp["empathy_logits"], axis=1).ravel())}
            validations.append(d)
            dump(RESULTS / "training" / f"{tag}.json", {"complete": False, "training": logs, "dev": validations})
            event("training_progress", tag=tag, step=step, main_f1=d["main"]["macro_f1"], aux=d["auxiliary"])
    checkpoint.parent.mkdir(exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, checkpoint)
    changes = {n: float((params[n].detach().cpu() - before[n]).norm()) for n in probe_names}
    aux_unchanged = all(torch.equal(v.detach().cpu(), aux_before[k]) for k, v in model.membership.state_dict().items())
    assert all(x > 0 for x in changes.values()), "Expected substantive parameter updates"
    assert aux_unchanged == (arm == "main_only")
    result = {"complete": True, "seed": seed, "arm": arm, "steps": cfg["steps"], "training": logs, "dev": validations,
              "starting_state_hash": initial_hash, "final_state_hash": state_hash(model),
              "checkpoint_sha256": sha(checkpoint), "parameter_changes_l2": changes,
              "auxiliary_head_unchanged": aux_unchanged, "seconds": time.time() - start,
              "main_exposures": cfg["steps"] * cfg["main_batch_size"],
              "aux_exposures": cfg["steps"] * cfg["aux_batch_size"], "selected_on_test": False}
    dump(RESULTS / "training" / f"{tag}.json", result)
    event("training_complete", tag=tag, seconds=result["seconds"])
    del model, optimizer, scheduler, out, loss, main_loss, aux_loss
    gc.collect()
    torch.cuda.empty_cache()
    return checkpoint


def train_phase():
    validate_preparation()
    if (RESULTS / "execution_manifest.json").exists():
        raise RuntimeError("Execution exists; do not silently rerun or alter the experiment")
    train, dev = data("train"), data("val")
    schedules = {}
    for seed in P["seeds"]:
        path = ROOT / "schedules" / f"seed_{seed}.json"
        dump(path, make_schedule(seed, train))
        schedules[str(path.relative_to(ROOT))] = sha(path)
    checkpoints = {str(OLD / P["start_checkpoint_pattern"].format(seed=s) / "model.safetensors"):
                   sha(OLD / P["start_checkpoint_pattern"].format(seed=s) / "model.safetensors") for s in P["seeds"]}
    manifest = {"created_epoch": time.time(), "sources": frozen_sources(), "schedules": schedules,
                "starting_checkpoints": checkpoints, "torch": torch.__version__,
                "test_access_policy": "All9 final checkpoints locked before new test inference. Old test results/texts were already seen historically."}
    dump(RESULTS / "execution_manifest.json", manifest)
    outputs = {}
    for seed in P["seeds"]:
        initial = DualReadout(OLD / P["start_checkpoint_pattern"].format(seed=seed), seed)
        initial_hash = state_hash(initial)
        np.savez_compressed(RESULTS / f"initial_aux_s{seed}.npz",
                            **{k: v.detach().numpy() for k, v in initial.membership.state_dict().items()})
        del initial
        schedule = json.loads((ROOT / "schedules" / f"seed_{seed}.json").read_text(encoding="utf-8"))
        for arm in P["training"]["arms"]:
            verify_execution_manifest()
            cp = fit_arm(seed, arm, train, dev, schedule, initial_hash)
            outputs[f"{arm}_s{seed}"] = {"path": str(cp), "sha256": sha(cp)}
    dump(RESULTS / "final_checkpoint_manifest.json", {"locked_before_test_epoch": time.time(), "checkpoints": outputs,
                                                      "execution_manifest_sha256": sha(RESULTS / "execution_manifest.json")})
    event("all_training_complete", checkpoints=len(outputs))


def save_predictions(path, rows, prediction):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        for i, row in enumerate(rows):
            obj = {"id": row["id"], "empathy_logits": prediction["empathy_logits"][i].tolist(),
                   "membership_logits": prediction["membership_logits"][i].tolist()}
            f.write(json.dumps(obj, separators=(",", ":")) + "\n")


def evaluate_phase():
    from source_channel import run_source_channel
    verify_execution_manifest()
    locked = json.loads((RESULTS / "final_checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert len(locked["checkpoints"]) == 9
    for cp in locked["checkpoints"].values():
        assert sha(cp["path"]) == cp["sha256"]
    splits = {s: data(s) for s in ("train", "val", "test")}
    tokenizer = AutoTokenizer.from_pretrained(OLD / "models" / P["model"], local_files_only=True)
    (RESULTS / "predictions").mkdir(exist_ok=True)
    (RESULTS / "mechanism").mkdir(exist_ok=True)
    hashes, summaries, model_hashes = {}, {}, {}
    test_started = time.time()
    dump(RESULTS / "evaluation_start.json", {"epoch": test_started, "final_checkpoint_manifest_sha256": sha(RESULTS / "final_checkpoint_manifest.json")})
    for seed in P["seeds"]:
        for arm in ("initial", *P["training"]["arms"]):
            tag = f"{arm}_s{seed}"
            model = DualReadout(OLD / P["start_checkpoint_pattern"].format(seed=seed), seed)
            if arm != "initial":
                model.load_state_dict(load_file(locked["checkpoints"][tag]["path"]))
            model.to("cuda").eval()
            before = state_hash(model)
            event("evaluation_start", tag=tag)
            features = {}
            for split in (("train", "val", "test") if arm == "initial" else ("val", "test")):
                d = splits[split]
                natural = predict(model, d["natural_enc"])
                pairs = predict(model, d["cells_enc"], return_features=(arm == "initial"))
                paths = [RESULTS / "predictions" / f"{tag}_{split}_natural.jsonl",
                         RESULTS / "predictions" / f"{tag}_{split}_correspondence.jsonl"]
                save_predictions(paths[0], d["natural"], natural)
                save_predictions(paths[1], d["cells"], pairs)
                for path in paths:
                    hashes[str(path.relative_to(ROOT))] = sha(path)
                summaries[f"{tag}_{split}"] = {"main": main_metrics([r["label"] for r in d["natural"]], natural["empathy_logits"]),
                    "auxiliary": quartet_metrics(d["quartets"], np.diff(pairs["membership_logits"], axis=1).ravel()),
                    "empathy_interaction": quartet_metrics(d["quartets"], np.diff(pairs["empathy_logits"], axis=1).ravel())}
                if arm == "initial":
                    features[split] = pairs["features"]
            if arm == "initial":
                feature_path = RESULTS / f"frozen_features_s{seed}.npz"
                np.savez_compressed(feature_path, **features)
                hashes[str(feature_path.relative_to(ROOT))] = sha(feature_path)
                y = [r["correspondence_label"] for r in splits["train"]["cells"]]
                candidates, best = [], None
                for c in P["baselines"]["frozen_encoder_probe"]["C_grid"]:
                    probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, random_state=seed))
                    probe.fit(features["train"], y)
                    dev_margin = probe.decision_function(features["val"])
                    metric = quartet_metrics(splits["val"]["quartets"], dev_margin)
                    value = np.mean([v["quartet_accuracy"] for v in metric.values()])
                    candidates.append({"C": c, "validation": metric, "validation_margins": dev_margin.tolist()})
                    if best is None or value > best[0]:
                        best = (value, c, probe)
                probe_outputs = {}
                for split in ("val", "test"):
                    margin = best[2].decision_function(features[split])
                    probe_outputs[split] = {"ids": [r["id"] for r in splits[split]["cells"]], "margins": margin.tolist(),
                                            "metrics": quartet_metrics(splits[split]["quartets"], margin)}
                scaler, clf = best[2].steps[0][1], best[2].steps[1][1]
                probe_path = RESULTS / f"frozen_probe_s{seed}.json"
                dump(probe_path, {"selected_C": best[1], "candidates": candidates, "predictions": probe_outputs,
                     "coefficients": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(),
                     "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist()})
                hashes[str(probe_path.relative_to(ROOT))] = sha(probe_path)
            mech = run_source_channel(model, splits["test"]["natural_enc"], [r["id"] for r in splits["test"]["natural"]],
                                      cls_token_id=tokenizer.cls_token_id, sep_token_id=tokenizer.sep_token_id)
            # Arrays remain compact; row metadata and engineering checks are JSON.
            arrays = {f"{condition}__{head}": np.asarray(value) for condition, prediction in mech["predictions"].items()
                      for head, value in prediction.items()}
            path = RESULTS / "mechanism" / f"{tag}.npz"
            np.savez_compressed(path, **arrays)
            metadata = {k: v for k, v in mech.items() if k != "predictions"}
            dump(RESULTS / "mechanism" / f"{tag}.json", metadata)
            hashes[str(path.relative_to(ROOT))] = sha(path)
            metadata_path = RESULTS / "mechanism" / f"{tag}.json"
            hashes[str(metadata_path.relative_to(ROOT))] = sha(metadata_path)
            after = state_hash(model)
            assert after == before
            model_hashes[tag] = {"before": before, "after": after, "identical": True}
            event("evaluation_complete", tag=tag, test=summaries[f"{tag}_test"])
            del model, features
            gc.collect()
            torch.cuda.empty_cache()
    verify_execution_manifest()
    dump(RESULTS / "descriptive_summary.json", summaries)
    hashes["results/descriptive_summary.json"] = sha(RESULTS / "descriptive_summary.json")
    dump(RESULTS / "integrity.json", {"status": "PASS", "completed_epoch": time.time(), "prediction_hashes": hashes,
                                      "all9_checkpoints_locked_before_test": locked["locked_before_test_epoch"] < test_started,
                                      "parameters_unchanged_during_evaluation": True, "models_evaluated": 12,
                                      "model_state_hashes": model_hashes})
    event("study_complete", models=12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train", "evaluate"), required=True)
    args = parser.parse_args()
    if args.phase == "train":
        train_phase()
    else:
        evaluate_phase()
