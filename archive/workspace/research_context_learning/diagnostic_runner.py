"""TRAIN/DEV-only learning adequacy diagnostics. Never opens a TEST data file.

No edits to the frozen fusion study; only its engine class and fixed checkpoints
are read. All three diagnostics have fixed final steps, not selected test models.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.util
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import DistilBertModel, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FUSION = ROOT.parent / "research_context_fusion"
ALLOWED_SPLITS = ("train", "val")
spec = importlib.util.spec_from_file_location("frozen_fusion_engine", FUSION / "engine.py")
fusion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fusion)


def protocol():
    return json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8*1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def event(name, **kw):
    out = dict(event=name, epoch=time.time(), **kw)
    dump(RESULTS / "status.json", out)
    with (RESULTS / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(out)+"\n")
    print(json.dumps(out), flush=True)


def load_data(split, with_encoding=True):
    if split not in ALLOWED_SPLITS:
        raise ValueError("This diagnostic may load TRAIN or VAL only")
    data_root = Path(protocol()["data_root"])
    def read(kind):
        with (data_root / f"{kind}_{split}.jsonl").open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    natural, quartets = read("natural"), read("quartets")
    out = dict(natural=natural, quartets=quartets, cells=[r for q in quartets for r in q["rows"]])
    if with_encoding:
        with np.load(ROOT / "data" / f"{split}_encoded.npz", allow_pickle=False) as archive:
            for kind in ("natural", "cells"):
                out[kind+"_enc"] = {k.split("__", 1)[1]: torch.from_numpy(archive[k].copy()) for k in archive.files if k.startswith(kind+"__")}
    return out


def schedule_quartets(n, steps, batch_quartets, seed):
    rng = np.random.default_rng(seed)
    queue, rows = [], []
    for step in range(1, steps+1):
        while len(queue) < batch_quartets:
            queue.extend(rng.permutation(n).tolist())
        chosen, queue = queue[:batch_quartets], queue[batch_quartets:]
        rows.append(dict(step=step, quartet_indices=chosen, cell_indices=[4*q+i for q in chosen for i in range(4)]))
    return rows


def schedule_policies(quartets, steps, counts, seed):
    rng = np.random.default_rng(seed)
    indices = {policy: np.array([i for i, q in enumerate(quartets) if q["policy"] == policy]) for policy in ("random", "hard")}
    queues, rows = {policy: [] for policy in indices}, []
    for step in range(1, steps+1):
        chosen = []
        for policy in ("random", "hard"):
            count = counts[policy]
            while len(queues[policy]) < count:
                queues[policy].extend(rng.permutation(indices[policy]).tolist())
            chosen.extend(queues[policy][:count])
            queues[policy] = queues[policy][count:]
        rows.append(dict(step=step, quartet_indices=chosen, cell_indices=[4*q+i for q in chosen for i in range(4)]))
    return rows


def source_hashes():
    return {str(path): sha(path) for path in (ROOT / "protocol.json", Path(__file__), FUSION / "engine.py")}


def prepare():
    p = protocol()
    manifest_path = ROOT / "data" / "manifest.json"
    if manifest_path.exists():
        raise RuntimeError("Refusing to overwrite a frozen learning diagnostic")
    ROOT.joinpath("data").mkdir(exist_ok=True)
    inputs, outputs = {}, {}
    for split in ALLOWED_SPLITS:
        d = load_data(split, with_encoding=False)
        arrays = {}
        for kind in ("natural", "cells"):
            for k, value in fusion.prepare_encoded(d[kind]).items():
                arrays[f"{kind}__{k}"] = value.numpy()
        path = ROOT / "data" / f"{split}_encoded.npz"
        np.savez_compressed(path, **arrays)
        outputs[str(path)] = sha(path)
        for kind in ("natural", "quartets"):
            source = Path(p["data_root"]) / f"{kind}_{split}.jsonl"
            inputs[str(source)] = sha(source)
        if split == "train":
            chosen = []
            for policy in ("random", "hard"):
                eligible = [i for i, q in enumerate(d["quartets"]) if q["policy"] == policy]
                ranked = sorted(eligible, key=lambda i: (hashlib.sha256(("context_learning_memorization|"+d["quartets"][i]["id"]).encode()).hexdigest(), d["quartets"][i]["id"]))
                chosen.extend(ranked[:32])
            selected = [d["quartets"][i] for i in chosen]
            groups = {policy: {g for q in selected if q["policy"] == policy for g in q["source_groups"]} for policy in ("random", "hard")}
            subset = dict(quartet_indices=chosen, quartet_ids=[q["id"] for q in selected],
                          cell_indices=[4*q+i for q in chosen for i in range(4)],
                          n_quartets=64, n_unique_source_groups=len(groups["random"] | groups["hard"]),
                          cross_policy_group_overlap=sorted(groups["random"] & groups["hard"]),
                          selection="SHA256('context_learning_memorization|'+quartet_id), first32 within each TRAIN policy; no labels or predictions used")
            path = ROOT / "data" / "memorization_subset.json"
            dump(path, subset)
            outputs[str(path)] = sha(path)
            schedules = {
                "memorization": schedule_policies(selected, 1000, {"random": 2, "hard": 2}, 20261107+17),
                "frozen_mlp": schedule_policies(d["quartets"], 2000, {"random": 16, "hard": 16}, 20261108+17)}
            for name, schedule in schedules.items():
                path = ROOT / "data" / f"{name}_schedule.json"
                dump(path, schedule)
                outputs[str(path)] = sha(path)
    for seed in (17, 29, 43):
        path = FUSION / "checkpoints" / f"context_CE_plus_correspondence_s{seed}.safetensors"
        inputs[str(path)] = sha(path)
        history = FUSION / "results" / "training" / f"context_CE_plus_correspondence_s{seed}.json"
        inputs[str(history)] = sha(history)
    base = Path(p["pretrained_path"]) / "model.safetensors"
    inputs[str(base)] = sha(base)
    dump(manifest_path, dict(schema="learning-adequacy-manifest-v1", created_epoch=time.time(),
                            source_hashes=source_hashes(), input_hashes=inputs, output_hashes=outputs,
                            allowed_data_splits=list(ALLOWED_SPLITS), test_data_opened=False,
                            memorization_subset=subset,
                            initialization="Memorization continues fixed fusion auxiliary seed17; feature MLP uses independent frozen FOUNDATION encoder, not a trained auxiliary encoder"))
    print(json.dumps(dict(status="PREPARED_CPU_ONLY", selected_quartets=64, natural_splits=["train", "val"],
                          source_group_overlap=subset["cross_policy_group_overlap"], manifest_sha256=sha(manifest_path))))


def validate():
    m = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert m["source_hashes"] == source_hashes()
    for kind in ("input_hashes", "output_hashes"):
        for path, expected in m[kind].items():
            assert sha(path) == expected, path
    return m


def metrics(quartets, logits):
    logits = np.asarray(logits, dtype=np.float64)
    score = (logits[:, 1]-logits[:, 0]).reshape(-1, 4)
    results = {}
    for policy in ("random", "hard"):
        index = [i for i, q in enumerate(quartets) if q["policy"] == policy]
        x = score[index]
        y = np.tile([1, 0, 0, 1], len(index))
        interaction = (x[:, 0]-x[:, 2])-(x[:, 1]-x[:, 3])
        row_margin = x.ravel()
        results[policy] = dict(n_quartets=len(index), quartet_accuracy=float(np.mean((interaction > 0)+.5*(interaction == 0))),
            row_accuracy=float(np.mean((row_margin > 0) == y)), row_auc=float(roc_auc_score(y, row_margin)),
            row_ce=float(np.logaddexp(0, -(2*y-1)*row_margin).mean()), ties=int((interaction == 0).sum()),
            mean_interaction=float(interaction.mean()))
    return results


def natural_metrics(rows, logits):
    y = np.array([r["label"] for r in rows])
    score = logits[:, 1]-logits[:, 0]
    return dict(n=len(y), macro_f1=float(f1_score(y, score > 0, average="macro", zero_division=0)),
                accuracy=float(accuracy_score(y, score > 0)), auc=float(roc_auc_score(y, score)),
                ce=float(np.logaddexp(0, -(2*y-1)*score).mean()))


def write_predictions(path, rows, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            obj = {"id": row["id"], **{k: value[i].tolist() for k, value in predictions.items()}}
            f.write(json.dumps(obj, separators=(",", ":"))+"\n")


def existing_model(seed):
    model = fusion.FusionModel(protocol()["pretrained_path"], seed, 1)
    model.load_state_dict(load_file(FUSION / "checkpoints" / f"context_CE_plus_correspondence_s{seed}.safetensors"))
    return model.to("cuda")


def score_model(model, data, tag):
    out = {}
    for split, d in data.items():
        assert split in ALLOWED_SPLITS
        main = fusion.predict(model, d["natural_enc"])
        auxiliary = fusion.predict(model, d["cells_enc"])
        write_predictions(RESULTS / "predictions" / f"{tag}_{split}_natural.jsonl", d["natural"], main)
        write_predictions(RESULTS / "predictions" / f"{tag}_{split}_correspondence.jsonl", d["cells"], auxiliary)
        out[split] = dict(main=natural_metrics(d["natural"], main["empathy_logits"]),
                          correspondence=metrics(d["quartets"], auxiliary["membership_logits"]))
    return out


def evaluate_existing():
    validate()
    data = {s: load_data(s) for s in ALLOWED_SPLITS}
    result = {}
    for seed in (17, 29, 43):
        tag = f"existing_s{seed}"
        event("existing_start", tag=tag)
        model = existing_model(seed).eval()
        before = fusion.state_hash(model)
        result[str(seed)] = score_model(model, data, tag)
        assert fusion.state_hash(model) == before
        result[str(seed)]["evaluation_state_hash"] = before
        result[str(seed)]["train_minus_val_correspondence"] = {
            policy: {metric: result[str(seed)]["train"]["correspondence"][policy][metric]-result[str(seed)]["val"]["correspondence"][policy][metric]
                     for metric in ("quartet_accuracy", "row_accuracy", "row_auc", "row_ce")}
            for policy in ("random", "hard")}
        history = json.loads((FUSION / "results" / "training" / f"context_CE_plus_correspondence_s{seed}.json").read_text(encoding="utf-8"))
        result[str(seed)]["original_training"] = dict(steps=history["steps"], main_exposures=history["main_exposures"],
             aux_cell_exposures=history["aux_exposures"], main_approx_epochs=history["main_exposures"]/len(data["train"]["natural"]),
             aux_approx_epochs=history["aux_exposures"]/len(data["train"]["cells"]),
             loss_windows=[dict(first_step=start+1, last_step=start+100,
                 main_loss=float(np.mean([r["main_loss"] for r in history["training"][start:start+100]])),
                 aux_loss=float(np.mean([r["aux_loss"] for r in history["training"][start:start+100]]))) for start in (0, 100, 200, 300)])
        event("existing_complete", tag=tag)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    dump(RESULTS / "existing_summary.json", result)


def memorize():
    validate()
    train, dev = load_data("train"), load_data("val")
    selected = json.loads((ROOT / "data" / "memorization_subset.json").read_text(encoding="utf-8"))
    schedule = json.loads((ROOT / "data" / "memorization_schedule.json").read_text(encoding="utf-8"))
    quartets = [train["quartets"][i] for i in selected["quartet_indices"]]
    rows = [r for q in quartets for r in q["rows"]]
    encoded = {k: v[selected["cell_indices"]] for k, v in train["cells_enc"].items()}
    model = existing_model(17)
    before, frozen_before, empathy_before = fusion.state_hash(model), fusion.state_hash(model.context_encoder), fusion.state_hash(model.classifier)
    dev_initial = score_model(model, {"val": dev}, "memorization_initial_s17")
    optimizer = torch.optim.AdamW([
        dict(params=model.response_encoder.parameters(), lr=2e-5),
        dict(params=[p for name, p in model.named_parameters() if not name.startswith(("response_encoder.", "context_encoder."))], lr=1e-3)], weight_decay=.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, 100, 1000)
    labels = torch.tensor([r["correspondence_label"] for r in rows], device="cuda")
    curve, logs = [], []
    def evaluate(step):
        scores = fusion.predict(model, encoded)
        write_predictions(RESULTS / "memorization" / f"step_{step:04d}.jsonl", rows, scores)
        result = dict(step=step, correspondence=metrics(quartets, scores["membership_logits"]))
        curve.append(result)
        event("memorization_curve", **result)
    evaluate(0)
    for item in schedule:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ix = item["cell_indices"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(**fusion.batch(encoded, ix))
            loss = F.cross_entropy(output["membership"].float(), labels[ix])
        loss.backward()
        assert all(p.grad is None for p in model.classifier.parameters())
        assert all(p.grad is None for p in model.context_encoder.parameters())
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        optimizer.step()
        scheduler.step()
        logs.append(dict(step=item["step"], row_ce=float(loss.detach()), gradient_norm_before_clip=norm))
        if item["step"] in (100, 250, 500, 1000):
            evaluate(item["step"])
            dump(RESULTS / "memorization_progress.json", dict(curve=curve, training=logs))
    assert fusion.state_hash(model.context_encoder) == frozen_before
    assert fusion.state_hash(model.classifier) == empathy_before
    cp = ROOT / "checkpoints" / "memorization_s17_step1000.safetensors"
    cp.parent.mkdir(exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, cp)
    dev_final = score_model(model, {"val": dev}, "memorization_final_s17")
    indicators = {policy: curve[-1]["correspondence"][policy]["row_accuracy"] >= .95 and curve[-1]["correspondence"][policy]["quartet_accuracy"] >= .95
                  for policy in ("random", "hard")}
    dump(RESULTS / "memorization_summary.json", dict(curve=curve, training=logs, dev_initial=dev_initial, dev_final=dev_final,
        initial_state_hash=before, final_state_hash=fusion.state_hash(model), context_encoder_hash=frozen_before,
        empathy_classifier_unchanged=True, shared_encoder_and_preclassifier_can_drift=True,
        checkpoint_sha256=sha(cp), steps=1000, auxiliary_cell_exposures=16000,
        fitting_indicator=dict(per_policy=indicators, both_policies=all(indicators.values()), threshold="Final row accuracy>=.95 AND quartet accuracy>=.95 in each policy"),
        scope="Capacity/optimization check on64TRAINquartets only; no generalization claim and no checkpoint selection"))
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def extract_mean_features(model, encoded, batch_size=32):
    result = {"response_mean": [], "context_mean": []}
    fallback = {"response": 0, "context": 0}
    fixture = {"indices": np.arange(min(8, len(encoded["response_input_ids"])), dtype=np.int64)}
    model.eval()
    for start in range(0, len(encoded["response_input_ids"]), batch_size):
        for segment in ("response", "context"):
            ids = encoded[segment+"_input_ids"][start:start+batch_size].to("cuda")
            attention = encoded[segment+"_attention_mask"][start:start+batch_size].to("cuda")
            hidden = model(input_ids=ids, attention_mask=attention, return_dict=True).last_hidden_state.float()
            positions = torch.arange(ids.shape[1], device=ids.device)[None]
            body = (positions >= 1) & (positions < attention.sum(1, keepdim=True)-1)
            count = body.sum(1)
            mean = (hidden*body[..., None]).sum(1)/count.clamp_min(1)[:, None]
            mean[count == 0] = hidden[count == 0, 0]
            fallback[segment] += int((count == 0).sum())
            result[segment+"_mean"].append(mean.cpu().numpy())
            if start == 0:
                n = len(fixture["indices"])
                for key, tensor in (("hidden", hidden), ("input_ids", ids), ("attention_mask", attention), ("body_mask", body), ("pooled_mean", mean)):
                    fixture[segment+"_"+key] = tensor[:n].cpu().numpy()
    return {k: np.concatenate(v) for k, v in result.items()}, fallback, fixture


def features(u, v):
    return np.concatenate([u, v, np.abs(u-v), u*v], axis=1).astype(np.float32)


class MatchingMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(3072, 256)
        self.output = nn.Linear(256, 2)
    def forward(self, x):
        return self.output(torch.relu(self.hidden(x)))


@torch.inference_mode()
def predict_mlp(model, x, batch_size=512):
    model.eval()
    return torch.cat([model(x[i:i+batch_size]) for i in range(0, len(x), batch_size)]).float().cpu().numpy()


def frozen_mlp():
    validate()
    p = protocol()
    data = {s: load_data(s) for s in ALLOWED_SPLITS}
    foundation = DistilBertModel.from_pretrained(p["pretrained_path"], local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
    foundation.requires_grad_(False)
    before = fusion.state_hash(foundation)
    matrices, feature_metadata = {}, {}
    for split, d in data.items():
        means, fallback, fixture = extract_mean_features(foundation, d["cells_enc"])
        path = ROOT / "features" / f"{split}.npz"
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **means)
        fixture_path = ROOT / "features" / f"{split}_pooling_fixture.npz"
        np.savez_compressed(fixture_path, **fixture)
        dump(path.with_suffix(".json"), dict(ids=[r["id"] for r in d["cells"]], fallback=fallback,
             foundation_state_hash=before, feature_dtype="float32", pooling="Body positions only, excluding structural CLS/SEP and pads; empty body falls back to CLS"))
        feature_metadata[split] = dict(feature_sha256=sha(path), fallback=fallback, pooling_fixture_sha256=sha(fixture_path),
                                       pooling_fixture_indices=fixture["indices"].tolist())
        matrices[split] = features(means["response_mean"], means["context_mean"])
    assert fusion.state_hash(foundation) == before
    del foundation
    gc.collect()
    torch.cuda.empty_cache()
    center = matrices["train"].astype(np.float64).mean(0)
    scale = matrices["train"].astype(np.float64).std(0)
    scale[scale < 1e-6] = 1.
    np.savez_compressed(ROOT / "features" / "train_scaler.npz", center=center, scale=scale)
    x = {s: torch.from_numpy(((a-center)/scale).astype(np.float32)).to("cuda") for s, a in matrices.items()}
    labels = torch.tensor([r["correspondence_label"] for r in data["train"]["cells"]], device="cuda")
    fusion.seed_all(17)
    model = MatchingMLP().to("cuda")
    initial_hash = fusion.state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    schedule = json.loads((ROOT / "data" / "frozen_mlp_schedule.json").read_text(encoding="utf-8"))
    curve, logs = [], []
    def evaluate(step):
        result = dict(step=step, splits={})
        for split, d in data.items():
            logits = predict_mlp(model, x[split])
            write_predictions(RESULTS / "frozen_mlp" / f"step_{step:04d}_{split}.jsonl", d["cells"], {"membership_logits": logits})
            result["splits"][split] = metrics(d["quartets"], logits)
        curve.append(result)
        checkpoint = ROOT / "checkpoints" / f"frozen_mlp_s17_step{step:04d}.safetensors"
        checkpoint.parent.mkdir(exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, checkpoint)
        result["checkpoint_sha256"] = sha(checkpoint)
        event("frozen_mlp_curve", **result)
    evaluate(0)
    for item in schedule:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ix = item["cell_indices"]
        loss = F.cross_entropy(model(x["train"][ix]), labels[ix])
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        optimizer.step()
        logs.append(dict(step=item["step"], row_ce=float(loss.detach()), gradient_norm_before_clip=norm))
        if item["step"] in (400, 1000, 2000):
            evaluate(item["step"])
            dump(RESULTS / "frozen_mlp_progress.json", dict(curve=curve, training=logs))
    cp = ROOT / "checkpoints" / "frozen_mlp_s17_step2000.safetensors"
    cp.parent.mkdir(exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, cp)
    indicators = {policy: curve[-1]["splits"]["val"][policy]["quartet_accuracy"] >= .75 for policy in ("random", "hard")}
    dump(RESULTS / "frozen_mlp_summary.json", dict(curve=curve, training=logs, feature_metadata=feature_metadata,
        foundation_state_hash_unchanged=before, initial_mlp_state_hash=initial_hash, final_mlp_state_hash=fusion.state_hash(model),
        checkpoint_sha256=sha(cp), scaler_sha256=sha(ROOT / "features/train_scaler.npz"),
        steps=2000, auxiliary_quartet_exposures=64000, auxiliary_cell_exposures=256000,
        learning_indicator=dict(per_policy=indicators, both_policies=all(indicators.values()), threshold="Final DEV quartet accuracy>=.75 in both policies"),
        encoder_implementation="One immutable foundation encoder reused for both independent inputs; equivalent to two identical frozen eval copies, with no cross-segment state mixing",
        scope="Frozen foundation feature readability/correspondence generalization only; no empathy head training or context-utility claim; final step2000 fixed"))
    del model, optimizer, x
    gc.collect()
    torch.cuda.empty_cache()


def finalize():
    validate()
    expected = [RESULTS / name for name in ("existing_summary.json", "memorization_summary.json", "frozen_mlp_summary.json")]
    for path in expected:
        assert path.is_file(), path
    hashes = {}
    for directory in (RESULTS, ROOT / "features", ROOT / "checkpoints"):
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.name not in ("integrity.json", "status.json", "events.jsonl") and path.suffix in (".json", ".jsonl", ".npz", ".safetensors"):
                hashes[str(path.relative_to(ROOT))] = sha(path)
    dump(RESULTS / "integrity.json", dict(status="PASS", completed_epoch=time.time(),
         manifest_sha256=sha(ROOT / "data/manifest.json"), output_hashes=hashes,
         data_splits_used=list(ALLOWED_SPLITS), test_data_loaded=False, fixed_final_steps=True,
         statement="Independent CPU verification remains required; these diagnostics do not establish empathy understanding"))
    event("diagnostics_complete")


def self_check():
    a = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
    b = np.array([[4., 2.], [1., 5.]], dtype=np.float32)
    out = features(a, b)
    assert np.array_equal(out[:, :2], a) and np.array_equal(out[:, 2:4], b)
    assert np.array_equal(out[:, 4:6], np.abs(a-b)) and np.array_equal(out[:, 6:], a*b)
    q = [dict(policy=p) for p in ("random", "hard")]
    logits = np.column_stack([np.zeros(8), [3, 8, 5, 10]*2])
    m = metrics(q, logits)
    assert all(v["quartet_accuracy"] == .5 and v["ties"] == 1 for v in m.values())
    schedule = schedule_quartets(64, 1000, 4, 20261124)
    assert len(schedule) == 1000 and all(len(r["cell_indices"]) == 16 for r in schedule)
    balanced = schedule_policies([dict(policy=p) for p in ("random", "hard") for _ in range(32)], 1000, {"random": 2, "hard": 2}, 20261124)
    assert all(sum(i < 32 for i in r["quartet_indices"]) == 2 for r in balanced)
    assert set(ALLOWED_SPLITS) == {"train", "val"}
    return dict(status="PASS", checks=9, gpu_loaded=False, model_weights_loaded=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "evaluate_existing", "memorize", "frozen_mlp", "finalize", "all"))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check()))
    elif args.phase == "prepare":
        prepare()
    elif args.phase == "evaluate_existing":
        evaluate_existing()
    elif args.phase == "memorize":
        memorize()
    elif args.phase == "frozen_mlp":
        frozen_mlp()
    elif args.phase == "finalize":
        finalize()
    elif args.phase == "all":
        evaluate_existing()
        memorize()
        frozen_mlp()
        finalize()
    else:
        parser.error("Specify --phase or --self-check")
