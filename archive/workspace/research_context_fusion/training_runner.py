"""Fixed, isolated three-arm dual-encoder study; no imports from earlier runners."""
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import get_linear_schedule_with_warmup
from engine import (FusionModel, batch, blind_contribution, deterministic_random, predict,
                    predict_condition, prepare_encoded, self_check, state_hash)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONDITIONS = ("baseline", "gate0", "random_norm_101", "random_norm_202", "blind_context_mean", "uniform_context", "restore_original", "baseline_replay")
ARMS = ("response_only", "context_CE", "context_CE_plus_correspondence")


def protocol():
    return json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for x in iter(lambda: f.read(8*1024*1024), b""):
            h.update(x)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def event(name, **kwargs):
    value = dict(event=name, epoch=time.time(), **kwargs)
    dump(RESULTS / "status.json", value)
    with (RESULTS / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(value)+"\n")
    print(json.dumps(value), flush=True)


def load_data(split, encoded=True):
    p = protocol()
    data_root = Path(p["data_root"])
    natural = read_jsonl(data_root / f"natural_{split}.jsonl")
    quartets = read_jsonl(data_root / f"quartets_{split}.jsonl")
    result = dict(natural=natural, quartets=quartets, cells=[r for q in quartets for r in q["rows"]])
    if encoded:
        with np.load(ROOT / "data" / f"{split}_encoded.npz", allow_pickle=False) as archive:
            for kind in ("natural", "cells"):
                result[kind+"_enc"] = {k.split("__", 1)[1]: torch.from_numpy(archive[k].copy()) for k in archive.files if k.startswith(kind+"__")}
    return result


def make_schedule(seed, train, cfg):
    rng = np.random.default_rng(seed+20261104)
    policy_ix = {p: np.array([i for i, q in enumerate(train["quartets"]) if q["policy"] == p]) for p in ("random", "hard")}
    main_queue, queues, rows = [], {p: [] for p in policy_ix}, []
    for step in range(1, cfg["steps"]+1):
        while len(main_queue) < cfg["main_batch_size"]:
            main_queue.extend(rng.permutation(len(train["natural"])).tolist())
        n = cfg["main_batch_size"]
        main, main_queue = main_queue[:n], main_queue[n:]
        quads = []
        for policy, count in cfg["aux_policy_counts"].items():
            while len(queues[policy]) < count:
                queues[policy].extend(rng.permutation(policy_ix[policy]).tolist())
            quads.extend(queues[policy][:count])
            queues[policy] = queues[policy][count:]
        rows.append(dict(step=step, main_indices=main, quartet_indices=quads,
                         aux_cell_indices=[4*q+i for q in quads for i in range(4)]))
    return rows


def prepare_phase():
    p = protocol()
    path = ROOT / "data" / "prepared_manifest.json"
    if path.exists():
        raise RuntimeError("Preparation already exists; refusing silent replacement")
    ROOT.joinpath("data").mkdir(exist_ok=True)
    inputs, outputs, counts = {}, {}, {}
    for split in ("train", "val", "test"):
        d = load_data(split, encoded=False)
        arrays = {}
        for kind, rows in (("natural", d["natural"]), ("cells", d["cells"])):
            encoded = prepare_encoded(rows)
            for k, value in encoded.items():
                arrays[f"{kind}__{k}"] = value.numpy()
            for row_index, row in enumerate(rows):
                for segment in ("response", "context"):
                    body = [v for v, m in zip(row["input_ids"], row[segment+"_mask"]) if m]
                    size = int(encoded[segment+"_attention_mask"][row_index].sum())
                    assert encoded[segment+"_input_ids"][row_index, 1:size-1].tolist() == body
            counts[f"{split}_{kind}"] = len(rows)
        encoded_path = ROOT / "data" / f"{split}_encoded.npz"
        np.savez_compressed(encoded_path, **arrays)
        outputs[str(encoded_path.relative_to(ROOT))] = sha(encoded_path)
        for kind in ("natural", "quartets"):
            source = Path(p["data_root"]) / f"{kind}_{split}.jsonl"
            inputs[str(source)] = sha(source)
        index = {r["pair"]: i for i, r in enumerate(d["natural"])}
        for policy in ("random", "hard"):
            pairs = []
            for q in d["quartets"]:
                if q["policy"] != policy:
                    continue
                for i in (0, 1):
                    recipient, donor = q["source_pair_ids"][i], q["source_pair_ids"][1-i]
                    pairs.append(dict(recipient_index=index[recipient], donor_index=index[donor],
                                      recipient_id=d["natural"][index[recipient]]["id"], donor_context_pair_id=donor,
                                      quartet_id=q["id"], recipient_cell=[i, i], donor_context_cell=[1-i, i]))
            pairs.sort(key=lambda r: r["recipient_index"])
            assert len({r["recipient_id"] for r in pairs}) == len(pairs)
            donor_path = ROOT / "data" / f"donors_{split}_{policy}.json"
            dump(donor_path, dict(policy=policy, split=split, rows=pairs, labels="No invented counterfactual empathy labels"))
            outputs[str(donor_path.relative_to(ROOT))] = sha(donor_path)
        if split == "train":
            used, blind = set(), []
            ranked = sorted(range(len(d["natural"])), key=lambda i: (hashlib.sha256(("fusion_blind_context|"+d["natural"][i]["pair"]).encode()).hexdigest(), d["natural"][i]["pair"]))
            for i in ranked:
                if d["natural"][i]["group"] not in used:
                    blind.append(i)
                    used.add(d["natural"][i]["group"])
                if len(blind) == 8:
                    break
            blind_records = [{"index": i, "id": d["natural"][i]["id"], "pair": d["natural"][i]["pair"],
                              "group": d["natural"][i]["group"], "context_length": d["natural"][i]["context_length"]} for i in blind]
            for seed in p["seeds"]:
                schedule_path = ROOT / "schedules" / f"seed_{seed}.json"
                dump(schedule_path, make_schedule(seed, d, p["training"]))
                outputs[str(schedule_path.relative_to(ROOT))] = sha(schedule_path)
    dump(path, dict(schema="fusion-preparation-v1", created_epoch=time.time(), input_hashes=inputs,
                    output_hashes=outputs, counts=counts, blind_train_contexts=blind_records,
                    token_audit="All separate body token IDs exactly equal original visible masked IDs; no retokenization or additional words",
                    source_hashes={name: sha(ROOT/name) for name in ("engine.py", "training_runner.py", "protocol.json", "causal_protocol.json")},
                    self_check=self_check()))
    print(json.dumps(dict(status="PREPARED_CPU_ONLY", counts=counts, blind_ids=[r["id"] for r in blind_records])))


def validate_preparation():
    manifest = json.loads((ROOT / "data" / "prepared_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["source_hashes"].items():
        assert sha(ROOT/name) == expected, name
    for path, expected in manifest["input_hashes"].items():
        assert sha(path) == expected, path
    for path, expected in manifest["output_hashes"].items():
        assert sha(ROOT/path) == expected, path
    return manifest


def main_metrics(rows, logits):
    y = np.array([r["label"] for r in rows])
    margin = logits[:, 1]-logits[:, 0]
    pred = margin > 0
    return dict(n=len(y), macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
                accuracy=float(accuracy_score(y, pred)), auc=float(roc_auc_score(y, margin)),
                per_class_f1=f1_score(y, pred, labels=[0, 1], average=None, zero_division=0).tolist())


def quartet_metrics(quartets, logits):
    scores = (logits[:, 1]-logits[:, 0]).reshape(-1, 4)
    result = {}
    for policy in ("random", "hard"):
        x = scores[[i for i, q in enumerate(quartets) if q["policy"] == policy]]
        # Stable fixed-response subtraction: a context-invariant model is EXACT0.
        interaction = (x[:, 0]-x[:, 2])-(x[:, 1]-x[:, 3])
        result[policy] = dict(n_quartets=len(x), quartet_accuracy=float(np.mean((interaction > 0)+.5*(interaction == 0))),
                              ties=int((interaction == 0).sum()), mean_interaction=float(interaction.mean()),
                              row_auc=float(roc_auc_score(np.tile([1, 0, 0, 1], len(x)), x.ravel())))
    return result


def new_model(seed, arm):
    p = protocol()
    return FusionModel(p["pretrained_path"], seed, training_gate=0 if arm == "response_only" else 1)


def train_phase():
    p, prepared = protocol(), validate_preparation()
    if (RESULTS / "execution_manifest.json").exists():
        raise RuntimeError("Existing execution: do not overwrite models or silently resume a different experiment")
    assert tuple(p["training"]["arms"]) == ARMS
    train, dev = load_data("train"), load_data("val")
    cfg = p["training"]
    pretrained = Path(p["pretrained_path"])
    manifest = dict(created_epoch=time.time(), preparation_manifest_sha256=sha(ROOT / "data/prepared_manifest.json"),
                    sources=prepared["source_hashes"], foundation_model_sha256=sha(pretrained / "model.safetensors"),
                    framework=dict(torch=torch.__version__), configuration=cfg)
    dump(RESULTS / "execution_manifest.json", manifest)
    final = {}
    for seed in p["seeds"]:
        initial = new_model(seed, "response_only")
        initial_hash, c_hash = state_hash(initial), state_hash(initial.context_encoder)
        components = {name: state_hash(getattr(initial, name)) for name in ("response_encoder", "context_encoder", "cross", "pre_classifier", "classifier", "membership")}
        initial_file = ROOT / "checkpoints" / f"initial_s{seed}.safetensors"
        initial_file.parent.mkdir(exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in initial.state_dict().items()}, initial_file)
        dump(RESULTS / f"initial_s{seed}.json", dict(state_hash=initial_hash, context_encoder_hash=c_hash,
                                                    component_hashes=components, checkpoint_sha256=sha(initial_file),
                                                    zero_output_weight=bool(torch.count_nonzero(initial.cross.o.weight) == 0)))
        del initial
        schedule = json.loads((ROOT / "schedules" / f"seed_{seed}.json").read_text(encoding="utf-8"))
        for arm in ARMS:
            validate_preparation()
            tag = f"{arm}_s{seed}"
            model = new_model(seed, arm).to("cuda")
            assert state_hash(model) == initial_hash
            assert {name: state_hash(getattr(model, name)) for name in components} == components
            before_cross, before_aux = state_hash(model.cross), state_hash(model.membership)
            encoder_parameters = list(model.response_encoder.parameters())
            new_parameters = [p for name, p in model.named_parameters() if not name.startswith(("response_encoder.", "context_encoder."))]
            optimizer = torch.optim.AdamW([
                dict(params=encoder_parameters, lr=cfg["encoder_learning_rate"]),
                dict(params=new_parameters, lr=cfg["new_parameters_learning_rate"])], weight_decay=cfg["weight_decay"])
            scheduler = get_linear_schedule_with_warmup(optimizer, cfg["warmup_steps"], cfg["steps"])
            ym = torch.tensor([r["label"] for r in train["natural"]], device="cuda")
            ya = torch.tensor([r["correspondence_label"] for r in train["cells"]], device="cuda")
            logs, devs, started = [], [], time.time()
            event("training_start", tag=tag)
            for step in schedule:
                model.train()
                assert not model.context_encoder.training
                optimizer.zero_grad(set_to_none=True)
                mi, ai = step["main_indices"], step["aux_cell_indices"]
                inputs = {k: torch.cat((train["natural_enc"][k][mi], train["cells_enc"][k][ai])).to("cuda") for k in train["natural_enc"]}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**inputs)
                    main_loss = F.cross_entropy(out["empathy"][:len(mi)].float(), ym[mi])
                    aux_loss = F.cross_entropy(out["membership"][len(mi):].float(), ya[ai])
                    loss = main_loss + cfg["auxiliary_weight"]*aux_loss if arm == "context_CE_plus_correspondence" else main_loss
                loss.backward()
                assert all(p.grad is None for p in model.context_encoder.parameters())
                if arm == "response_only":
                    assert all(p.grad is None for p in model.cross.parameters())
                if arm != "context_CE_plus_correspondence":
                    assert all(p.grad is None for p in model.membership.parameters())
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"]))
                optimizer.step()
                scheduler.step()
                logs.append(dict(step=step["step"], main_loss=float(main_loss.detach()), aux_loss=float(aux_loss.detach()),
                                 combined_loss=float(loss.detach()), gradient_norm_before_clip=gnorm,
                                 learning_rates_after_step=scheduler.get_last_lr()))
                if step["step"] % 100 == 0:
                    natural = predict(model, dev["natural_enc"])
                    cells = predict(model, dev["cells_enc"])
                    metrics = dict(step=step["step"], main=main_metrics(dev["natural"], natural["empathy_logits"]),
                                   auxiliary=quartet_metrics(dev["quartets"], cells["membership_logits"]),
                                   empathy_interaction=quartet_metrics(dev["quartets"], cells["empathy_logits"]))
                    devs.append(metrics)
                    dump(RESULTS / "training" / f"{tag}.json", dict(complete=False, training=logs, dev=devs))
                    event("training_progress", tag=tag, step=step["step"], main_f1=metrics["main"]["macro_f1"])
            assert state_hash(model.context_encoder) == c_hash
            assert (state_hash(model.cross) == before_cross) == (arm == "response_only")
            assert (state_hash(model.membership) == before_aux) == (arm != "context_CE_plus_correspondence")
            cp = ROOT / "checkpoints" / f"{tag}.safetensors"
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, cp)
            final[tag] = dict(path=str(cp), sha256=sha(cp), state_hash=state_hash(model))
            dump(RESULTS / "training" / f"{tag}.json", dict(complete=True, arm=arm, seed=seed, steps=cfg["steps"],
                 training=logs, dev=devs, starting_state_hash=initial_hash, final_state_hash=final[tag]["state_hash"],
                 checkpoint_sha256=final[tag]["sha256"], context_encoder_hash_before=c_hash, context_encoder_hash_after=state_hash(model.context_encoder),
                 initial_component_hashes=components,
                 cross_unchanged=state_hash(model.cross) == before_cross, auxiliary_head_unchanged=state_hash(model.membership) == before_aux,
                 main_exposures=cfg["steps"]*cfg["main_batch_size"], aux_exposures=cfg["steps"]*cfg["aux_batch_size"],
                 selected_on_test=False, seconds=time.time()-started))
            event("training_complete", tag=tag)
            del model, optimizer, scheduler, out, loss, main_loss, aux_loss
            gc.collect()
            torch.cuda.empty_cache()
    dump(RESULTS / "final_checkpoint_manifest.json", dict(locked_before_test_epoch=time.time(), checkpoints=final,
                                                         execution_manifest_sha256=sha(RESULTS / "execution_manifest.json")))
    event("all_training_complete", checkpoints=len(final))


def save_predictions(path, rows, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps(dict(id=r["id"], empathy_logits=predictions["empathy_logits"][i].tolist(),
                                    membership_logits=predictions["membership_logits"][i].tolist()), separators=(",", ":"))+"\n")


def save_arrays(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{condition}__{head}_logits": np.concatenate(parts) for condition, heads in values.items() for head, parts in heads.items()}
    np.savez_compressed(path, **arrays)
    return arrays


def append(values, condition, out):
    for head in ("empathy", "membership"):
        values[condition][head].append(out[head].float().cpu().numpy().copy())


@torch.inference_mode()
def mechanism(model, data, blind_hidden, blind_mask, tag):
    model.eval()
    values = {c: {h: [] for h in ("empathy", "membership")} for c in CONDITIONS}
    records = []
    components = {k: [] for k in ("response_cls", "actual_A", "blind_A", "blind_A_components", "uniform_A", "random_A_101", "random_A_202")}
    for start in range(0, len(data["natural"]), 16):
        rows = data["natural"][start:start+16]
        inputs = batch(data["natural_enc"], slice(start, start+16))
        out = model(**inputs, return_components=True)
        r, a = out["response_cls"], out["context_contribution"]
        append(values, "baseline", out)
        append(values, "gate0", model.classify(r, a, gate=0))
        norm = a.float().norm(dim=1)*model.training_gate
        for seed in (101, 202):
            direction = torch.stack([deterministic_random(row["id"], seed, r.shape[1], r.device) for row in rows])
            random_a = direction*norm[:, None]
            append(values, f"random_norm_{seed}", model.classify(r, random_a))
            components[f"random_A_{seed}"].append(random_a.float().cpu().numpy())
        blind, blind_parts = blind_contribution(model, r, blind_hidden, blind_mask, return_parts=True)
        append(values, "blind_context_mean", model.classify(r, blind))
        uniform, _ = model.cross(r, out["context_hidden"], inputs["context_attention_mask"], uniform=True)
        for key, tensor in (("response_cls", r), ("actual_A", a), ("blind_A", blind), ("blind_A_components", blind_parts), ("uniform_A", uniform)):
            components[key].append(tensor.float().cpu().numpy())
        append(values, "uniform_context", model.classify(r, uniform))
        restored = model.classify(r, a.clone())
        append(values, "restore_original", restored)
        replay = model(**inputs)
        append(values, "baseline_replay", replay)
        for h in ("empathy", "membership"):
            assert torch.equal(out[h], restored[h]) and torch.equal(out[h], replay[h])
        assert bool((out["attention"].masked_select(~inputs["context_attention_mask"].bool()) == 0).all())
        for i, row in enumerate(rows):
            records.append(dict(id=row["id"], context_contribution_norm=float(a[i].norm()), effective_contribution_norm=float(norm[i]),
                                response_cls_norm=float(r[i].norm()), blind_contribution_norm=float(blind[i].norm()),
                                uniform_contribution_norm=float(uniform[i].norm()), attention_valid_sum=float(out["attention"][i].sum()),
                                attention_padding_mass=float(out["attention"][i].masked_select(~inputs["context_attention_mask"][i].bool()).sum())))
    arrays = save_arrays(RESULTS / "mechanism" / f"{tag}.npz", values)
    np.savez_compressed(RESULTS / "mechanism" / f"{tag}_components.npz", **{k: np.concatenate(v) for k, v in components.items()})
    dump(RESULTS / "mechanism" / f"{tag}.json", dict(rows=records, settings=dict(gate=model.training_gate, random_seeds=[101, 202], batch_size=16),
        checks=dict(restore_original_exact=True, baseline_replay_exact=True, attention_padding_zero=True, frozen_context_eval=not model.context_encoder.training),
        semantics="g0 removes complete designed route, including any R-dependent or generic transform; original-vs-blind/donor contrasts are required for instance-context claims"))
    return arrays


def preflight_phase():
    """Optional explicit GPU engineering phase; train rows only, no optimizer step."""
    validate_preparation()
    p = protocol()
    data = load_data("train")
    model = new_model(p["seeds"][0], "context_CE_plus_correspondence").to("cuda")
    before, c_before = state_hash(model), state_hash(model.context_encoder)
    schedule = json.loads((ROOT / "schedules" / f"seed_{p['seeds'][0]}.json").read_text(encoding="utf-8"))[0]
    mi, ai = schedule["main_indices"], schedule["aux_cell_indices"]
    inputs = {k: torch.cat((data["natural_enc"][k][mi], data["cells_enc"][k][ai])).to("cuda") for k in data["natural_enc"]}
    ym = torch.tensor([data["natural"][i]["label"] for i in mi], device="cuda")
    ya = torch.tensor([data["cells"][i]["correspondence_label"] for i in ai], device="cuda")
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**inputs)
        loss = F.cross_entropy(out["empathy"][:len(mi)].float(), ym)+.5*F.cross_entropy(out["membership"][len(mi):].float(), ya)
    loss.backward()
    assert all(p.grad is None for p in model.context_encoder.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert state_hash(model) == before and state_hash(model.context_encoder) == c_before
    model.eval()
    with torch.inference_mode():
        a = model(**inputs, gate=0)
        alternate = dict(inputs)
        alternate.update({k: v.flip(0) for k, v in inputs.items() if k.startswith("context_")})
        b = model(**alternate, gate=0)
        for head in ("empathy", "membership"):
            assert torch.equal(a[head], b[head])
    torch.cuda.synchronize()
    result = dict(status="PASS", scope="Technical TRAIN-only forward/backward; no optimizer step or model selection", main_rows=len(mi), aux_rows=len(ai),
                  finite_gradients=True, context_no_grad=True, context_eval=True, weights_unchanged=True,
                  gate0_context_invariance_exact=True, seconds=time.time()-start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    dump(RESULTS / "preflight.json", result)
    print(json.dumps(result))


@torch.inference_mode()
def donor_mechanism(model, data, policy, tag):
    manifest = json.loads((ROOT / "data" / f"donors_test_{policy}.json").read_text(encoding="utf-8"))
    pairs = manifest["rows"]
    conditions = ("baseline", "donor_context", "donor_contribution_patch", "gate0_original", "gate0_donor")
    values = {c: {h: [] for h in ("empathy", "membership")} for c in conditions}
    for start in range(0, len(pairs), 16):
        subset = pairs[start:start+16]
        ri = [r["recipient_index"] for r in subset]
        di = [r["donor_index"] for r in subset]
        original = batch(data["natural_enc"], ri)
        donor_inputs = dict(original)
        donor_inputs.update({k: v[di].to("cuda") for k, v in data["natural_enc"].items() if k.startswith("context_")})
        base = model(**original, return_components=True)
        donor = model(**donor_inputs, return_components=True)
        assert torch.equal(base["response_cls"], donor["response_cls"])
        patched = model.classify(base["response_cls"], donor["context_contribution"])
        g0a = model.classify(base["response_cls"], base["context_contribution"], gate=0)
        g0b = model.classify(donor["response_cls"], donor["context_contribution"], gate=0)
        for h in ("empathy", "membership"):
            assert torch.equal(donor[h], patched[h])
            assert torch.equal(g0a[h], g0b[h])
        for c, out in zip(conditions, (base, donor, patched, g0a, g0b)):
            append(values, c, out)
    save_arrays(RESULTS / "mechanism" / f"{tag}_donor_{policy}.npz", values)
    dump(RESULTS / "mechanism" / f"{tag}_donor_{policy}.json", dict(policy=policy, rows=pairs,
         checks=dict(donor_full_forward_equals_contribution_patch=True, same_response_state_exact=True, gate0_context_invariance_exact=True),
         interpretation="Input-corruption score/routing diagnostic only. No crossed input has a counterfactual empathy gold label; do not calculate human-label loss on these donor-context outputs."))


def evaluate_phase():
    p, prepared = protocol(), validate_preparation()
    locked = json.loads((RESULTS / "final_checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert len(locked["checkpoints"]) == 9
    for record in locked["checkpoints"].values():
        assert sha(record["path"]) == record["sha256"]
    start = time.time()
    dump(RESULTS / "evaluation_start.json", dict(epoch=start, final_manifest_sha256=sha(RESULTS / "final_checkpoint_manifest.json")))
    data = {s: load_data(s) for s in ("train", "val", "test")}
    blind_indices = [r["index"] for r in prepared["blind_train_contexts"]]
    summary, hashes = {}, {}
    for seed in p["seeds"]:
        for arm in ARMS:
            tag = f"{arm}_s{seed}"
            model = new_model(seed, arm)
            model.load_state_dict(load_file(locked["checkpoints"][tag]["path"]))
            assert state_hash(model) == locked["checkpoints"][tag]["state_hash"]
            model.to("cuda").eval()
            before, frozen_before = state_hash(model), state_hash(model.context_encoder)
            event("evaluation_start", tag=tag)
            for split in ("val", "test"):
                nat = predict(model, data[split]["natural_enc"])
                aux = predict(model, data[split]["cells_enc"])
                save_predictions(RESULTS / "predictions" / f"{tag}_{split}_natural.jsonl", data[split]["natural"], nat)
                save_predictions(RESULTS / "predictions" / f"{tag}_{split}_correspondence.jsonl", data[split]["cells"], aux)
                summary[f"{tag}_{split}"] = dict(main=main_metrics(data[split]["natural"], nat["empathy_logits"]),
                    auxiliary=quartet_metrics(data[split]["quartets"], aux["membership_logits"]),
                    empathy_interaction=quartet_metrics(data[split]["quartets"], aux["empathy_logits"]))
            blind_inputs = batch(data["train"]["natural_enc"], blind_indices)
            with torch.inference_mode():
                bh = model.encode_context(blind_inputs["context_input_ids"], blind_inputs["context_attention_mask"])
                assert torch.equal(bh, model.encode_context(blind_inputs["context_input_ids"], blind_inputs["context_attention_mask"]))
            bm = blind_inputs["context_attention_mask"]
            mechanism(model, data["test"], bh, bm, tag)
            for policy in ("random", "hard"):
                donor_mechanism(model, data["test"], policy, tag)
            for condition in ("gate0", "blind_context_mean", "uniform_context"):
                cp = predict_condition(model, data["test"]["cells_enc"], condition, bh, bm)
                save_predictions(RESULTS / "predictions" / f"{tag}_test_correspondence_{condition}.jsonl", data["test"]["cells"], cp)
                summary[f"{tag}_test_correspondence_{condition}"] = {h: quartet_metrics(data["test"]["quartets"], cp[h+"_logits"]) for h in ("empathy", "membership")}
                # Both controls eliminate specimen-specific C for fixed response.
                if condition in ("gate0", "blind_context_mean"):
                    for h in ("empathy", "membership"):
                        scores = cp[h+"_logits"].reshape(-1, 4, 2)
                        assert np.array_equal(scores[:, 0], scores[:, 2]) and np.array_equal(scores[:, 1], scores[:, 3]), condition
            assert state_hash(model) == before and state_hash(model.context_encoder) == frozen_before
            dump(RESULTS / "integrity_models" / f"{tag}.json", dict(state_before=before, state_after=state_hash(model),
                 context_before=frozen_before, context_after=state_hash(model.context_encoder), blind_cache_repeat_exact=True,
                 gate0_and_blind_quartet_fixed_response_invariance_exact=True))
            event("evaluation_complete", tag=tag)
            del model, bh, bm, blind_inputs
            gc.collect()
            torch.cuda.empty_cache()
    validate_preparation()
    dump(RESULTS / "descriptive_summary.json", summary)
    for directory in ("predictions", "mechanism", "training", "integrity_models"):
        for path in sorted((RESULTS / directory).glob("*")):
            if path.suffix in (".jsonl", ".npz", ".json"):
                hashes[str(path.relative_to(ROOT))] = sha(path)
    dump(RESULTS / "integrity.json", dict(status="PASS", completed_epoch=time.time(), models_evaluated=9,
         all9_checkpoints_locked_before_test=locked["locked_before_test_epoch"] < start,
         parameters_unchanged_during_evaluation=True, frozen_context_unchanged=True, prediction_hashes=hashes))
    event("study_complete", models=9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "preflight", "train", "evaluate"))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check()))
    elif args.phase == "prepare":
        prepare_phase()
    elif args.phase == "train":
        train_phase()
    elif args.phase == "preflight":
        preflight_phase()
    elif args.phase == "evaluate":
        evaluate_phase()
    else:
        parser.error("Provide --phase or --self-check")
