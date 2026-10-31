"""Fixed four-arm feature transfer; all twelve checkpoints lock before TEST inference."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from sklearn.metrics import f1_score, roc_auc_score
from transformers import DistilBertModel, get_linear_schedule_with_warmup
from engine import PairMLP, TransferModel, feature_matrix, prepare_encoded, random_h, seed_all, self_check, state_hash

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ARMS = ("response_only", "transfer_main", "transfer_retain", "pairing_control")
CONDITIONS = ("baseline", "gate0", "random_norm_101", "random_norm_202", "blind_context_mean", "initial_h", "restore_original", "baseline_replay")


def P():
    return json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def event(name, **kw):
    v = dict(event=name, epoch=time.time(), **kw)
    dump(RESULTS/"status.json", v)
    with (RESULTS/"events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(v)+"\n")
    print(json.dumps(v), flush=True)


def source_paths(seed):
    p = P()
    return (Path(p["source_ro_root"])/"checkpoints"/f"response_only_s{seed}.safetensors",
            ROOT/"source_mlp"/f"seed_{seed}"/"step2000.safetensors")


def load_data(split, encoded=True, features=False):
    assert split in ("train", "val", "test")
    root = Path(P()["data_root"])
    def rows(kind):
        with (root/f"{kind}_{split}.jsonl").open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    natural, quartets = rows("natural"), rows("quartets")
    d = dict(natural=natural, quartets=quartets, cells=[r for q in quartets for r in q["rows"]])
    if encoded:
        with np.load(ROOT/"data"/f"{split}_encoded.npz", allow_pickle=False) as z:
            for kind in ("natural", "cells"):
                d[kind+"_enc"] = {k.split("__", 1)[1]: torch.from_numpy(z[k].copy()) for k in z.files if k.startswith(kind+"__")}
    if features:
        with np.load(ROOT/"features"/f"{split}.npz", allow_pickle=False) as z:
            for k in z.files:
                d[k] = z[k].copy()
    return d


def policy_schedule(quartets, seed, steps, count):
    rng = np.random.default_rng(seed)
    ix = {p: np.array([i for i,q in enumerate(quartets) if q["policy"] == p]) for p in ("random", "hard")}
    queues, out = {p: [] for p in ix}, []
    for step in range(1, steps+1):
        chosen = []
        for policy in ("random", "hard"):
            while len(queues[policy]) < count:
                queues[policy].extend(rng.permutation(ix[policy]).tolist())
            chosen.extend(queues[policy][:count]); queues[policy] = queues[policy][count:]
        out.append(dict(step=step, quartet_indices=chosen, cell_indices=[4*q+c for q in chosen for c in range(4)]))
    return out


def prepare():
    p = P()
    if (ROOT/"data/prepared_manifest.json").exists():
        raise RuntimeError("Already prepared; no silent overwrite")
    ROOT.joinpath("data").mkdir(exist_ok=True)
    inputs, outputs = {}, {}
    for split in ("train", "val", "test"):
        d = load_data(split, encoded=False)
        arrays = {}
        for kind in ("natural", "cells"):
            arrays.update({kind+"__"+k: v.numpy() for k,v in prepare_encoded(d[kind]).items()})
        path = ROOT/"data"/f"{split}_encoded.npz"
        np.savez_compressed(path, **arrays); outputs[str(path)] = sha(path)
        for kind in ("natural", "quartets"):
            source = Path(p["data_root"])/f"{kind}_{split}.jsonl"
            inputs[str(source)] = sha(source)
        pairs = {r["pair"]: i for i,r in enumerate(d["natural"])}
        for policy in ("random", "hard"):
            donors = []
            for q in d["quartets"]:
                if q["policy"] != policy: continue
                for j in (0,1):
                    ri, di = pairs[q["source_pair_ids"][j]], pairs[q["source_pair_ids"][1-j]]
                    donors.append(dict(recipient_index=ri, donor_index=di, recipient_id=d["natural"][ri]["id"],
                                       donor_context_pair_id=d["natural"][di]["pair"], quartet_id=q["id"],
                                       recipient_cell=[j,j], donor_context_cell=[1-j,j]))
            donors.sort(key=lambda r:r["recipient_index"])
            path = ROOT/"data"/f"donors_{split}_{policy}.json"; dump(path, dict(rows=donors, policy=policy))
            outputs[str(path)] = sha(path)
        if split == "train":
            anchors, groups = [], set()
            ranked = sorted(range(len(d["natural"])), key=lambda i:(hashlib.sha256(("fusion_blind_context|"+d["natural"][i]["pair"]).encode()).hexdigest(),d["natural"][i]["pair"]))
            for i in ranked:
                r = d["natural"][i]
                if r["group"] in groups: continue
                anchors.append(dict(index=i,id=r["id"],pair=r["pair"],group=r["group"]))
                groups.add(r["group"])
                if len(anchors)==8: break
            for seed in (17,29,43):
                source_schedule = policy_schedule(d["quartets"],20261108+seed,2000,16)
                path=ROOT/"schedules"/f"source_s{seed}.json";dump(path,source_schedule);outputs[str(path)]=sha(path)
                aux = policy_schedule(d["quartets"],20261111+seed,400,16)
                prior_path=Path(p["source_ro_root"])/"schedules"/f"seed_{seed}.json"
                prior=read_json(prior_path);inputs[str(prior_path)]=sha(prior_path);main=[]
                for item in aux:
                    mi=prior[item["step"]-1]["main_indices"]
                    q=item["quartet_indices"]
                    control_q=q[:2]+q[16:18]
                    main.append(dict(step=item["step"],main_indices=mi,aux_quartet_indices=q,
                        aux_cell_indices=item["cell_indices"],control_cell_indices=[4*i+c for i in control_q for c in range(4)]))
                path=ROOT/"schedules"/f"main_s{seed}.json";dump(path,main);outputs[str(path)]=sha(path)
    learning=Path(p["source_learning_root"])
    for relative in ("features/train.npz","features/val.npz","features/train_scaler.npz","checkpoints/frozen_mlp_s17_step2000.safetensors","results/frozen_mlp_summary.json"):
        path=learning/relative;inputs[str(path)]=sha(path)
    for seed in (17,29,43):
        path=source_paths(seed)[0];inputs[str(path)]=sha(path)
    foundation=Path(p["pretrained_path"])/"model.safetensors";inputs[str(foundation)]=sha(foundation)
    dump(ROOT/"data/prepared_manifest.json",dict(created_epoch=time.time(),source_hashes={name:sha(ROOT/name) for name in ("engine.py","training_runner.py","protocol.json","causal_protocol.json")},
        input_hashes=inputs,output_hashes=outputs,blind_train_contexts=anchors,self_check=self_check(),
        test_neural_inference_not_yet_run=True))
    print(json.dumps(dict(status="PREPARED_CPU_ONLY",blind_ids=[a["id"] for a in anchors])))


def validate():
    m=read_json(ROOT/"data/prepared_manifest.json")
    for name,value in m["source_hashes"].items(): assert sha(ROOT/name)==value,name
    for section in ("input_hashes","output_hashes"):
        for path,value in m[section].items(): assert sha(path)==value,path
    return m


@torch.inference_mode()
def means(model, encoded, segment):
    out=[]
    fixture={}
    for start in range(0,len(encoded[segment+"_input_ids"]),32):
        ids=encoded[segment+"_input_ids"][start:start+32].to("cuda")
        mask=encoded[segment+"_attention_mask"][start:start+32].to("cuda")
        h=model(input_ids=ids,attention_mask=mask,return_dict=True).last_hidden_state.float()
        positions=torch.arange(ids.shape[1],device="cuda")[None]
        body=(positions>=1)&(positions<mask.sum(1,keepdim=True)-1)
        count=body.sum(1); pooled=(h*body[...,None]).sum(1)/count.clamp_min(1)[:,None]
        pooled[count==0]=h[count==0,0]
        out.append(pooled.cpu().numpy())
        if start==0:
            fixture={"hidden":h[:8].cpu().numpy(),"input_ids":ids[:8].cpu().numpy(),"attention_mask":mask[:8].cpu().numpy(),"body_mask":body[:8].cpu().numpy(),"mean":pooled[:8].cpu().numpy()}
    return np.concatenate(out),fixture


def scaler():
    with np.load(Path(P()["source_learning_root"])/"features/train_scaler.npz",allow_pickle=False) as z:
        return z["center"].copy(),z["scale"].copy()


def build_features(splits):
    assert set(splits)<=set(("train","val","test"))
    if "test" in splits:
        assert len(read_json(RESULTS/"final_checkpoint_manifest.json")["checkpoints"])==12
    p=P(); center,scale=scaler()
    model=DistilBertModel.from_pretrained(p["pretrained_path"],local_files_only=True,attn_implementation="sdpa").to("cuda").eval().requires_grad_(False)
    before=state_hash(model);ROOT.joinpath("features").mkdir(exist_ok=True)
    for split in splits:
        path=ROOT/"features"/f"{split}.npz"
        if path.exists(): raise RuntimeError(f"Feature cache already exists: {split}")
        d=load_data(split); arrays={};fixtures={}
        for kind in ("natural","cells"):
            if kind=="cells" and split in ("train","val"):
                with np.load(Path(p["source_learning_root"])/"features"/f"{split}.npz",allow_pickle=False) as z:
                    u,v=z["response_mean"].copy(),z["context_mean"].copy()
            else:
                u,rf=means(model,d[kind+"_enc"],"response");v,cf=means(model,d[kind+"_enc"],"context")
                fixtures.update({kind+"_"+s+"_"+k:value for s,f in (("response",rf),("context",cf)) for k,value in f.items()})
            arrays[kind+"_u"],arrays[kind+"_v"]=u,v
            arrays[kind+"_features"]=feature_matrix(u,v,center,scale)
        np.savez_compressed(path,**arrays)
        np.savez_compressed(ROOT/"features"/f"{split}_pooling_fixture.npz",**fixtures)
        dump(path.with_suffix(".json"),dict(ids={k:[r["id"] for r in d[k]] for k in ("natural","cells")},foundation_hash=before,feature_sha256=sha(path),
            correspondence_feature_reused_from_diagnostic=split in ("train","val"),scaler_source_sha256=sha(Path(p["source_learning_root"])/"features/train_scaler.npz")))
    assert state_hash(model)==before
    del model;gc.collect();torch.cuda.empty_cache()


def quartet_metrics(quartets, logits):
    s=(np.asarray(logits,dtype=np.float64)[:,1]-np.asarray(logits,dtype=np.float64)[:,0]).reshape(-1,4)
    out={}
    for policy in ("random","hard"):
        x=s[[i for i,q in enumerate(quartets) if q["policy"]==policy]]; y=np.tile([1,0,0,1],len(x));m=x.ravel()
        interaction=(x[:,0]-x[:,2])-(x[:,1]-x[:,3])
        out[policy]=dict(n_quartets=len(x),quartet_accuracy=float(np.mean((interaction>0)+.5*(interaction==0))),ties=int((interaction==0).sum()),
            row_accuracy=float(np.mean((m>0)==y)),row_auc=float(roc_auc_score(y,m)),row_ce=float(np.logaddexp(0,-(2*y-1)*m).mean()),mean_interaction=float(interaction.mean()))
    return out


def main_metrics(rows, logits):
    y=np.array([r["label"] for r in rows]);m=logits[:,1]-logits[:,0]
    return dict(n=len(y),macro_f1=float(f1_score(y,m>0,average="macro",zero_division=0)),accuracy=float(np.mean((m>0)==y)),auc=float(roc_auc_score(y,m)),ce=float(np.logaddexp(0,-(2*y-1)*m).mean()))


def save_predictions(path, rows, predictions):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        for i,r in enumerate(rows):
            f.write(json.dumps(dict(id=r["id"],**{k:np.asarray(v[i]).tolist() for k,v in predictions.items()}),separators=(",",":"))+"\n")


@torch.inference_mode()
def pair_predict(pair,x,batch=512,hidden=False):
    logits=[]; hs=[]
    for start in range(0,len(x),batch):
        t=torch.as_tensor(x[start:start+batch],device="cuda")
        h=torch.relu(pair.hidden(t));logits.append(pair.output(h).float().cpu().numpy())
        if hidden:hs.append(h.float().cpu().numpy())
    return (np.concatenate(logits),np.concatenate(hs)) if hidden else np.concatenate(logits)


def source_mlp():
    validate();p=P();build_features(("train","val"))
    data={s:load_data(s,features=True) for s in ("train","val")}
    x=torch.as_tensor(data["train"]["cells_features"],device="cuda")
    y=torch.tensor([r["correspondence_label"] for r in data["train"]["cells"]],device="cuda")
    output={}
    for seed in (17,29,43):
        seed_all(seed);model=PairMLP().to("cuda"); path=source_paths(seed)[1];path.parent.mkdir(parents=True,exist_ok=True)
        curves=[];logs=[]
        if seed==17:
            original=Path(p["source_learning_root"])/"checkpoints/frozen_mlp_s17_step2000.safetensors"
            shutil.copyfile(original,path);assert sha(path)==sha(original);model.load_state_dict(load_file(path))
            history=read_json(Path(p["source_learning_root"])/"results/frozen_mlp_summary.json")
            curves=[dict(step=c["step"],metrics=c["splits"],reused_source_curve=True) for c in history["curve"]]
            logs=history["training"]
        else:
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            schedule=read_json(ROOT/"schedules"/f"source_s{seed}.json")
            def source_snapshot(step):
                checkpoint=path.parent/f"step{step:04d}.safetensors"
                save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},checkpoint)
                values={}
                for split,d in data.items():
                    scores=pair_predict(model,d["cells_features"])
                    save_predictions(path.parent/"predictions"/f"step{step:04d}_{split}.jsonl",d["cells"],dict(pair_logits=scores))
                    values[split]=quartet_metrics(d["quartets"],scores)
                return dict(step=step,metrics=values,checkpoint_sha256=sha(checkpoint))
            curves.append(source_snapshot(0))
            for item in schedule:
                model.train();optimizer.zero_grad(set_to_none=True);ix=item["cell_indices"]
                loss=F.cross_entropy(model(x[ix]),y[ix]);loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));optimizer.step()
                logs.append(dict(step=item["step"],row_ce=float(loss.detach()),gradient_norm_before_clip=norm))
                if item["step"] in (400,1000,2000):
                    curves.append(source_snapshot(item["step"]))
                    event("source_progress",seed=seed,step=item["step"])
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},path)
            del optimizer
        model.eval(); before=state_hash(model)
        teacher,h=pair_predict(model,data["train"]["cells_features"],hidden=True)
        hscale=np.sqrt(np.mean(h.astype(np.float64)**2,axis=0));hscale[hscale<1e-6]=1.
        margins=teacher[:,1].astype(np.float64)-teacher[:,0].astype(np.float64)
        sigma=max(float(margins.std()),1e-6)
        stats=path.parent/"train_stats.npz";np.savez_compressed(stats,h_scale=hscale.astype(np.float32),retention_sigma=np.array(sigma),teacher_margins=margins,teacher_h=h)
        for split,d in data.items():
            scores=pair_predict(model,d["cells_features"])
            save_predictions(RESULTS/"predictions"/f"source_s{seed}_{split}_correspondence.jsonl",d["cells"],dict(pair_logits=scores))
        dump(path.parent/"training.json",dict(seed=seed,reused_exact_source=seed==17,steps=2000,curves=curves,training=logs,
            final_metrics={s:quartet_metrics(d["quartets"],pair_predict(model,d["cells_features"])) for s,d in data.items()},source_state_hash=before,
            checkpoint_sha256=sha(path),stats_sha256=sha(stats),normalization="RMS hidden only on main path; source pair head unchanged",retention_sigma=sigma))
        output[str(seed)]=dict(path=str(path),sha256=sha(path),stats_path=str(stats),stats_sha256=sha(stats),state_hash=before)
        assert state_hash(model)==before
        del model;gc.collect();torch.cuda.empty_cache()
    feature_hashes={str(ROOT/"features"/f"{s}.npz"):sha(ROOT/"features"/f"{s}.npz") for s in ("train","val")}
    dump(RESULTS/"source_manifest.json",dict(locked_epoch=time.time(),sources=output,feature_hashes=feature_hashes,preparation_manifest_sha256=sha(ROOT/"data/prepared_manifest.json")))
    event("sources_complete")


def validate_sources():
    m=read_json(RESULTS/"source_manifest.json")
    assert m["preparation_manifest_sha256"]==sha(ROOT/"data/prepared_manifest.json")
    for item in m["sources"].values():
        assert sha(item["path"])==item["sha256"] and sha(item["stats_path"])==item["stats_sha256"]
    for path,value in m["feature_hashes"].items():assert sha(path)==value
    return m


def new_model(seed,arm):
    ro,source=source_paths(seed)
    with np.load(source.parent/"train_stats.npz",allow_pickle=False) as z:
        return TransferModel(P()["pretrained_path"],ro,source,z["h_scale"].copy(),float(z["retention_sigma"]),seed,0 if arm=="response_only" else 1)


def model_inputs(d,kind,ix):
    return dict(response_input_ids=d[kind+"_enc"]["response_input_ids"][ix].to("cuda"),
                response_attention_mask=d[kind+"_enc"]["response_attention_mask"][ix].to("cuda"),
                pair_features=torch.as_tensor(d[kind+"_features"][ix],device="cuda"))


@torch.inference_mode()
def predict(model,d,kind,condition="baseline",blind_v=None,batch=32):
    model.eval(); values={"main_logits":[],"pair_logits":[]}
    center,scale=scaler()
    for start in range(0,len(d[kind]),batch):
        sl=slice(start,start+batch);inp=model_inputs(d,kind,sl)
        out=model(**inp,return_components=True)
        if condition=="gate0":out=model.classify(out["response_cls"],out["current_h"],gate=0)
        elif condition=="initial_h":out=model.classify(out["response_cls"],out["initial_h"])
        elif condition=="blind_context_mean":
            b=len(out["current_h"]);u=d[kind+"_u"][sl]
            x=feature_matrix(np.repeat(u[:,None,:],8,axis=1),np.repeat(blind_v[None,:,:],b,axis=0),center,scale).reshape(-1,3072)
            h=model.h(torch.as_tensor(x,device="cuda")).reshape(b,8,256).mean(1)
            out=model.classify(out["response_cls"],h)
        for head in ("main","pair"):values[head+"_logits"].append(out[head].float().cpu().numpy())
    return {k:np.concatenate(v) for k,v in values.items()}


@torch.inference_mode()
def final_pair_only(model,x):
    values=[];model.eval()
    for start in range(0,len(x),512):
        h=model.h(torch.as_tensor(x[start:start+512],device="cuda"))
        if model.training_gate==0:h=torch.zeros_like(h)
        values.append(model.fixed_pair_head(h).float().cpu().numpy())
    return np.concatenate(values)


def train():
    validate();sources=validate_sources();p=P();cfg=p["training"]
    assert tuple(cfg["arms"])==ARMS
    if (RESULTS/"execution_manifest.json").exists():raise RuntimeError("Execution already exists")
    data={s:load_data(s,features=True) for s in ("train","val")};tr,dv=data["train"],data["val"]
    dump(RESULTS/"execution_manifest.json",dict(created_epoch=time.time(),source_manifest_sha256=sha(RESULTS/"source_manifest.json"),sources=read_json(ROOT/"data/prepared_manifest.json")["source_hashes"],config=cfg))
    locked={}
    for seed in (17,29,43):
        schedule=read_json(ROOT/"schedules"/f"main_s{seed}.json")
        with np.load(source_paths(seed)[1].parent/"train_stats.npz",allow_pickle=False) as z:teacher=torch.as_tensor(z["teacher_margins"],dtype=torch.float32,device="cuda")
        initial_hash=None
        for arm in ARMS:
            model=new_model(seed,arm).to("cuda");before=state_hash(model)
            if initial_hash is None:
                initial_hash=before
                initial_path=ROOT/"checkpoints"/f"initial_s{seed}.safetensors";initial_path.parent.mkdir(exist_ok=True)
                save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},initial_path)
            assert before==initial_hash
            fixed={n:state_hash(getattr(model,n)) for n in ("initial_hidden","fixed_pair_head")}
            branch_before=state_hash(model.hidden);projection_before=state_hash(model.context_projection)
            model.eval()
            with torch.inference_mode():
                fixture=model(**model_inputs(tr,"natural",slice(0,16)),return_components=True)
                original=model.classifier(torch.relu(model.pre_classifier(fixture["response_cls"])))
                assert torch.equal(fixture["main"],original)
                assert torch.equal(model.h(torch.as_tensor(tr["cells_features"][:16],device="cuda")),model.h(torch.as_tensor(tr["cells_features"][:16],device="cuda"),initial=True))
                checkdir=RESULTS/"initial_checks";checkdir.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(checkdir/f"{arm}_s{seed}.npz",response_cls=fixture["response_cls"].cpu().numpy(),
                    pair_features=tr["natural_features"][:16],current_h=fixture["current_h"].cpu().numpy(),initial_h=fixture["initial_h"].cpu().numpy(),
                    main_logits=fixture["main"].cpu().numpy(),pair_logits=fixture["pair"].cpu().numpy(),native_ro_readout_logits=original.cpu().numpy(),
                    ungated_source_pair_logits=model.fixed_pair_head(fixture["initial_h"]).cpu().numpy(),
                    response_input_ids=tr["natural_enc"]["response_input_ids"][:16].numpy(),response_attention_mask=tr["natural_enc"]["response_attention_mask"][:16].numpy())
                dump(checkdir/f"{arm}_s{seed}.json",dict(ids=[r["id"] for r in tr["natural"][:16]],gate=model.training_gate,
                    source_ro_checkpoint_sha256=sha(source_paths(seed)[0]),source_pair_checkpoint_sha256=sha(source_paths(seed)[1]),
                    check="Native RO parameters copied exactly; zero-branch readout identity checked on same response states; raw fixture permits independent reconstruction"))
            params=[dict(params=model.response_encoder.parameters(),lr=cfg["encoder_learning_rate"]),
                    dict(params=list(model.pre_classifier.parameters())+list(model.classifier.parameters()),lr=cfg["existing_readout_learning_rate"]),
                    dict(params=list(model.hidden.parameters())+list(model.context_projection.parameters()),lr=cfg["transfer_learning_rate"])]
            opt=torch.optim.AdamW(params,weight_decay=cfg["weight_decay"])
            scheduler=get_linear_schedule_with_warmup(opt,cfg["warmup_steps"],cfg["steps"])
            logs=[];curves=[];tag=f"{arm}_s{seed}";event("training_start",tag=tag)
            def dev_metrics(step):
                nat=predict(model,dv,"natural");quad=predict(model,dv,"cells")
                metric=dict(step=step,main_task="correspondence" if arm=="pairing_control" else "empathy",pairing=quartet_metrics(dv["quartets"],quad["pair_logits"]),main_pairing=quartet_metrics(dv["quartets"],quad["main_logits"]))
                if arm!="pairing_control":metric["main"]=main_metrics(dv["natural"],nat["main_logits"])
                return metric
            curves.append(dev_metrics(0))
            for item in schedule:
                model.train();opt.zero_grad(set_to_none=True)
                kind="cells" if arm=="pairing_control" else "natural"
                ix=item["control_cell_indices"] if arm=="pairing_control" else item["main_indices"]
                ai=item["aux_cell_indices"];inp=model_inputs(tr,kind,ix)
                inp["auxiliary_features"]=torch.as_tensor(tr["cells_features"][ai],device="cuda")
                label="correspondence_label" if arm=="pairing_control" else "label"
                y=torch.tensor([tr[kind][i][label] for i in ix],device="cuda")
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    out=model(**inp);main_loss=F.cross_entropy(out["main"].float(),y)
                    margin=out["aux_pair"][:,1].float()-out["aux_pair"][:,0].float()
                    retain=((margin-teacher[ai])/model.retention_sigma).square().mean()
                    loss=main_loss+cfg["retention_weight"]*retain if arm=="transfer_retain" else main_loss
                diag=None
                if item["step"] in (1,100,200,300,400):
                    selected=[model.hidden.weight,model.hidden.bias,model.context_projection.weight]
                    gm=torch.autograd.grad(main_loss,selected,retain_graph=True,allow_unused=True)
                    gr=torch.autograd.grad(retain,selected,retain_graph=True,allow_unused=True)
                    def magnitude(values):
                        return float(torch.sqrt(sum((g.detach().float().square().sum() for g in values if g is not None),torch.tensor(0.,device="cuda"))))
                    diag=dict(main_h_norm=magnitude(gm[:2]),retention_h_norm=magnitude(gr[:2]),main_projection_norm=magnitude(gm[2:]),retention_projection_norm=magnitude(gr[2:]),retention_weight_applied=cfg["retention_weight"] if arm=="transfer_retain" else 0.)
                loss.backward()
                assert all(q.grad is None for q in model.fixed_pair_head.parameters()) and all(q.grad is None for q in model.initial_hidden.parameters())
                if arm=="response_only":assert all(q.grad is None for q in list(model.hidden.parameters())+list(model.context_projection.parameters()))
                grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip_norm"]))
                opt.step();scheduler.step()
                logs.append(dict(step=item["step"],main_loss=float(main_loss.detach()),retention_loss=float(retain.detach()),combined_loss=float(loss.detach()),gradient_norm_before_clip=grad,gradient_diagnostic=diag,learning_rates_after_step=scheduler.get_last_lr()))
                if item["step"]%100==0:
                    metrics=dev_metrics(item["step"])
                    curves.append(metrics);dump(RESULTS/"training"/f"{tag}.json",dict(complete=False,training=logs,dev=curves));event("training_progress",tag=tag,step=item["step"])
            assert all(state_hash(getattr(model,n))==value for n,value in fixed.items())
            if arm=="response_only":assert state_hash(model.hidden)==branch_before and state_hash(model.context_projection)==projection_before
            cp=ROOT/"checkpoints"/f"{tag}.safetensors";cp.parent.mkdir(exist_ok=True)
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},cp)
            locked[tag]=dict(path=str(cp),sha256=sha(cp),state_hash=state_hash(model))
            dump(RESULTS/"training"/f"{tag}.json",dict(complete=True,arm=arm,seed=seed,steps=400,training=logs,dev=curves,initial_state_hash=before,final_state_hash=state_hash(model),checkpoint_sha256=sha(cp),fixed_component_hashes=fixed,
                 initial_main_exact_response_only=True,main_exposures=6400,auxiliary_feature_exposures=51200,main_task="correspondence" if arm=="pairing_control" else "empathy",selected_on_test=False))
            event("training_complete",tag=tag,checkpoint_sha256=sha(cp))
            del model,opt,scheduler,out,loss,main_loss,retain;gc.collect();torch.cuda.empty_cache()
    dump(RESULTS/"final_checkpoint_manifest.json",dict(locked_before_test_epoch=time.time(),checkpoints=locked,execution_manifest_sha256=sha(RESULTS/"execution_manifest.json")))
    event("all_training_complete",checkpoints=12)


def append(values,condition,out):
    for head in ("main","pair"):values[condition][head].append(out[head].float().cpu().numpy().copy())


def save_arrays(path,values):
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**{f"{c}__{h}_logits":np.concatenate(parts) for c,heads in values.items() for h,parts in heads.items()})


@torch.inference_mode()
def mechanism(model,d,blind_v,tag):
    model.eval();center,scale=scaler()
    values={c:{h:[] for h in ("main","pair")} for c in CONDITIONS}
    components={k:[] for k in ("response_cls","current_h","initial_h","blind_h","blind_h_components","random_h_101","random_h_202")};rows=[]
    for start in range(0,len(d["natural"]),16):
        sl=slice(start,start+16);rs=d["natural"][sl];inp=model_inputs(d,"natural",sl);base=model(**inp,return_components=True)
        r,h,old=base["response_cls"],base["current_h"],base["initial_h"];append(values,"baseline",base)
        append(values,"gate0",model.classify(r,h,gate=0));append(values,"initial_h",model.classify(r,old))
        n=len(rs);u=d["natural_u"][sl]
        x=feature_matrix(np.repeat(u[:,None,:],8,axis=1),np.repeat(blind_v[None,:,:],n,axis=0),center,scale).reshape(-1,3072)
        parts=model.h(torch.as_tensor(x,device="cuda")).reshape(n,8,256);blind=parts.mean(1)
        append(values,"blind_context_mean",model.classify(r,blind))
        norm=h.float().norm(dim=1)
        for seed in (101,202):
            rand=torch.stack([random_h(row["id"],seed) for row in rs]).to("cuda")*norm[:,None]
            append(values,f"random_norm_{seed}",model.classify(r,rand));components[f"random_h_{seed}"].append(rand.cpu().numpy())
        restored=model.classify(r,h.clone());replay=model(**inp)
        append(values,"restore_original",restored);append(values,"baseline_replay",replay)
        for head in ("main","pair"):assert torch.equal(base[head],restored[head]) and torch.equal(base[head],replay[head])
        for key,value in (("response_cls",r),("current_h",h),("initial_h",old),("blind_h",blind),("blind_h_components",parts)):components[key].append(value.float().cpu().numpy())
        for i,row in enumerate(rs):rows.append(dict(id=row["id"],h_norm=float(h[i].norm()),initial_h_norm=float(old[i].norm()),blind_h_norm=float(blind[i].norm()),main_contribution_norm=float(model.context_projection(h[i]/model.h_scale).norm())))
    save_arrays(RESULTS/"mechanism"/f"{tag}.npz",values)
    np.savez_compressed(RESULTS/"mechanism"/f"{tag}_components.npz",**{k:np.concatenate(v) for k,v in components.items()},h_scale=model.h_scale.cpu().numpy())
    dump(RESULTS/"mechanism"/f"{tag}.json",dict(rows=rows,settings=dict(gate=model.training_gate,site="rawh256 before both readouts",batch_size=16),checks=dict(restore_original_exact=True,baseline_replay_exact=True,fixed_pair_head=True),
        main_task="correspondence" if tag.startswith("pairing_control_") else "empathy"))


@torch.inference_mode()
def donor_mechanism(model,d,policy,tag):
    records=read_json(ROOT/"data"/f"donors_test_{policy}.json")["rows"];center,scale=scaler()
    cond=("baseline","donor_context","donor_contribution_patch","gate0_original","gate0_donor")
    values={c:{h:[] for h in ("main","pair")} for c in cond}
    for start in range(0,len(records),16):
        rows=records[start:start+16];ri=[r["recipient_index"] for r in rows];di=[r["donor_index"] for r in rows]
        original=model_inputs(d,"natural",ri);other=dict(original)
        other["pair_features"]=torch.as_tensor(feature_matrix(d["natural_u"][ri],d["natural_v"][di],center,scale),device="cuda")
        a=model(**original,return_components=True);b=model(**other,return_components=True)
        patch=model.classify(a["response_cls"],b["current_h"]);g0a=model.classify(a["response_cls"],a["current_h"],0);g0b=model.classify(b["response_cls"],b["current_h"],0)
        assert torch.equal(a["response_cls"],b["response_cls"])
        for head in ("main","pair"):assert torch.equal(patch[head],b[head]) and torch.equal(g0a[head],g0b[head])
        for c,out in zip(cond,(a,b,patch,g0a,g0b)):append(values,c,out)
    save_arrays(RESULTS/"mechanism"/f"{tag}_donor_{policy}.npz",values)
    dump(RESULTS/"mechanism"/f"{tag}_donor_{policy}.json",dict(rows=records,policy=policy,checks=dict(donor_patch_exact=True,gate0_context_invariance_exact=True),scope="No human empathy gold is assigned to crossed contexts"))


def evaluate():
    validate();validate_sources();locked=read_json(RESULTS/"final_checkpoint_manifest.json");assert len(locked["checkpoints"])==12
    for x in locked["checkpoints"].values():assert sha(x["path"])==x["sha256"]
    started=time.time();dump(RESULTS/"evaluation_start.json",dict(epoch=started,final_manifest_sha256=sha(RESULTS/"final_checkpoint_manifest.json")))
    build_features(("test",));data={s:load_data(s,features=True) for s in ("train","val","test")}
    anchors=read_json(ROOT/"data/prepared_manifest.json")["blind_train_contexts"];blind=data["train"]["natural_v"][[a["index"] for a in anchors]]
    summary={}
    for seed in (17,29,43):
        source=PairMLP().to("cuda").eval();source.load_state_dict(load_file(source_paths(seed)[1]))
        save_predictions(RESULTS/"predictions"/f"source_s{seed}_test_correspondence.jsonl",data["test"]["cells"],dict(pair_logits=pair_predict(source,data["test"]["cells_features"])))
        del source
        for arm in ARMS:
            tag=f"{arm}_s{seed}";event("evaluation_start",tag=tag);model=new_model(seed,arm);model.load_state_dict(load_file(locked["checkpoints"][tag]["path"]));model.to("cuda").eval();before=state_hash(model)
            assert before==locked["checkpoints"][tag]["state_hash"]
            for split in ("val","test"):
                d=data[split];nat=predict(model,d,"natural");quad=predict(model,d,"cells")
                save_predictions(RESULTS/"predictions"/f"{tag}_{split}_natural.jsonl",d["natural"],nat)
                save_predictions(RESULTS/"predictions"/f"{tag}_{split}_correspondence.jsonl",d["cells"],quad)
                summary[f"{tag}_{split}"]=dict(main_task="correspondence" if arm=="pairing_control" else "empathy",pairing=quartet_metrics(d["quartets"],quad["pair_logits"]),main_pairing=quartet_metrics(d["quartets"],quad["main_logits"]))
                if arm!="pairing_control":summary[f"{tag}_{split}"]["main"]=main_metrics(d["natural"],nat["main_logits"])
                for condition in (("gate0",) if split=="val" else ("gate0","blind_context_mean","initial_h")):
                    pred=predict(model,d,"cells",condition,blind)
                    save_predictions(RESULTS/"predictions"/f"{tag}_{split}_correspondence_{condition}.jsonl",d["cells"],pred)
                    if condition in ("gate0","blind_context_mean"):
                        for scores in pred.values():
                            four=scores.reshape(-1,4,2);assert np.array_equal(four[:,0],four[:,2]) and np.array_equal(four[:,1],four[:,3])
            if arm!="response_only":
                save_predictions(RESULTS/"predictions"/f"{tag}_train_correspondence.jsonl",data["train"]["cells"],dict(pair_logits=final_pair_only(model,data["train"]["cells_features"])))
            mechanism(model,data["test"],blind,tag)
            for policy in ("random","hard"):donor_mechanism(model,data["test"],policy,tag)
            assert state_hash(model)==before
            dump(RESULTS/"integrity_models"/f"{tag}.json",dict(before=before,after=state_hash(model),gate0_and_blind_fixed_response_exact=True,main_task="correspondence" if arm=="pairing_control" else "empathy"))
            del model;gc.collect();torch.cuda.empty_cache();event("evaluation_complete",tag=tag)
    dump(RESULTS/"descriptive_summary.json",summary)
    hashes={}
    for directory in ("predictions","mechanism","training","integrity_models","initial_checks"):
        for path in sorted((RESULTS/directory).glob("*")):
            if path.suffix in (".json",".jsonl",".npz"):hashes[str(path.relative_to(ROOT))]=sha(path)
    dump(RESULTS/"integrity.json",dict(status="PASS",completed_epoch=time.time(),models_evaluated=12,all12_checkpoints_locked_before_test=locked["locked_before_test_epoch"]<started,
        parameters_unchanged_during_evaluation=True,prediction_hashes=hashes))
    event("study_complete",models=12)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--phase",choices=("prepare","source_mlp","train","evaluate"));parser.add_argument("--self-check",action="store_true");args=parser.parse_args()
    if args.self_check:print(json.dumps(self_check()))
    elif args.phase=="prepare":prepare()
    elif args.phase=="source_mlp":source_mlp()
    elif args.phase=="train":train()
    elif args.phase=="evaluate":evaluate()
    else:parser.error("Provide phase or self-check")
