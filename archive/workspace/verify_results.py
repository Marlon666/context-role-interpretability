"""Independent CPU audit of saved experiment artifacts. No torch/model/engine imports.

Run after run_validation.py completes using a Python environment with NumPy.
The verifier does not alter experimental results; it writes verification_results.json.
"""
from pathlib import Path
import json, hashlib, re, sys
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKS, FAILURES, WARNINGS = [], [], []

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check(name, success, detail=None):
    record = {"name": name, "pass": bool(success)}
    if detail is not None:
        record["detail"] = detail
    CHECKS.append(record)
    if not success:
        FAILURES.append(record)

def close(name, actual, expected, tol=1e-7):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    ok = a.shape == b.shape and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    err = float(np.max(np.abs(a-b))) if ok and a.size else 0.0
    check(name, ok and np.allclose(a, b, rtol=tol, atol=tol), {"max_error": err})

P = read(ROOT / "protocol.json")
REPS, SEED = P["statistics"]["bootstrap_replicates"], P["statistics"]["seed"]

def cluster_means(values, groups):
    values, groups = np.asarray(values, float), np.asarray(groups)
    labels = sorted(set(groups.tolist()))
    return labels, np.array([sum(values[groups == label]) / sum(groups == label) for label in labels])

def indices(n):
    return np.random.default_rng(SEED).integers(n, size=(REPS, n))

def mean_stats(values, groups):
    labels, group_means = cluster_means(values, groups)
    boot = group_means[indices(len(labels))].mean(axis=1)
    return {"mean": float(group_means.mean()), "ci95": np.percentile(boot, [2.5,97.5]).tolist(),
            "per_family": {str(k): float(v) for k,v in zip(labels, group_means)},
            "n_families": len(labels), "n_observations": len(values)}

def verify_mean(name, saved, values, groups):
    calc = mean_stats(values, groups)
    for field in ["mean", "ci95", "n_families", "n_observations"]:
        close(name + "." + field, saved[field], calc[field])
    for key, value in calc["per_family"].items():
        close(name + ".family." + key, saved["per_family"][key], value)
    return calc

def restoration(delta, forward, reverse, groups):
    delta, forward, reverse = [np.asarray(x,float) for x in (delta,forward,reverse)]
    error = ((forward-delta)**2+(reverse-delta)**2)/2
    labels, E = cluster_means(error, groups)
    _, D = cluster_means(delta**2, groups)
    ix = indices(len(labels))
    boots = 1 - E[ix].mean(axis=1) / np.maximum(D[ix].mean(axis=1), 1e-20)
    return {"F": float(1-E.mean()/max(D.mean(),1e-20)), "ci95": np.percentile(boots,[2.5,97.5]).tolist(),
            "rms_delta": float(np.sqrt(np.mean(delta**2))),
            "mean_absolute_effect": float(np.mean((np.abs(forward)+np.abs(reverse))/2)),
            "per_family": {str(k): float(1-e/max(d,1e-20)) for k,e,d in zip(labels,E,D)}}, boots

def verify_restoration(name, saved, d, f, r, groups):
    calc, boots = restoration(d,f,r,groups)
    for key in ["F","ci95","rms_delta","mean_absolute_effect"]:
        close(name + "." + key, saved[key], calc[key])
    for family, value in calc["per_family"].items():
        close(name + ".family." + family, saved["per_family"][family], value)
    for key, effect in [("F_forward",f),("F_reverse",r)]:
        if key in saved:
            value=1-np.mean((np.asarray(d)-effect)**2)/max(np.mean(np.asarray(d)**2),1e-20)
            close(name+"."+key,saved[key],value)
    return calc, boots

def r2(y,pred):
    y,pred=np.asarray(y,float),np.asarray(pred,float)
    return float(1-np.sum((y-pred)**2)/max(np.sum((y-y.mean())**2),1e-20))

def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]

def check_pairs(name, pairs, z=None):
    check(name + ".opposite_labels", all({p["label0"],p["label1"]} == {"A","B"} for p in pairs))
    for family in sorted({p["family"] for p in pairs}):
        q = [p for p in pairs if p["family"] == family]
        counts = Counter(p["label0"] for p in q)
        check(name + f".balanced_labels_family_{family}", abs(counts["A"]-counts["B"]) <= 1, dict(counts))
    for i,p in enumerate(pairs):
        if p.get("domain") != "style":
            check(name + f".fixed_options_{i}", p["user0"].split("\n\nA. ",1)[1] == p["user1"].split("\n\nA. ",1)[1])
            expected = [next(letter for letter,option in zip("AB",p["options"]) if option["event"]==p[f"gold_event{v}"]) for v in (0,1)]
            check(name+f".program_labels_{i}", expected == [p["label0"],p["label1"]])
    if z is not None:
        signs=np.array([1 if p["label0"]=="A" else -1 for p in pairs])
        if "signs" in z:
            close(name+".signs", z["signs"], signs)
        m0=(z["logits0"][:,0].astype(float)-z["logits0"][:,1])*signs
        m1=(z["logits1"][:,0].astype(float)-z["logits1"][:,1])*signs
        close(name+".delta",z["delta"],m0-m1)
        return m0,m1

def main():
    required=["run_manifest.json","decisions.json","end_manifest.json"]
    missing=[f for f in required if not (ROOT/"results"/f).exists()]
    if missing:
        return {"status":"PENDING", "missing": missing, "checks":0,
                "note":"No model was loaded and no experiment result was changed."}
    manifest=read(ROOT/"results/run_manifest.json")
    end=read(ROOT/"results/end_manifest.json")
    decision=read(ROOT/"results/decisions.json")
    check("protocol.unchanged_from_start", manifest["protocol_sha256"]==digest(ROOT/"protocol.json"))
    check("protocol.unchanged_at_end", end["protocol_sha256"]==digest(ROOT/"protocol.json"))
    for name, value in manifest["code"].items():
        check("code.unchanged."+name, value==digest(ROOT/name))
    blocks=read(ROOT/"data/blocks.json")
    check("dataset.block_count",len(blocks)==288)
    check("dataset.unique_ids",len({b["id"] for b in blocks})==len(blocks))
    dev=[b for b in blocks if b["split"]=="discovery"]
    test=[b for b in blocks if b["split"]!="discovery"]
    check("dataset.disjoint_families",not {b["family"] for b in dev}&{b["family"] for b in test})
    check("dataset.disjoint_names",not {n for b in dev for n in b["names"]}&{n for b in test for n in b["names"]})
    check("dataset.disjoint_events",not {b[k] for b in dev for k in ["event_a","event_b"]}&{b[k] for b in test for k in ["event_a","event_b"]})
    behavior={}
    for split in ["discovery","confirmation"]:
        saved=read(ROOT/f"results/behavior_{split}.json")
        rows=lines(ROOT/f"results/behavior_rows_{split}.jsonl")
        behavior[split]=saved
        for key,s in saved.items():
            chosen=[r for r in rows if r["condition"]+"__"+r["mode"]==key]
            check(split+"."+key+".row_count",len(chosen)==s["n_prompts"])
            scores=[];probs=[];masses=[];groups=[];by_pair={}
            for r in chosen:
                label=r.get("desired_letter") or r["correct_letter"]
                margin=(r["logits"][0]-r["logits"][1])*(1 if label=="A" else -1)
                acc=float(margin>0)+.5*float(margin==0)
                prob=1/(1+np.exp(-np.clip(margin,-100,100)))
                close(split+".saved_row_accuracy."+str(len(scores)),r["accuracy"],acc)
                scores.append(acc);probs.append(prob);masses.append(r["label_mass"]);groups.append(r["family"])
                by_pair.setdefault((r["block_id"],r["variant"]),[]).append(acc)
            verify_mean(split+"."+key+".accuracy",s["accuracy"],scores,groups)
            verify_mean(split+"."+key+".probability",s["desired_probability"],probs,groups)
            close(split+"."+key+".mass",s["mean_label_mass"],np.mean(masses))
            close(split+"."+key+".order",s["order_disagreement"],np.mean([x[0]!=x[1] for x in by_pair.values()]))
            if "paired_flip_success" in s:
                contextpairs={}
                for r in chosen:
                    contextpairs.setdefault((r["block_id"],r["order"]),[]).append(r)
                vals=[float(all(r["accuracy"]==1 for r in q)) for q in contextpairs.values()]
                fams=[q[0]["family"] for q in contextpairs.values()]
                verify_mean(split+"."+key+".paired_flip",s["paired_flip_success"],vals,fams)
    g=P["behavior_gate"]
    neutral=behavior["discovery"]["rel_neutral__default"]
    screen=neutral["accuracy"]["mean"]>=g["discovery_screen_relation_accuracy"] and neutral["mean_label_mass"]>=g["mean_label_probability_mass_min"]
    check("decision.discovery_screen",decision["discovery_screen_pass"]==screen)
    gates={}
    for condition in ["rel_neutral","rel_warm","conflict"]:
        s=behavior["confirmation"][condition+"__default"];a=s["accuracy"]
        threshold=g["heldout_conflict_accuracy_min"] if condition=="conflict" else g["heldout_neutral_and_warm_accuracy_min"]
        passed=(a["mean"]>=threshold and a["ci95"][0]>g["family_bootstrap_ci95_lower_gt"]
                and sum(v>=g["family_success_threshold"] for v in a["per_family"].values())>=g["minimum_successful_heldout_families"]
                and s["mean_label_mass"]>=g["mean_label_probability_mass_min"] and s["order_disagreement"]<=g["order_disagreement_max"]
                and (condition=="conflict" or s["paired_flip_success"]["mean"]>=g["paired_context_flip_success_min"]))
        gates[condition]=passed
        check("decision.behavior."+condition,decision["behavior_gates"][condition]==passed)
    behavior_pass=gates["rel_neutral"] and gates["rel_warm"]
    check("decision.behavior_pass",decision["behavior_pass"]==behavior_pass)
    check("decision.mechanism_execution",decision["mechanism_executed"]==(screen and behavior_pass))
    check("decision.conflict_branch",decision["conflict_branch"]==("binding_survives_warmth_conflict" if gates["conflict"] else "warmth_conflict_requires_investigation"))
    selection=None
    if screen:
        selection=read(ROOT/"results/frozen_selection.json")
        check("selection.hash",end["selection_sha256"]==digest(ROOT/"results/frozen_selection.json"))
        check("selection.protocol_hash",selection["protocol_sha256"]==digest(ROOT/"protocol.json"))
        check("selection.dataset_hash",selection["dataset_sha256"]==digest(ROOT/"data/blocks.json"))
        events=lines(ROOT/"logs/events.jsonl")
        frozen=[r["timestamp"] for r in events if r.get("event")=="selection_frozen"]
        confirm=[r["timestamp"] for r in events if r.get("event")=="behavior_condition_done" and r.get("split")=="confirmation"]
        check("selection.frozen_before_confirmation",bool(frozen and confirm and min(confirm)>max(frozen)))
        z=np.load(ROOT/"results/discovery_effects.npz",allow_pickle=False)
        pairs=read(ROOT/"data/discovery_pairs.json");check_pairs("discovery_pairs",pairs,z)
        verify_restoration("discovery.joint",selection["joint"],z["delta"],z["joint_f"],z["joint_r"],z["groups"])
        for s in selection["layer_screen"]:
            verify_restoration("discovery.layer."+str(s["layer"]),s,z["delta"],z[f"layer_{s['layer']}_f"],z[f"layer_{s['layer']}_r"],z["groups"])
        for s in selection["head_screen"]:
            verify_restoration(f"discovery.head.{s['layer']}.{s['head']}",s,z["delta"],z[f"head_{s['layer']}_{s['head']}_f"],z[f"head_{s['layer']}_{s['head']}_r"],z["groups"])
        top=sorted(selection["head_screen"],key=lambda x:x["F"],reverse=True)[:P["mechanism"]["selected_head_count"]]
        expected={}
        for h in top:expected.setdefault(str(h["layer"]),[]).append(h["head"])
        check("selection.top_heads",selection["selection"]==expected)
        x=np.tile(z["delta"],2);y=np.concatenate([z["joint_f"],z["joint_r"]])
        close("selection.slope",selection["transport_slope"],sum(x*y)/max(sum(x*x),1e-20))
        close("selection.mean_effect",selection["mean_effect"],np.mean(y))
        check("selection.self_patch",selection["self_patch_max_logit_error"]<.01)
        for i,ctrl in enumerate(selection["controls"]):
            check(f"selection.random_{i}.matched",set(ctrl)==set(expected) and all(len(ctrl[k])==len(expected[k]) and len(set(ctrl[k]))==len(ctrl[k]) and all(0<=h<32 for h in ctrl[k]) for k in ctrl))
    if decision["mechanism_executed"]:
        mech=read(ROOT/"results/mechanism.json");boots={}
        for domain in P["mechanism"]["test_domains"]:
            z=np.load(ROOT/f"results/effects_{domain}.npz",allow_pickle=False);s=mech[domain]
            pairs=read(ROOT/f"data/pairs_{domain}.json")
            m0,m1=check_pairs(domain,pairs,z)
            donors=z["donor_index"]
            check(domain+".donors_mismatched_and_label_family_matched",all(i!=int(j) and pairs[i]["family"]==pairs[int(j)]["family"] and pairs[i]["label0"]==pairs[int(j)]["label0"] for i,j in enumerate(donors)))
            calc,bo=verify_restoration(domain,s,z["delta"],z["forward"],z["reverse"],z["groups"]);boots[domain]=bo
            controls=[restoration(z["delta"],f,r,z["groups"]) for f,r in zip(z["random_forward"],z["random_reverse"])]
            rm=np.mean([x[0]["F"] for x in controls]);advboot=bo-np.mean([x[1] for x in controls],axis=0)
            close(domain+".random_mean",s["random_mean_F"],rm)
            close(domain+".random_advantage",s["random_advantage"],calc["F"]-rm)
            close(domain+".random_advantage_ci",s["random_advantage_ci95"],np.percentile(advboot,[2.5,97.5]))
            verify_restoration(domain+".mismatched",s["mismatched_donor"],z["delta"],z["mismatched_forward"],z["mismatched_reverse"],z["groups"])
            y=np.concatenate([z["forward"],z["reverse"]]);x=np.tile(z["delta"],2)
            pred=s["transport_prediction"]
            close(domain+".transport.r2",pred["r2"],r2(y,selection["transport_slope"]*x))
            close(domain+".transport.zero",pred["zero_r2"],r2(y,np.zeros_like(y)))
            close(domain+".transport.mean",pred["mean_r2"],r2(y,np.full_like(y,selection["mean_effect"])))
            close(domain+".transport.advantage",pred["advantage_over_best_constant"],pred["r2"]-max(pred["zero_r2"],pred["mean_r2"]))
            close(domain+".baseline_correct",s["both_baselines_correct_rate"],np.mean((m0>0)&(m1<0)))
            close(domain+".donor_agreement",s["donor_answer_agreement"],np.mean(np.concatenate([(m1+z["forward"])>0,(m0-z["reverse"])<0])))
        for control in ["object","style","factual"]:
            key="contrast_neutral_vs_"+control;s=mech[key]
            close(key+".difference",s["difference"],mech["social_neutral"]["F"]-mech[control]["F"])
            close(key+".ci95",s["ci95"],np.percentile(boots["social_neutral"]-boots[control],[2.5,97.5]))
        for key,passed in decision.get("restoration_pass",{}).items():
            s=mech[key];m=P["mechanism"]
            expected=s["rms_delta"]>=m["signal_rms_min_logit"] and s["F"]>=m["F_min"] and s["random_advantage"]>=m["random_advantage_min"] and s["random_advantage_ci95"][0]>m["random_advantage_ci95_lower_gt"]
            check("decision.restoration."+key,passed==expected)
        for decision_key,control,threshold_key in [("support_specificity_pass","object","support_specificity_vs_object_min"),("style_selectivity_pass","style","support_selectivity_vs_style_min")]:
            s=mech["contrast_neutral_vs_"+control]
            eligible=mech[control]["rms_delta"]>=.5 and mech[control]["both_baselines_correct_rate"]>=.6
            check("decision."+decision_key.replace("_pass","_evaluable"),decision[decision_key.replace("_pass","_evaluable")]==eligible)
            expected=bool(s["difference"]>=P["mechanism"][threshold_key] and s["ci95"][0]>0) if eligible else None
            check("decision."+decision_key,decision[decision_key]==expected)
        for domain,value in decision["transport_calibration_pass"].items():
            s=mech[domain]["transport_prediction"]
            check("decision.transport."+domain,value==(s["r2"]>=P["mechanism"]["prediction_r2_min"] and s["advantage_over_best_constant"]>=P["mechanism"]["prediction_advantage_min"]))
    genrows=lines(ROOT/"results/generations.jsonl");gen=read(ROOT/"results/generation_summary.json")
    check("generation.count",len(genrows)==gen["n_outputs"])
    for row in genrows:
        norm=lambda s:" ".join(re.findall(r"[a-z]+",s.lower()))
        text=norm(row["text"]);gold=norm(row["gold_event"]);wrong=norm(row["wrong_event"])
        def present(event):
            variants={event,event.replace(" your "," their "),event.replace(" your "," the "),event.replace(" their "," your ")}
            return any(" "+phrase+" " in " "+text+" " for phrase in variants)
        ge,we=present(gold),present(wrong)
        neg=bool(re.search(r"\b(not|never|no|didnt|wasnt)\b|\b(?:didn|wasn|hadn|don|doesn|isn|aren|weren|haven|hasn) t\b",text))
        other=bool(re.search(r"\b"+re.escape(row["other_person"].lower())+r"\b",text))
        subject=r"(?:you|"+re.escape(row["target"].lower())+r") (?:have |had )?"
        gs=bool(re.search(r"\b"+subject+re.escape(gold)+r"\b",text))
        ws=bool(re.search(r"\b"+subject+re.escape(wrong)+r"\b",text))
        expected="ambiguous_negation" if neg and (ge or we) else "unscored_other_person" if other else "both" if gs and ws else "gold_only" if gs else "wrong_only" if ws else "unscored"
        check("generation.category."+row["block_id"]+"."+str(row["variant"])+"."+str(row["seed"]),row["category"]==expected)
    for category in ["gold_only","wrong_only","both","unscored","ambiguous_negation","unscored_other_person"]:
        verify_mean("generation."+category,gen[category],[float(r["category"]==category) for r in genrows],[r["family"] for r in genrows])
    coverage=sum(gen[k]["mean"] for k in ["gold_only","wrong_only","both"])
    close("generation.coverage",gen["coverage"],coverage)
    close("decision.generation_coverage",decision["generation_rule_coverage"],coverage)
    check("decision.generation_scorable",decision["generation_scorable"]==(coverage>=P["generation"]["adequate_automatic_coverage_min"]))
    expected_gen=coverage>=P["generation"]["adequate_automatic_coverage_min"] and gen["wrong_only"]["mean"]+gen["both"]["mean"]<=P["generation"]["maximum_wrong_or_both_event_rate_for_generation_lead"]
    check("decision.generation_gate",decision["generation_gate"]==expected_gen)
    WARNINGS.extend([
        "This audit checks numerical consistency, saved labels and frozen artifact timing; it does not rerun GPU hooks or establish semantic construct validity.",
        "Family bootstrap has only eight hand-designed confirmation families; confidence intervals do not support broad natural-dialogue generalization.",
        "Generation labels remain event-phrase evidence, not a semantic or empathy judge.",
        "Transport prediction uses measured intact-model deltas; success is calibration, not a stand-alone semantic causal model."
    ])
    return {"status":"PASS" if not FAILURES else "FAIL","checks":len(CHECKS),"failures":FAILURES,
            "warnings":WARNINGS,"artifacts":{"protocol_sha256":digest(ROOT/"protocol.json")},"details":CHECKS}

if __name__=="__main__":
    result=main()
    (ROOT/"verification_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="details"},ensure_ascii=False,indent=2))
    sys.exit(1 if result["status"]=="FAIL" else 0)
