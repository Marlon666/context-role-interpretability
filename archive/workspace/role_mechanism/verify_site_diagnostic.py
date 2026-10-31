"""Independent CPU-only audit of the exploratory DEV site diagnostic."""
import json
import hashlib
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import verify_roles as v

ROOT = Path(__file__).resolve().parent
SITE = ROOT/"site_diagnostic_run"
OUT = SITE/"results"
SITES = ("context_end","question_end")
METHODS = ("full_vector","same_norm_random101")


def row_stats(raw):
    return {"rows":len(raw),"strict_accuracy":float(np.mean([r["correct"] for r in raw])),
        "invalid_rate":float(np.mean([r["invalid"] for r in raw])),"tie_rate":float(np.mean([r["tie"] for r in raw])),
        "mean_candidate_mass":float(np.mean([r["candidate_mass"] for r in raw])),
        "max_cache_discrepancy_norm":max((r.get("cache_discrepancy_norm",0) for r in raw),default=0),
        "mean_actual_delta_norm":float(np.mean([r.get("actual_delta_norm",0) for r in raw]))}


def contrast(left, right):
    other = {p["pair_id"]:p for p in right}; result = {}
    if set(other) != {p["pair_id"] for p in left}: raise ValueError("Unpaired site comparison")
    for metric in ("target_correct","untouched_correct","joint_correct","untouched_harm"):
        merged = [{**p,"difference":float(p[metric])-float(other[p["pair_id"]][metric])} for p in left]
        denominator = (lambda p:p["untouched_baseline_correct"]) if metric=="untouched_harm" else None
        value = v.bootstrap(merged,lambda p:p["difference"],denominator)
        value["by_family"] = {str(f):float(np.mean([p["difference"] for p in merged if p["family"]==f])) for f in sorted({p["family"] for p in merged})}
        value["matched_length"] = v.bootstrap([p for p in merged if p["token_length_matched"]],lambda p:p["difference"],denominator)
        result[metric] = value
    return result


def token_checks(audit, rows, saved, lengths):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ROOT.parent/"models/Qwen3-4B",local_files_only=True)
    by = {(r["id"],r["site"]):r for r in saved}; prefixes = {}
    audit.check("complete_unique_site_token_audit",len(by)==len(saved)==864)
    for row in rows:
        text = tokenizer.apply_chat_template([{"role":"user","content":row["user"]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc = tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        start = text.index(row["user"])
        for site in SITES:
            end = row["context_end"] if site=="context_end" else row["question_start"]+len(row["question"])
            boundary = row["question_start"] if site=="context_end" else end+2
            point = start+end-1
            hits = [i for i,(a,b) in enumerate(enc["offset_mapping"]) if a<=point<b]
            audit.check(row["id"]+site+".unique_site_token",len(hits)==1)
            pos = hits[0]; a,b = enc["offset_mapping"][pos]
            audit.check(row["id"]+site+".no_future_characters",b<=start+boundary)
            key = row["context_id"]+"|"+site+"|"+row["role"]
            prefix = enc["input_ids"][:pos+1]; prefixes[key] = prefix
            expected = {"id":row["id"],"context_id":row["context_id"],"site":site,"role":row["role"],"cache_key":key,
                "point_char":end-1,"user_relative_token_span":[a-start,b-start],"token_index_unpadded":pos,
                "token_id":enc["input_ids"][pos],"token_text":text[a:b],"boundary_char":boundary,
                "prefix_length":len(prefix),"prefix_sha256":hashlib.sha256(json.dumps(prefix,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),"question":row["question"]}
            audit.compare(row["id"]+site+".token_audit",by[(row["id"],site)],expected)
            audit.compare(key+".length",lengths[key],len(prefix))
    for context in {r["context_id"] for r in rows}:
        audit.check(context+".context_site_query_independent",prefixes[context+"|context_end|owner"]==prefixes[context+"|context_end|reporter"])
    return prefixes


def finish(audit):
    passed = audit.checks>0 and not audit.failed and not audit.missing
    report = {"status":"PASS" if passed else "FAIL","passed":passed,"checks":audit.checks,"failed_checks":audit.failed,
        "failures":audit.failures,"missing_inputs":audit.missing,"input_sha256":audit.hashes,"derived":audit.derived,
        "timestamp_utc":datetime.now(timezone.utc).isoformat(),"verifier_sha256":v.digest(__file__),
        "independent_arithmetic_sha256":v.digest(ROOT/"verify_roles.py"),
        "runtime":"CPU-only independent reconstruction; no model loaded or experimental modules imported",
        "limitations":["Exploratory reuse of DEV: 24 bases and two grammar families. It is not additional held-out confirmation and does not change the main study's gates.",
            "Question-end states include the role-specific question; positive effects would not establish an unconditioned pure-role representation.",
            "A single shared random direction is a perturbation-size control, not broad evidence across random interventions.",
            "The by_family field for untouched_harm is a difference per all pairs, while its headline estimate and matched_length estimate condition on baseline-correct untouched answers.",
            "Saved predictions/paired statistics and numerical diagnostics are independently recomputed; live GPU activations are not replayed.",
            "Effects comparable to self-cache BF16 sensitivity cannot establish a semantic intervention effect."]}
    OUT.mkdir(parents=True,exist_ok=True)
    destination = OUT/"verification_site.json"
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"status":report["status"],"checks":audit.checks,"failed":audit.failed,"missing":len(audit.missing),"report":str(destination)},ensure_ascii=False))
    return 2 if audit.missing else 0 if passed else 1


def main():
    audit = v.Audit()
    try:
        protocol = audit.read(ROOT/"site_protocol.json")
        registration = audit.read(OUT/"preregistration.json")
        preflight = audit.read(OUT/"preflight.json")
        summary = audit.read(OUT/"summary.json")
        integrity = audit.read(OUT/"integrity.json")
        status = audit.read(OUT/"status.json")
        audit.compare("complete",status["event"],"complete")
        audit.compare("frozen_before_outputs_flag",registration["diagnostic_gpu_outputs_exist"],False)
        for name,expected in registration["sources"].items():
            audit.hashes[str(ROOT/name)] = v.digest(ROOT/name)
            audit.compare("source."+name,v.digest(ROOT/name),expected)
        for name,expected in registration["data"].items():
            audit.hashes[str(SITE/"data"/name)] = v.digest(SITE/"data"/name)
            audit.compare("data."+name,v.digest(SITE/"data"/name),expected)
        for name,expected in registration["main_evidence_read"].items():
            audit.hashes[str(ROOT/"results"/name)] = v.digest(ROOT/"results"/name)
            audit.compare("main_evidence."+name,v.digest(ROOT/"results"/name),expected)
        audit.compare("fixed_protocol_layers",protocol["fixed_layers"],{"owner":[9,20],"reporter":[11,22]})
        audit.compare("fixed_methods",protocol["methods"],list(METHODS))
        contexts = audit.read(SITE/"data/dev_contexts.jsonl","rows")
        original_contexts = audit.read(ROOT/"data/dev_contexts.jsonl","rows")
        audit.compare("exact_original_dev_contexts",contexts,original_contexts)
        rows = audit.read(SITE/"data/dev_rows.jsonl","rows")
        expected_rows = [v.question(c,role,0) for c in contexts for role in v.ROLES]
        audit.compare("native_rows_unchanged",rows,expected_rows)
        audit.check("only_dev",len(contexts)==216 and len(rows)==432 and {c["split"] for c in contexts}=={"dev"} and len({c["block_id"] for c in contexts})==24 and len({c["family"] for c in contexts})==2)
        lengths = audit.read(SITE/"data/prefix_lengths.json")
        prefixes = token_checks(audit,rows,audit.read(SITE/"data/site_token_audit.jsonl","rows"),lengths)
        activations = audit.read(OUT/"dev_site_activations.pt","torch")
        audit.compare("captured_layers",activations["layers"],[9,11,20,22])
        audit.check("complete_question_specific_site_cache",set(activations["cache"])==set(prefixes))
        for key,layer_values in activations["cache"].items():
            audit.check(key+".all_layers_finite",set(layer_values)=={9,11,20,22} and all(bool(v.torch.isfinite(t).all()) for t in layer_values.values()))
        random = audit.read(OUT/"random_direction.pt","torch")
        dim = random["random101"].shape[0]
        expected_random = v.torch.randn(dim,1,generator=v.torch.Generator().manual_seed(101)); expected_random /= expected_random.norm()
        audit.check("shared_random_direction_reproduced",v.torch.allclose(random["random101"],expected_random,atol=1e-7) and random["same_direction_all_sites_layers"] and random["seed"]==101)
        baseline = {}; clean = {}
        for site in SITES:
            raw = audit.read(OUT/f"dev_baseline_{site}.jsonl","rows")
            baseline[site] = v.check_predictions(audit,raw,rows,site+".baseline")
            clean[site] = [{k:value for k,value in p.items() if k!="site"} for p in raw]
            audit.check(site+".correct_metadata",all(p["site"]==site for p in raw))
            audit.compare(site+".baseline_summary",summary["baseline"][site],row_stats(raw))
        audit.compare("same_native_baseline_at_both_sites",clean["context_end"],clean["question_end"])
        main_baseline = audit.read(ROOT/"results/dev_baseline.jsonl","rows")
        current = clean["context_end"]
        main_comparison = {"available":True,"exact":main_baseline==current,
            "changed_predictions":sum(a["pred"]!=b["pred"] for a,b in zip(main_baseline,current)),
            "changed_correctness":sum(a["correct"]!=b["correct"] for a,b in zip(main_baseline,current)),
            "max_logit_difference":max(abs(x-y) for a,b in zip(main_baseline,current) for x,y in zip(a["logits"],b["logits"]))}
        audit.compare("main_baseline_comparison",integrity["main_baseline_comparison"],main_comparison)
        pair_sets = {}; raw_sets = {}; expected_run_keys = []
        for role in v.ROLES:
            pair_rows = v.intervention_rows(contexts,role,(0,))
            audit.compare(role+".formal_graph_pair_rows",audit.read(SITE/f"data/dev_{role}_pair_rows.jsonl","rows"),pair_rows)
            base_cf = []
            for row in pair_rows:
                original = baseline["context_end"][row["context_id"]+"_"+row["role"]+"_a0"]
                pred = dict(original); pred.update({key:row[key] for key in ("id","pair_id","donor_context_id","target_role","target_before","target_after")})
                pred.update(correct=pred["pred"]==row["correct_letter"] and not pred["tie"],expected_letter=row["correct_letter"])
                base_cf.append(pred)
            local_lengths = {c["id"]:lengths[c["id"]+"|context_end|owner"] for c in contexts}
            no_pairs = v.pair_records(base_cf,pair_rows,baseline["context_end"],contexts,local_lengths)
            audit.compare(role+".no_intervention_pairs",audit.read(OUT/f"dev_{role}_no_intervention_pairs.jsonl","rows"),no_pairs)
            audit.compare(role+".no_intervention_summary",summary["runs"][role+"_no_intervention"],v.pair_summary(no_pairs))
            expected_run_keys.append(role+"_no_intervention")
            for layer in protocol["fixed_layers"][role]:
                for site in SITES:
                    local_lengths = {c["id"]:lengths[c["id"]+"|"+site+"|owner"] for c in contexts}
                    for method in METHODS:
                        runid = f"{role}_l{layer}_{site}_{method}"; expected_run_keys.append(runid)
                        raw = audit.read(OUT/f"dev_{runid}.jsonl","rows")
                        v.check_predictions(audit,raw,pair_rows,runid)
                        audit.check(runid+".method_metadata",all(p["site"]==site and p["diagnostic_method"]==method and p["layer"]==layer and p["method"]==("full_vector" if method=="full_vector" else "random_rank_matched_101") for p in raw))
                        pp = v.pair_records(raw,pair_rows,baseline["context_end"],contexts,local_lengths)
                        pair_sets[runid] = pp; raw_sets[runid] = raw
                        audit.compare(runid+".pairs",audit.read(OUT/f"dev_{runid}_pairs.jsonl","rows"),pp)
                        expected = v.pair_summary(pp); expected["row_diagnostics"] = row_stats(raw)
                        audit.compare(runid+".summary",summary["runs"][runid],expected)
                    full = {p["id"]:p for p in raw_sets[f"{role}_l{layer}_{site}_full_vector"]}
                    controls = raw_sets[f"{role}_l{layer}_{site}_same_norm_random101"]
                    audit.check(f"{role}.{layer}.{site}.all_norms_matched",all(abs(p["delta_norm"]-full[p["id"]]["delta_norm"])<=1e-4+1e-4*full[p["id"]]["delta_norm"] for p in controls))
        audit.compare("all_fixed_runs_reported",sorted(summary["runs"]),sorted(expected_run_keys))
        expected_contrasts = {}; compact = {}
        for role in v.ROLES:
            for layer in protocol["fixed_layers"][role]:
                for method in METHODS:
                    left = f"{role}_l{layer}_question_end_{method}"
                    right = f"{role}_l{layer}_context_end_{method}"
                    key = f"{role}_l{layer}_{method}"
                    expected_contrasts[key] = {"left":left,"right":right,"question_end_minus_context_end":contrast(pair_sets[left],pair_sets[right])}
                    if method=="full_vector":
                        compact[f"{role}_l{layer}"] = {"context_end":{metric:summary["runs"][right]["all"][metric] for metric in ("target_correct","untouched_correct","joint_correct","untouched_harm")},
                            "question_end":{metric:summary["runs"][left]["all"][metric] for metric in ("target_correct","untouched_correct","joint_correct","untouched_harm")},
                            "site_differences":expected_contrasts[key]["question_end_minus_context_end"]}
                for site in SITES:
                    left = f"{role}_l{layer}_{site}_full_vector"
                    right = f"{role}_l{layer}_{site}_same_norm_random101"
                    expected_contrasts[f"{role}_l{layer}_{site}_full_minus_random"] = {"left":left,"right":right,"full_vector_minus_same_norm_random101":contrast(pair_sets[left],pair_sets[right])}
        audit.compare("all_fixed_contrast_keys",sorted(summary["contrasts"]),sorted(expected_contrasts))
        audit.compare("all_independent_paired_contrasts",summary["contrasts"],expected_contrasts)
        self_checks = {}
        for site in SITES:
            for layer in (9,11,20,22):
                raw = audit.read(OUT/f"dev_self_cache_{site}_l{layer}.jsonl","rows")
                self_rows = [{**row,"donor_context_id":row["context_id"]} for row in rows]
                by = v.check_predictions(audit,raw,self_rows,f"self_cache.{site}.{layer}")
                base = baseline[site]
                expected = {**row_stats(raw),"changed_predictions":sum(pred["pred"]!=base[key]["pred"] for key,pred in by.items()),
                    "changed_correctness":sum(pred["correct"]!=base[key]["correct"] for key,pred in by.items()),
                    "max_logit_difference":max(abs(x-y) for key,pred in by.items() for x,y in zip(pred["logits"],base[key]["logits"]))}
                self_checks[f"{site}_l{layer}"] = expected
            replay = audit.read(OUT/f"dev_replay_{site}.jsonl","rows")
            audit.compare(site+".complete_raw_replay",replay,list(baseline[site].values()))
        audit.compare("self_cache_integrity",integrity["self_cache"],self_checks)
        audit.compare("self_cache_summary",summary["self_cache"],self_checks)
        audit.compare("integrity_flags",integrity,{"parameter_bytes_unchanged":True,"sites_baseline_identical":True,
            "replay":{site:{"exact":True,"rows":432} for site in SITES},"all_hooks_removed":True,"sources_unchanged":True,"cached_site_question_contexts":864})
        main_integrity = audit.read(ROOT/"results/integrity.json")
        audit.check("same_unchanged_base_model",integrity["before"]==integrity["after"]==main_integrity["model_before"])
        events = audit.read(OUT/"events.jsonl","rows")
        started = next(e["time"] for e in events if e["event"]=="site_start")
        main_status = audit.read(ROOT/"results/status.json")
        audit.check("main_finished_before_site_gpu",main_status["event"]=="complete" and main_status["time"]<=started)
        frozen = datetime.fromisoformat(registration["frozen_at_utc"]).timestamp()
        audit.check("site_frozen_before_gpu",frozen<=started)
        audit.compare("scope_dimensions",summary,{"n_dev_bases":24,"n_dev_families":2,"n_dev_contexts":216,"n_baseline_rows":432,"fixed_layers":{"owner":[9,20],"reporter":[11,22]}})
        audit.compare("preflight_dimensions",preflight,{"status":"PASS","model_loaded":False,"contexts":216,"rows":432,"site_rows":864,"paired_rows_per_role":864,"unique_cache_keys":864})
        audit.derived = {"full_vector_site_comparisons":compact,"self_cache_checks":self_checks,
            "main_baseline_comparison":main_comparison,
            "numeric_diagnostics":{runid:row_stats(raw) for runid,raw in raw_sets.items()}}
        audit.check("no_gpu_initialized",not v.torch.cuda.is_initialized())
        audit.check("no_experiment_modules_imported",all(name not in sys.modules for name in ("site_diagnostic","run_roles","engine","dataset_roles")))
    except Exception as error:
        audit.check("required_artifact_or_global_check",False,error=repr(error))
    return finish(audit)


if __name__=="__main__":
    raise SystemExit(main())
