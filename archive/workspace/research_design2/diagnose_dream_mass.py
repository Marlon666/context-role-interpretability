"""Numerical audit of a saved candidate mass exceeding one by one FP32 ulp."""
import json
import torch
import engine as em

ext = em.ROOT / "external" / "dream"
rows = [json.loads(x) for x in (ext / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
saved = [json.loads(x) for x in (ext / "results" / "source_s17.jsonl").read_text(encoding="utf-8").splitlines()]
index = next(i for i, row in enumerate(rows) if row["id"] == "dream_test_12-438_q0")
start = index // 4 * 4
p = em.read(em.ROOT / "protocol.json")
p["evaluation"].update(batch=4, max_tokens=8192)
em.OUT = ext / "results" / "mass_diagnostic_logs"
em.OUT.mkdir(exist_ok=True)
engine = em.Engine(p)
engine.load(em.ROOT / "checkpoints" / "source_s17_step300.pt")
with torch.inference_mode():
    inputs, context, _ = engine.encode(rows[start:start+4])
    engine.gates(context, em.SPECS["full"])
    logits = engine.forward_logits(inputs)
    candidate = logits[:, engine.labels]
    m32 = (candidate.logsumexp(-1)-logits.logsumexp(-1)).exp()
    full64 = logits.double().logsumexp(-1)
    m64 = (candidate.double().logsumexp(-1)-full64).exp()
    records = []
    for j, row in enumerate(rows[start:start+4]):
        records.append({"id": row["id"], "saved": saved[start+j],
                        "candidate_logits_replayed": candidate[j].tolist(),
                        "fp32_mass_replayed": float(m32[j]), "fp64_mass_from_same_full_logits": float(m64[j]),
                        "fp32_candidate_logsumexp": float(candidate[j].logsumexp(-1)),
                        "fp32_full_logsumexp": float(logits[j].logsumexp(-1)),
                        "fp64_full_logsumexp": float(full64[j]),
                        "argmax_replayed": int(logits[j].argmax())})
target = records[index-start]
assert target["saved"]["logits"] == target["candidate_logits_replayed"]
assert target["saved"]["top_token_id"] == target["argmax_replayed"]
assert 0 <= target["fp64_mass_from_same_full_logits"] <= 1
assert abs(target["saved"]["mass"]-target["fp64_mass_from_same_full_logits"]) < 1e-5
out = {"status": "PASS", "scope": "Numerical diagnostic only; original predictions/statistics unchanged",
       "full_precision_note": "FP64 probability computed from the same saved-precision BF16-model logits, not an FP64 model forward.",
       "records": records, "source_sha256": em.digest(__file__),
       "original_prediction_sha256": em.digest(ext / "results" / "source_s17.jsonl")}
em.save(ext / "results" / "mass_numerical_diagnostic.json", out)
print(json.dumps(out), flush=True)
