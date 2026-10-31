"""Engineering-only checks on the first eight original validation examples."""
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from engine import DualReadout, batch, state_hash, cache_head_outputs, predict, predict_with_heads
from run_training import OLD, ROOT, P, data, dump, sha
from source_channel import run_source_channel

dev = data("val")
enc = {k: v[:8] for k, v in dev["natural_enc"].items()}
model = DualReadout(OLD / P["start_checkpoint_pattern"].format(seed=17), 17).to("cuda").eval()
before = state_hash(model)
with torch.inference_mode():
    wrapped = model(**batch(enc, slice(None)))
    original = model.empathy_model(**batch(enc, slice(None))).logits
    wrapper_exact = torch.equal(wrapped["empathy"], original)
assert wrapper_exact
cache = cache_head_outputs(model, enc, batch_size=8)
baseline = predict(model, enc, batch_size=8)
self_patch = predict_with_heads(model, enc, cache, {i: list(range(12)) for i in range(6)}, batch_size=8)
assert all(np.array_equal(baseline[k], self_patch[k]) for k in baseline)
tokenizer = AutoTokenizer.from_pretrained(OLD / "models" / P["model"], local_files_only=True)
diagnostic = run_source_channel(model, enc, [r["id"] for r in dev["natural"][:8]],
                                cls_token_id=tokenizer.cls_token_id, sep_token_id=tokenizer.sep_token_id,
                                batch_size=8)
assert state_hash(model) == before
out = {"status": "PASS", "scope": "engineering_only_first8_val_seed17_no_effect_selection",
       "wrapper_exact": wrapper_exact, "all_head_self_patch_exact": True, "parameters_unchanged": True,
       "source_checks": diagnostic["checks"],
       "input_ids": [r["id"] for r in dev["natural"][:8]],
       "source_hashes": {n: sha(ROOT/n) for n in ("engine.py", "source_channel.py", "run_training.py", "smoke_check.py")}}
dump(ROOT / "results" / "engineering_smoke.json", out)
print(json.dumps(out), flush=True)
