# Reproduction

There are three different activities: checking this exported evidence, running a new experiment, and exactly replaying a historical run. They require different assets. **This snapshot does not make every historical experiment a one-command replay.**

## 1. Check the repository without data or GPU

From the repository root:

```bash
python tools/validate_repository.py
```

This checks original/exported source hashes, F1 arithmetic, subset denominators, failed noninferiority decisions, Python syntax, English text, and local documentation links. It does not certify the scientific validity of every historical run.

## 2. Install current RAMS dependencies

The measured environment used Python 3.12, PyTorch **2.8.0+cu128**, Transformers **4.57.1**, NumPy **2.2.6**, and safetensors **0.8.0**, on an RTX 5090 with 32 GB VRAM. This is the tested version set, not a claim that it is the newest release.

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on Linux. Install a PyTorch build appropriate to the machine. For the tested CUDA configuration:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-rams.txt
python tools/check_model_math.py
```

The original checks run on CPU and cover window preparation, unordered span assignments, valid-span decoding, duplicate-preserving merging, and F1. They do not load pretrained weights or train a model. The GPU runner requires CUDA; it is not a CPU-training entry point.

## 3. Acquire assets separately

```bash
python tools/fetch_rams.py
```

The download comes from the RAMS authors and is checked against the release hash recorded in the original study. Read [data and artifact notes](artifacts-and-data.md) first.

Provide a local `distilbert-base-uncased` model snapshot containing config, tokenizer files, and weights. A new download can be made explicitly with the installed Hugging Face client:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='distilbert/distilbert-base-uncased', revision='main', local_dir='.assets/distilbert-base-uncased')"
```

`main` is a moving upstream revision. For exact input provenance, record an immutable revision and verify the downloaded hashes; a fresh run records local input hashes. A new upstream snapshot must not be described as the original weights solely because its model name matches.

## 4. Stage and prepare a fresh experiment

```bash
python tools/create_rams_run.py --name seed17-rerun --rams-dir .assets/rams/RAMS_1.0c --model-dir .assets/distilbert-base-uncased --prepare
```

This creates `.runs/seed17-rerun/`, copies the original preparation/training computations unchanged, writes a new English protocol, copies the small RAMS directory into the expected layout, and prepares complete TRAIN/DEV data. It refuses to overwrite a run. The new manifest hashes are expected to differ from historical locks because paths/configuration metadata differ. No TEST model inference occurs.

Then train all three seed-17 arms:

```bash
python .runs/seed17-rerun/research_rams_roles/training_runner.py --train
```

Alternatively, replace `--prepare` by `--train` when creating a new run. Results, checkpoints, raw scores, and the DEV-selected epoch/threshold are written beneath that run directory. This launches substantial training; the packaging validation did not execute it.

## 5. Historical multi-seed and causal replay

The current code archive includes `repeat_runner.py`, `causal_runner.py`, `cross_story_runner.py`, confirmation runners, lexical controls, and independent verifiers. Their historical workflows require original prepared arrays, checkpoints, raw outputs, and **exact** frozen protocols/manifests. English `evidence/` views are not replacements for those locks.

For exact replay, obtain the original artifacts from the existing local research workspace, restore the original layout and byte-identical manifests, and run the corresponding verifier. See the code and [artifact map](artifacts-and-data.md). For a new study, create new prospective manifests after preparation; do not disable a checksum assertion or substitute historical hashes. The convenience launcher currently covers the original seed-17 TRAIN/DEV pipeline only.

## Older experiments

The archived empathy and Qwen pipelines have their original local path and dependency assumptions. Their source and aggregate outcomes are available for inspection, but this repository does not claim that all of them run with `requirements-rams.txt`. LoRA/generative phases additionally require their original base weights, adapters, tokenizer versions, data splits, and protocols. These assets remain local. Treat porting a historical stage as a new, reviewed change and verify numerical equivalence before comparing results.
