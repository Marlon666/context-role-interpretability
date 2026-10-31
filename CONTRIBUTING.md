# Contributing

Start with [the overview](docs/research-overview.md), [measured benchmarks](docs/benchmarks.md), and [the roadmap](docs/roadmap-and-collaboration.md).

1. Open an experiment issue with a question, frozen comparisons, datasets/splits, metrics, and continuation/stop criteria.
2. Work on a branch. Do not overwrite historical outputs or edit source snapshots to make old hashes pass.
3. For a run, record the Git commit, config hash, data/model hashes, command, environment, seed, start/end time, and artifact location.
4. Report every preset comparison, including failures. Separate development choices, confirmatory tests, and post-hoc analyses.
5. Run `python tools/validate_repository.py`. For model-code changes, also run the relevant mathematical/behavioral checks and document them in the PR.
6. Have the other researcher review the claim, not just the code. Include denominators, confidence intervals, and plausible alternative explanations.

Never commit model weights, datasets, raw dialogue/news text, credentials, or virtual environments. Use an external artifact store agreed by the team and keep only checksums and retrieval instructions in Git. No such store has been configured by this snapshot.
