# Frozen pilot evaluation adapters

These adapters bind an accepted training checkpoint to the existing SynthDoG three-arm evaluation. They use the pilot inputs and logs under `/data/synthdog-doc/pilot-20261128`, its mounted JFS assets, and the unchanged `runtime_eval_v2` inference implementation.

The launcher and worker each read one byte string for both the acceptance digest and checkpoint identity. The worker also checks the requested arm before hashing the accepted weights and metadata and checking the frozen baseline contract. The unique pilot monitor starts the launcher in tmux after final training acceptance.

The deployed copies live in `eval_acceptance_bytes_v1/` under the pilot directory. Their hashes and registration are frozen separately; this directory provides the same source for review. A/C remain subject to the existing final-training gates. Runtime artifacts and model/data files are recorded in JFS, outside Git.

Run `python3 -m pytest synthdog_doc/ops/pilot_20261128/test_identity.py -q` to exercise the embedded Python identity checks without allocating resources. The tests stop the worker before the JFS integrity and GPU inference stages. `bash -n` checks shell syntax; successful local tests do not certify a completed evaluation.
