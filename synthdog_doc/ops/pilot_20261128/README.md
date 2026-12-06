# Frozen pilot evaluation adapters

These adapters bind an accepted training checkpoint to the existing SynthDoG three-arm evaluation. They use the pilot inputs and logs under `/data/synthdog-doc/pilot-20261128`, its mounted JFS assets, and the unchanged `runtime_eval_v2` inference implementation.

The launcher and worker each read one byte string for both the acceptance digest and checkpoint identity. The worker also checks the requested arm before hashing the accepted weights and metadata and checking the frozen baseline contract. The unique pilot monitor starts the launcher in tmux after final training acceptance.

The deployed copies live in `eval_acceptance_bytes_v1/` under the pilot directory. Their hashes and registration are frozen separately; this directory provides the same source for review. A/C remain subject to the existing final-training gates. Runtime artifacts and model/data files are recorded in JFS, outside Git.

Run `python3 -m pytest synthdog_doc/ops/pilot_20261128/test_identity.py -q` to exercise the embedded Python identity checks without allocating resources. The tests stop the worker before the JFS integrity and GPU inference stages. `bash -n` checks shell syntax; successful local tests do not certify a completed evaluation.

The [candidate layout census](audit_candidate_layouts.py) is the review copy of the executed
`raw_layout_population_20261204_v2/audit_raw.py` under the pilot directory. It reads the
original source inventory and the plan in read-only mode. In the deployed run, its sibling
`frozen/` directory contains the exact [page builder](../../scripts/prepare_pilot_synthetic.py)
and [element builder](../../scripts/prepare_pilot_elements.py) in this commit. Their SHA-256
digests are `5be132a387ed3764840dd3763b6281ba9ad2b35870ca1fb6085bd1415a92f0a3` and
`6b1e67311854820153924bd0c24120c627cb7c74ad689cf2d7c8a18db5138893`, respectively.
The repository copy is for inspection; the mounted inputs and immutable output belong to
the deployed run. It decodes and
replays exclusions in memory; its only output is an aggregate report, opened exclusively
to protect the archived result. The repository copy has the same Python syntax tree as the
executed program. See the [population and crop counts](../../docs/pilot_page_mix_20261203.md).

On the [official benchmark page](https://mmdata-wb.iap.platform.shaipower.com/docintel/synthdog-doc/benchmark.html),
the post-cleaning column counts normally returned or length-truncated predictions that
were blank after Markdown cleanup. In the original local-model score inputs,
`official1651/score_inputs_local/collect_stats.json` (SHA-256
`7bae03e619c6f246e491889b0d61c29cfead8ed4ab327fcd5487dfd0211c2999`),
this count was zero for Qwen3.5-4B and MinerU2.5-Pro. PaddleOCR-VL-1.6 supplied Markdown
directly, so the cleaning count does not apply. Its two empty predictions are included
in the separate empty/failed column and the 1,651 scored pages.

Once an A input-count worker has exited successfully, run
`python3 synthdog_doc/scripts/pilot_promote_exposure.py --root <pilot-root> --folder <verified-milestone>`
to preview the exact count for both the benchmark and the hourly reports; add
`--apply --wait-seconds 280` to register it for their next refresh. This uses only the local,
independently read-back counts. It checks that each result extends the previously registered
training attempt and prefix, updates only the count and its evidence reference under the
publishers' locks, and preserves historical hourly archives. Repeating a registered
milestone leaves the metadata unchanged. A publication failure is separate from a successful
training-data audit.
