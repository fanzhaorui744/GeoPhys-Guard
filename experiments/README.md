# Reproduce the controlled experiments (8D, 8E, 8F)

Run these commands from the repository root. [Working draft](../paper/GeoPhys-Guard.pdf) · [Published counts](../results/FINAL_TOPVENUE_METRICS.json) · [Report](../results/FINAL_TOPVENUE_MASTER_REPORT.md)

## 1. Check published statistics (CPU, no model or dataset)

Use a fresh Python 3.10 environment. The published analysis used NumPy 1.26.4, SciPy 1.13.1 and Shapely 2.1.2. Paired tests can vary with the SciPy version and tie handling.

```sh
python -m pip install -e . numpy==1.26.4 scipy==1.13.1 shapely==2.1.2
python experiments/audit.py
```

This recomputes exact two-sided McNemar tests from each seed's discordant orientation counts and sign tests from paired projection counts. It **does not** regenerate predictions. Expected paired denominators: 205 annotated-size and 185 first-prediction-size targets. For 8F the counts are 75 rooms with fewer projections, 20 ties and 5 with more.

## 2. Check the annotation boxes (CPU, no model)

Obtain the original `data/test-00000-of-00001.parquet` from [gradient-spaces/SSR-3DFRONT](https://huggingface.co/datasets/gradient-spaces/SSR-3DFRONT) under its terms. No room records, private paths, generated text or weights are distributed here. This example uses a separate work directory so it cannot mask missing model predictions in step 3.

```sh
python -m pip install pandas==2.3.3 pyarrow==25.0.0
export GPG_WORK_DIR="$PWD/work/geometry"
python experiments/prepare.py /path/to/test-00000-of-00001.parquet --geometry-only
python experiments/audit.py --mode gt
```

For PowerShell use `$env:GPG_WORK_DIR = "$PWD/work/geometry"` in place of `export`. The selector keeps non-rectangular rooms with at least five valid objects. From the 670 rooms, 416 have at least six vertices and 6–15 objects. Shuffle with Python seed 42, take 100, and check set membership against [rollout_ids.json](rollout_ids.json). The manifest retains the execution order, not sorted order. Scene indices refer to the filtered census, not parquet row indices.

Under the whole-scene **box** evaluator, 2/100 annotation layouts pass; 82 rooms have out-of-bounds footprints, 90 have intersecting boxes and 98 pass the clearance heuristic. These categories overlap. The original mesh geometry is not tested. The final evaluator uses 1e-5 m² for outside area per box and 1e-6 m³ for overlap per pair, plus item completeness and walkability. Its checks differ from the incremental gate. See [rollout.py](rollout.py) and [the verifier](../geophys_layout_guard/verifier.py).

## 3. Generate and evaluate (CUDA, no training)

Install the dependencies above, a compatible CUDA build of PyTorch (reference: 2.5.0+cu118), and the model dependencies below. Download [gradient-spaces/respace-sg-llm-1.5b](https://huggingface.co/gradient-spaces/respace-sg-llm-1.5b) to a local folder. Use a BF16-capable device with sufficient memory. The generation entry point checks CUDA and available memory and refuses the low-memory quantized path. Exact outputs and latency may differ with model files, hardware or software versions.

```sh
python -m pip install transformers==4.57.6 accelerate==1.15.0
export GPG_WORK_DIR="$PWD/work/full"
export GPG_MODEL=/path/to/respace-sg-llm-1.5b
python experiments/prepare.py /path/to/test-00000-of-00001.parquet
python experiments/run.py --phase all --workers 4
python experiments/audit.py --mode locked
```

PowerShell equivalents: `$env:GPG_WORK_DIR = "$PWD/work/full"` and `$env:GPG_MODEL = "D:/models/respace-sg-llm-1.5b"`. Without overrides the workspace is `work/` and model path is `<workspace>/models/respace-sg-llm-1.5b`. `prepare.py` refuses to replace an existing input. Use a fresh directory for a different model, dataset or config. Generation phases resume from previously completed JSONL records in the same directory. Do not run concurrent writers. Do not use `--geometry-only` for 8D.

Instead of `--phase all`, run these phases individually:

```sh
# 8D: greedy insertion from prepare.py, then three alternatives per failed case per seed
python experiments/run.py --phase draws --seeds 0 1 2
python experiments/run.py --phase eval_fixed_and_670 --seeds 0 1 2 --workers 4
# 8E: incremental direct projection baseline, then free-size ModeB
python experiments/run.py --phase directproj
python experiments/run.py --phase rigid_rollout100
# 8F: paired generation with locked dimensions and equal weights
python experiments/run.py --phase locked_rollout100
python experiments/audit.py --mode locked
```

`--limit 1` is available for an individual generation smoke test, not for the full 8D evaluation or `all`. Use the same command without the limit to complete the run. `--workers` controls CPU projection workers only. A new run creates outputs in `<workspace>/experiments/exp8_rigor_ablations/`; it never replaces the published metrics in `results/`.

| Study | Output | Reference check |
| --- | --- | --- |
| 8D | `exp8d_fixed_asset_and_670_consistency.json` | 663 vs 667 rigid successes; orientation 56.6% vs 64.2% for applicable GT-size targets |
| 8E | `exp8e_rollout100_modeb_rigid_summary.json` | 94 vs 99 complete and valid rooms; 4.73 vs 2.66 projections |
| 8F | `exp8f_locked_rollout100_summary.json` | 92 vs 92 rooms, 4.84 vs 2.99 projections, zero dimension difference |

The archived identifiers `exp8d_draws_349.jsonl` and `fixed_asset_gt_326` are retained for compatibility; read the recorded cohort sizes rather than inferring them from the names. The reference run covered a union of 320 rooms with 960 room-seed records. The 241 and 277 difficult cohorts overlap. Tests are paired by room, per seed, without multiplicity correction. In 8D, the 670-room audit uses cached greedy predictions and the first seed's alternatives, not an end-to-end timing run.

8E allows new proposals to change size but prohibits shrinking during rigid repair. It uses FullCov for ModeB. 8F locks annotation dimensions before each check and uses EqualWeight for both policies. The studies differ in metric and sampled trajectories; comparing 8E directly with 8F cannot isolate a pure size effect. Only the historical `vs_Orig_ModeB` shrink comparison needs an optional, separately obtained `experiments/exp5_gpt62sol_suite/todo3_rollout_respace100.jsonl` in the workspace. It is omitted when unavailable. The 8E rigid comparison does not use it.

A batched request generates three alternatives. Early stopping reduces candidates checked, not candidates generated. Reported time adds generation and logged CPU costs; it is not an independent end-to-end stopwatch. `scene_functional_disruption_rate` is the complement of ergonomic rule compliance, not an observed change to a particular relationship. `audit.py --mode locked` rechecks object counts, dimensions, validity, paired statistics and percentile intervals (50,000 paired room resamples, seed 42) using the generated 8F trajectories.
