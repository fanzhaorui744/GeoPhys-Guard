# GeoPhys-Guard Master Benchmark Report

Generated: `2026-12-30T01:58:57`

> **Scope Policy**: Main narrative strictly centers on **non-rectangular 3D indoor scene layout generation** framed as **Constrained MAP Inference under Empirical LLM Priors** and **Verifier-Guided System-2 → System-1 Self-Distillation**. Single-object CAD generation (Exp 2) is omitted entirely. `HoloCode` (60 scenes, $K=5$) is presented strictly as a **Cross-Task Stress Test under Strong 2D Viewpoint Constraints**.

---

## 1. 670-Room Non-Rectangular Census (`todo1_v2_670_results.json`)
| Variant | Strict Valid (%) | 95% CI | OOB (%) | SAT Collision (%) | Walkable (%) | Mean Calls | Latency (s) |
|---|---:|---|---:|---:|---:|---:|---:|
| `S0` (Greedy) | 56.27 | [52.49, 59.98] | 24.33 | 26.72 | 99.08 | 1.00 | 3.06 |
| `S0_DiffGradOpt` | 63.73 | [60.02, 67.28] | 3.88 | 35.52 | 98.51 | 1.00 | 3.07 |
| `S0_DirectProj` | 99.85 | [99.16, 99.97] | 0.00 | 0.15 | 100.00 | 1.00 | 3.29 |
| `S1` (BoN-4) | 77.91 | [74.61, 80.89] | 9.10 | 14.92 | 98.80 | 4.00 | 12.29 |
| `S2_v1` | 97.76 | [96.34, 98.64] | 0.45 | 1.94 | 98.21 | 1.95 | 6.01 |
| **`S2_v2` (Ours)** | **100.00** | [99.43, 100.0] | **0.00** | **0.00** | **100.00** | 1.98 | 6.14 |

---

## 2. 150-Room Cross-Scale & Competitor Solvers (`LayoutVLM`, `Holodeck-DFS`)
- **ReSpace + GeoPhys-Guard v2 (Ours)**: **100.00%** strict valid (12.18s) vs `LayoutVLM_GPT62Sol` **61.33%** ($p = 6.94\times 10^-18$), `Holodeck_Grid15cm_DFS_GPT62` **88.00%** ($p = 7.63\times 10^-6$), `Holodeck_Grid10cm_DFS_GPT62` **86.67%** ($p = 1.91\times 10^-6$), `ReSpace_S0_DiffGradOpt` **12.67%** ($p = 7.35\times 10^-40$).
- **GPT-6.2-sol + GeoPhys-Guard v2 (Ours)**: **100.00%** strict valid at **1.27 mean calls / 25.95s**, vs unguarded `S0` **87.33%** ($p = 3.81\times 10^-6$) and `BoN-4` **97.33%** (69.82s).
- **Reasoning Effort Ablation ($N=30$)**: `medium` achieves 90.00% `S0` (10.87s) $\to$ **100%** with `S2` (1.10 calls); `high` achieves 83.33% `S0` (16.67s) $\to$ **100%** with `S2` (1.27 calls).

---

## 3. Upgrade 1: Empirical Prior + SE(2) MAP (`S2_v2`) vs. 1-Call `DirectProj`
- **Hard Rescued Failures ($N=145$, 80 floor)**: Ergonomic pair compliance **86.21% vs. 77.93%** ($p=0.0357$); Functional orientation OK **65.00% vs. 42.50%** ($p=0.000277$, mean orientation error `-22.70 deg`, Wilcoxon $p=0.00353$); Wall-back alignment **85.37% vs. 60.00%**.
- **Counterbalanced Double-Blind `gpt-6.2-sol` Vision Judge (90 rooms = 180 calls)**: **`S2_v2` 51 consistent wins vs. `DirectProj` 24 consistent wins** (`68.00%` non-tie win rate, two-sided binomial **$p = 0.00244$**).

---

## 4. Upgrade 3: Multi-Step Autoregressive Rollouts & Post-Hoc Whole-Scene MAP Ablation
- **100-Room ReSpace Rollouts**: `ModeA_Unguarded` **0.0%** $\to$ `ModeA_PostHoc_GradMAP` **1.0%** ($p=3.16\times 10^-30$) $\to$ `ModeA_PostHoc_FullSE2` **70.0%** (`3.34m` post-hoc shift, `25.71%` functional-pair disruption) vs. **`ModeB` 100.0%** (`15.48%` disruption, Wilcoxon $p=8.02\times 10^-6$, `0.2436m` sentinel-free mean clearance).
- **30-Room `gpt-6.2-sol` Rollouts**: `ModeA` 90.0% $\to$ `PostHoc_GradMAP` 83.33% $\to$ `PostHoc_FullSE2` 93.33% $\to$ **`ModeB` 96.67%** (100% walkable).

---

## 5. Independent Audits & 600-Call VLM Judge Calibration
- **2 cm 3D Voxel Audit**: `ReSpace_S2_v2` **100.0% (0 cm³ viol.)** & `GPT62Sol_S2_Ours` **100.0% (0 cm³ viol.)** vs. `LayoutVLM` 90.67% (`3,494 cm³`) & `ReSpace_S0` 15.33% (`63,097 cm³`).
- **Blender 5.2.3 LTS Articulated Multi-Part Mesh EXACT Boolean Audit ($N=50$)**: `S0` 62.0% (`430,905 cm³`) $\to$ `S1` 64.0% (`353,134 cm³`) $\to$ **`S2_v2` 96.0% (`33,099 cm³`, 0.0% furniture hit, 13× reduction)**.
- **600-Call Counterbalanced VLM Judge**: `gpt-6.2-sol` Vision `S2_v2 vs S0` = **98.21%** non-tie win rate ($p=2.44\times 10^-30$, 87.33% order-consistent); `S2_v2 vs S1` = **96.30%** non-tie win rate ($p=3.43\times 10^-26$, 94.00% order-consistent). Small `Qwen3-VL-2B` suffered 97.3–99.3% position bias.

---

## 6. Upgrade 2 (`Exp 7`): Zero-Leakage Verifier-Guided LoRA Self-Distillation
- **3-Level Leakage Audit**: Raw SSR `train/test` splits contained `1,105` house UUID and `612` polygon hash overlaps; purged to **0 overlaps** (`file_id`, `house_uuid`, `poly_hash`).
- **670-Room Pure $S_0$ (Zero Post-Proc)**: Base `56.27%` $\to$ RFT `55.82%` $\to$ **DPO `60.15%`** (McNemar $p = 0.1064$).
- **670-Room Guarded $S_2$**: Mean calls `1.97` $\to$ **`1.80`**, projection fallback `22.09%` $\to$ **`14.63%`**, end-to-end speedup **`1.32x`** at 100% strict validity.
- **100-Room Rollout**: `ModeA` final strict `0.00%` $\to$ **`1.00%`**; Guarded `ModeB` calls `21.91` $\to$ **`20.34`** (`13.7%` retry call savings, `1.19x` speedup, 99.00% strict valid).

---

## 7. Cross-Task Stress Test under Strong 2D Viewpoint Constraints (`HoloCode`, $N=60, K=5$)
- GT scenes themselves have **40.82%** cubic OBB pair penetration (`7.5235 m³`) due to isotropic `scale^3` bounds; thus non-penetration optimization reduces cubic penetration volume (`8.9857 -> 7.7169 m³`) and keeps cubic mIoU held-even (`0.3433` vs. `0.3460`, `Acc@0.25` `58.26%` vs. `57.85%`).
- Empirical spread $\sigma$ meaningfully tracks monocular occlusion error (Pearson $r=0.3671$, $p=3.90\times 10^-9$; occluded $\sigma=0.2058$m vs. unoccluded $0.1295$m).
- Removing semantic support classification (`M2_EqualWeight_Opt`) collapses `mIoU` to `0.1829` (`Ceiling_Err = 0.6887m`), proving semantic submanifolds are essential even under sparse 2D views.

---

## 8. Rigor & Attribution Ablations (Exp 8A / 8B / 8C)
- **Exp 8A (Fixed-Size Rigid $\mathrm{SE}(2)$ vs. Optional Shrink, $N=670$)**: Under strict fixed dimensions, `GeoPhys-Guard` achieves **99.40%** vs. `DirectProj` **98.96%**; optional $\le 20\%$ XY shrink resolves the remaining 4 rigid rooms to **100.00%**.
- **Exp 8B (Attribution & 5-Way MAP Ablation)**: Pure System-2 resampling on $N=145$ rooms drives the paired functional orientation jump (**42.50% -> 65.00%**, $p=0.000277$), whereas on the $N=148$ projected cohort `EqualWeight` (0.3882m pair L1), `DiagCov`, and `FullCov` ($48.47^\circ$ mean orient error) differ non-significantly ($p \ge 0.11$).
- **Exp 8C (Unconfounded Rollouts)**: Separates `ModeA` object completeness (**70.0%** ReSpace / **93.33%** GPT-6.2) from geometry-only feasibility (**100.0%** on complete $N=70$ subset), shows prior-based `PostHoc+Rec (Rigid)` reaches **93.0%**, and verifies live 1-call `Incremental_DirectProj` hits **94.0%** rigid (**100.0%** shrink) vs. `ModeB` **100.0%** ($p=0.03125$, $-42.1\%$ forced projections).

---

## 9. P1 Controlled Rigor Experiments (`exp8d` / `exp8e` / `exp8f`)
- **Latest 670-Room Strict-Rigid Consistency (`FullCov+Powell+AllowShrink=False`)**: `GeoPhys-Guard` achieves **667/670 (99.55%)** vs. `S0_DirectProj` `663/670` (`98.96%`, McNemar $p=0.125$).
- **3-Seed Fixed-Asset Semantic Preservation Benchmark (`seeds=[0,1,2]`, Canonical GT Categories & Locked W/H/D)**: Without subset conditioning, **`Resampling_EqualMAP`** beats `DirectProj` across **all 3 seeds** on both GT-size ($N=241$, $N_{\text{or}}=205$: **64.23% $\pm$ 0.61%** vs. `56.6%`, $p=[0.01254, 0.00763, 0.00904]$) and $S_0$-size sensitivity ($N=277$, $N_{\text{or}}=185$: **61.98% $\pm$ 0.25%** vs. `54.6%`, $p=[0.00936, 0.02431, 0.02412]$). `FullCov` (`62.11%` GT / `61.26%` $S_0$-sz) adds no significant gain over `EqualWeight` ($p \ge 0.21$ GT, $p \ge 0.58$ $S_0$-sz), though on unified Sys2 early-exit subsets the resampling policy is compared with DirectProj, not with other covariance variants.
- **Fair Strict-Rigid Free-Size `ModeB` 100-Room Rollout (`exp8e`)**: **`99/100 (99.00%)`** (CI95 `[94.55, 99.82]%`, 100.0% completeness, only `#245` unsolved), ergonomic rule violations **16.45%**, orient OK **58.79%**, cutting forced projections by **43.76%** (`2.66 vs. 4.73`, 78/100 wins, Wilcoxon $p=9.40\times 10^{-13}$, CI95 `[1.64, 2.51]`; `15.02` gen req / `24.14` cands gen / `21.29` ver per room), no significant difference detected vs. ShrinkOpt `ModeB` (`p=1.0`, disrupt `p=0.622`).
- **Controlled Bit-Identical Locked-Dimension Rollout (`exp8f`)**: Locking both `Incremental DirectProj` and `ModeB` to bit-identical GT asset dimensions (`1046` objects, `max_size_diff=0.0` m) yields strict validity of **`92.00%` vs. `92.00%`** (McNemar $p=1.0$), with 91 joint successes, seven joint failures and one unique success per arm. This is not a packing bound. Mean recorded time increases from 34.87 to 54.91 s/room; neither the orientation nor the ergonomic violation difference is significant. Selective resampling reduces projections by **38.22%** (`2.99 vs. 4.84`, 75/100 wins, Wilcoxon $p=7.20\times 10^{-14}$, sign $p=4.25\times 10^{-17}$, CI95 `[1.51, 2.21]`).
