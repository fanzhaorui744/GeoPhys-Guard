<p align="center">
  <img src="assets/hero_banner.svg" alt="GeoPhys-Guard Banner" width="100%" />
</p>

<p align="center">
  <a href="https://fanzhaorui744.github.io/GeoPhys-Guard/">
    <img src="https://img.shields.io/badge/🌐%20Live%20Project%20Page-Interactive%20Demo-0ea5e9?style=for-the-badge" alt="Live Project Page"/>
  </a>
  <img src="https://img.shields.io/badge/📄%20Paper-Coming%20Soon-6366f1?style=for-the-badge" alt="Paper Coming Soon"/>
  <a href="results/FINAL_TOPVENUE_METRICS.json">
    <img src="https://img.shields.io/badge/📊%20Strict%20Valid-99.55%25%20Rigid%20%7C%20100%25%20Opt-10b981?style=for-the-badge" alt="99.55% Rigid / 100% Optional Shrink Valid"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-slate?style=for-the-badge" alt="MIT License"/>
  </a>
</p>

<p align="center">
  <strong>Beyond collision-free layouts: selective test-time reasoning &amp; constrained SE(2) inference for functional 3D indoor scenes.</strong><br/>
  Sub-2 ms Tier-0 gate (Polygon OOB + 15-axis SAT + 2D Minkowski walkability) + Selective System-2 SE(2) MAP + Zero-Leakage Verifier-DPO self-distillation.
</p>

---

## Live Rollout & Procedural 3D Mesh Visuals

<p align="center">
  <img src="assets/rollout_demo.gif" alt="12-Step Autoregressive Rollout: Unguarded Collapse vs GeoPhys-Guard" width="96%"/><br/>
  <sub><b>12-Step Empty-to-Full Rollout (Real 3D-FRONT Non-Rectangular Room):</b> Unguarded autoregressive generation compounds collisions to <b>0%</b> final validity (with 30% of rooms omitting objects; 34/1,046 total), whereas incremental <b>GeoPhys-Guard</b> sustains <b>100.0%</b> completeness and strict 0 cm feasibility.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <b>Blender 5.2.3 LTS Procedural Mesh Audit (13.0× Less Interpenetration)</b><br/>
      <img src="assets/blender_studio_plate.png" width="100%" alt="Blender 5.2 Studio Comparison"/>
    </td>
    <td width="50%" align="center">
      <b>Online Selective SE(2) MAP + Offline Verifier-DPO Architecture</b><br/>
      <img src="assets/figures/fig1_framework_overview.png" width="100%" alt="GeoPhys-Guard Architecture"/>
    </td>
  </tr>
</table>

---

## Headline Results

| Method / Backbone | Scope | Strict 0cm Valid | OOB | SAT Col. | Voxel Valid | Mean Calls / Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ReSpace-1.5B `S0` (Greedy) | 670 Rooms | 56.27% | 24.33% | 26.72% | — | 1.00 / 3.06s |
| ReSpace-1.5B `DiffGradOpt` | 670 Rooms | 63.73% | 3.88% | 35.52% | — | 1.00 / 3.07s |
| ReSpace-1.5B `DirectProj` (Rigid / Shrink*) | 670 Rooms | 98.96% / 99.85%* | 0.00% | 0.15%* | — | 1.00 / 3.29s |
| **ReSpace-1.5B + GeoPhys-Guard (Census / Latest Rigid)** | **670 Rooms** | **99.40% / 99.55% (100%*)** | **0.00%** | **0.00%*** | **100.00%*** | **1.98 / 6.14s** |
| ReSpace-1.5B `ModeB` 100-Room Rollout (Free Rigid / Shrink*) | 100 Rollouts | 99.00% / 100.00%* | 0.00%* | 0.00%* | 100.00%* | 15.02 req (`-43.8%` proj) / 55.64s |
| ReSpace-1.5B `ModeB` vs `Inc. DirectProj` (Locked GT Sizes) | 100 Locked | 92.00% vs 92.00% ($p=1.0$) | — | — | — | `2.99 vs 4.84` proj (`-38.2%`, $p=7.2\times 10^{-14}$) |
| LayoutVLM GradSolver (`gpt-6.2-sol`) | 150 Hard | 61.33% | 28.67% | 5.33% | 90.67% | 1.00 / 35.63s |
| Holodeck-DFS 15 cm (`gpt-6.2-sol`) | 150 Hard | 88.00% | 2.00% | 3.33% | — | 1.00 / 7.05s |
| **GPT-6.2-sol + GeoPhys-Guard** | **150 Hard** | **100.00%** | **0.00%** | **0.00%** | **100.00%** | **1.27 / 25.95s** |
| **DPO Self-Distilled + Guard (`S2_v2` setup)** | **670 Rooms** | **100.00%*** | **0.00%** | **0.00%** | **—** | **1.80 (`-33.8%` proj) / 4.66s (`1.32×`)** |

<sub>*`Rigid` strictly enforces object dimensions (`allow_scale_shrink=False`, default; latest `FullCov+Powell` achieves `667/670 = 99.55%` single-step and `99/100 = 99.00%` `ModeB` free-size rollout with `-43.76%` forced projections `2.66 vs 4.73`, Wilcoxon `p=9.40e-13`; bit-identical locked GT rollout ties `92.00% vs 92.00%` with `-38.22%` forced projections `2.99 vs 4.84`, `p=7.20e-14`; 3-seed canonical GT Fixed-Asset `EqualWeight MAP` beats `DirectProj` unconditioned across all seeds: `64.23% vs 56.58%` GT `p<=0.0125`, `61.98% vs 54.60%` `S0`-sz `p<=0.0243`); `Shrink*` enables the optional $\le 20\%$ XY shrink fallback on hyper-dense rooms.</sub>

<table>
  <tr>
    <td width="50%" align="center"><img src="assets/figures/fig2_cross_scale_pareto.png" width="100%"/><br/><sub><b>(a)</b> 150-Room Pareto Frontier & 670-Room Rigid vs. Shrink Census</sub></td>
    <td width="50%" align="center"><img src="assets/figures/fig3_sys2_vs_directproj_semantics.png" width="100%"/><br/><sub><b>(b)</b> Resampling Attribution & 5-Way MAP Ablation (68.0% Blind VLM Win)</sub></td>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="assets/figures/fig4_rollout_survival_and_posthoc.png" width="100%"/><br/><sub><b>(c)</b> Unconfounded 100-Room Rollout Decomposition vs. Post-Hoc &amp; Inc. DirectProj</sub></td>
    <td width="50%" align="center"><img src="assets/figures/fig5_lora_distillation_closedloop.png" width="100%"/><br/><sub><b>(d)</b> Zero-Leakage Verifier-DPO Cost-Reduction Distillation</sub></td>
  </tr>
</table>

---

## Quickstart

```bash
git clone https://github.com/fanzhaorui744/GeoPhys-Guard.git && cd GeoPhys-Guard
pip install -e .
python -m unittest discover -s geophys_layout_guard/tests
```

```python
from geophys_layout_guard import GeoPhysPlugin, PluginConfig, ReSpaceAdapter

plugin = GeoPhysPlugin(
    ReSpaceAdapter(),
    PluginConfig(
        mode="incremental",
        strict_0cm_gate=True,
        enable_walkability_gate=True,
        allow_scale_shrink=False,
    ),
)
res = plugin.infer(generator, prompt, context=ctx)
print(res.gate_report.passed, res.telemetry.llm_calls, res.output_native)
```

> Explore the **[Live Interactive Project Page](https://fanzhaorui744.github.io/GeoPhys-Guard/)** to drag furniture inside real concave 3D-FRONT rooms with 60fps live SAT collision checking and inspect Blender 5.2.3 LTS Before/After renders.

## Citation

```bibtex
@article{geophysguard2026,
  title={Beyond Collision-Free Layouts: Selective Test-Time Reasoning and Constrained SE(2) Inference for Functional 3D Indoor Scene Generation},
  author={GeoPhys-Guard Authors},
  year={2026}
}
```
