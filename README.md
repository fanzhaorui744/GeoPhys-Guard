<p align="center">
  <img src="assets/hero_banner.svg" alt="GeoPhys-Guard Banner" width="100%" />
</p>

<p align="center">
  <a href="https://fanzhaorui744.github.io/GeoPhys-Guard/">
    <img src="https://img.shields.io/badge/🌐%20Live%20Project%20Page-Interactive%20Demo-0ea5e9?style=for-the-badge" alt="Live Project Page"/>
  </a>
  <a href="paper/GeoPhys-Guard.pdf"><img src="https://img.shields.io/badge/Paper-Working%20draft%20PDF-6366f1?style=for-the-badge" alt="Read the working draft (PDF)"/></a>
  <a href="results/FINAL_TOPVENUE_METRICS.json">
    <img src="https://img.shields.io/badge/📊%20Strict%20Valid-99.55%25%20Rigid%20%7C%20100%25%20Opt-10b981?style=for-the-badge" alt="99.55% Rigid / 100% Optional Shrink Valid"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-slate?style=for-the-badge" alt="MIT License"/>
  </a>
</p>

<p align="center">
  <strong>Beyond collision-free layouts: selective test-time reasoning &amp; constrained SE(2) inference for functional 3D indoor scenes.</strong><br/>
  Sub-2 ms Tier-0 gate (Polygon OOB + 15-axis SAT + 2D Minkowski walkability) + Selective System-2 SE(2) MAP + Split-Filtered Verifier-DPO self-distillation.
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

## Results and reproduction

[Read the working draft (PDF)](paper/GeoPhys-Guard.pdf) · [Reproduce experiments 8D–8F](experiments/README.md) · [Metrics](results/FINAL_TOPVENUE_METRICS.json) · [Experiment report](results/FINAL_TOPVENUE_MASTER_REPORT.md)

When a placement fails, should we immediately project it or ask for alternative poses first? We compare both policies on the same rooms. **Rigid** means no shrinking during projection. **Locked** also fixes the dimensions of every generated candidate before verification.

| Evaluation | DirectProj | GeoPhys-Guard | Interpretation |
| --- | ---: | ---: | --- |
| 8D · Single insertion, rigid, 670 rooms | 663/670 | 667/670 | Four additional successes; paired p = 0.125 |
| 8D · Orientation, locked annotation dimensions | 56.6% | 64.2% | 205 applicable targets, 3 seeds; both 235/241 geometrically valid |
| 8E · Full rooms, model-proposed sizes | 94/100 | 99/100 | 4.73 → 2.66 projections/room; 32.87 → 55.64 s |
| 8F · Full rooms, 1,046 locked dimensions | 92/100 | 92/100 | 4.84 → 2.99 projections/room; 34.87 → 54.91 s |

In 8F, **fewer projections did not establish better final layouts**. Orientation was 56.07% vs. 58.84% (p = 0.175); ergonomic rule violations were 15.51% vs. 17.15% (p = 0.496). Both policies solved 91 of the same rooms and each solved one additional room. The 92% rate is not a geometric upper bound.

Strict validity checks room containment, oriented boxes and walkability; it is not a mesh-level guarantee. In a diagnostic on the 100 original annotation layouts, only two pass all box checks. The [audit instructions](experiments/README.md) explain how to verify this and why it does not imply collisions in original CAD meshes.

The **100%** insertion result uses a separate run permitting up to 20% horizontal shrinkage (1.98 calls, 6.14 s/room). The reported **1.32×** distillation speedup belongs to that earlier configuration, not to 8E or 8F.

<table>
  <tr>
    <td width="50%" align="center"><img src="assets/figures/fig2_cross_scale_pareto.png" width="100%"/><br/><sub><b>(a)</b> 150-Room Pareto Frontier & 670-Room Rigid vs. Shrink Census</sub></td>
    <td width="50%" align="center"><img src="assets/figures/fig3_sys2_vs_directproj_semantics.png" width="100%"/><br/><sub><b>(b)</b> Resampling Attribution & 5-Way MAP Ablation (68.0% Blind VLM Win)</sub></td>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="assets/figures/fig4_rollout_survival_and_posthoc.png" width="100%"/><br/><sub><b>(c)</b> Paired 100-Room Rollout Decomposition vs. Post-Hoc &amp; Inc. DirectProj</sub></td>
    <td width="50%" align="center"><img src="assets/figures/fig5_lora_distillation_closedloop.png" width="100%"/><br/><sub><b>(d)</b> Split-Filtered Verifier-DPO Cost-Reduction Distillation</sub></td>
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
@misc{geophysguard2026,
  title={Beyond Collision-Free Layouts: Selective Test-Time Reasoning and Constrained SE(2) Inference for Functional 3D Indoor Scene Generation},
  author={{GeoPhys-Guard Authors}},
  howpublished={Working draft},
  url={https://github.com/fanzhaorui744/GeoPhys-Guard},
  year={2026}
}
```
