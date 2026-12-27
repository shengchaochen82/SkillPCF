[![SkillPCF · Knowledge-Based Systems 2026](docs/skillpcf.svg)](https://doi.org/10.1016/j.knosys.2026.116726)

<p align="center">
  <strong>Learning Design Skills as Memory Policies for Agentic Photonic Inverse Design</strong><br>
  Shengchao&nbsp;Chen, Ting&nbsp;Shu, and Sufen&nbsp;Ren
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.knosys.2026.116726"><strong>Paper</strong></a> ·
  <a href="https://arxiv.org/abs/2605.29421">arXiv</a> ·
  <a href="#demo">Demo</a> ·
  <a href="#method">Method</a> ·
  <a href="#training-and-evaluation">Training</a> ·
  <a href="#citation">Cite</a> ·
  <a href="LICENSE">MIT</a>
</p>

**SkillPCF** learns what to remember during photonic crystal fiber (PCF) inverse design. The agent tracks how changes in geometry affect confinement loss, dispersion, and effective index. Each design starts with an empty memory and inherits the skills learned from earlier designs.

## Demo

Both designs target a loss below **10⁻⁴ dB/km at 1550 nm**. Follow the geometry on the left and the loss curve on the right. The bottom row shows which memory entries the agent adds, updates, or removes at each step.

[![Seven design steps across two fibers. The ring radii shrink over three steps. The multi-core design gains a third core, then adjusts hole diameter, pitch, and core spacing.](docs/decision-traces.gif)](data/demo/)

The vortex-ring fiber meets the target on its first step. In the multi-core design, the agent adds a third core and reduces the spacing. Loss falls from 500 to 210.05 dB/km over four steps, still above the target.

<details>
<summary><strong>Final cross-sections and optical fields at 1550 nm</strong></summary>

| Design trace | Cross-section | Field at 1550 nm | Recorded loss (dB/km) |
| :--- | :---: | :---: | ---: |
| **Vortex ring**<br>3 steps | <img src="data/demo/images/trace_0025/struct.png" width="132" alt="Ring-core cross-section"> | <img src="data/demo/images/trace_0025/field_1550.png" width="132" alt="Field distribution in the ring-core fiber"> | 1.20 × 10⁻¹⁰ → **3.32 × 10⁻¹³** |
| **Multi-core**<br>4 steps | <img src="data/demo/images/trace_0039/struct.png" width="132" alt="Three cores in a hexagonal lattice"> | <img src="data/demo/images/trace_0039/field_1550.png" width="132" alt="Field distribution in the three-core fiber"> | 500 → **210.05** |

</details>

Replay the [two design traces](data/demo/) offline with Python 3.10 or later and the standard library.

```bash
python -m skillpcf demo
python -m skillpcf demo --trace trace_0025 --show-answers
```

In `trace_0025`, watch `performance_trend` change between steps 1 and 2. The effective index rises from 1.005 to 1.007 as the loss falls.

## Method

![SkillPCF controller, executor, physics environment, and skill designer](docs/method.png)

The **inner loop** learns how to use the current skills. The **outer loop** uses difficult design cases to improve the skills themselves.

| Component | What it does |
| :--- | :--- |
| [Controller](skillpcf/policy.py) | Combines the current design step with retrieved memory. During training, Gumbel Top‑K selects two distinct skills in order. PPO updates the controller from the resulting trajectory. |
| [Executor](skillpcf/skills.py) | Applies the selected skills in one call, using the current geometry, simulation observations, and available images. |
| [Physics feedback](skillpcf/verification.py) | Checks stored quantities against the current simulation and sends proposed geometries to Meep for verification. |
| [Skill designer](skillpcf/experiment.py) | Groups difficult cases by structure and failure type. A revised skill bank replaces the current one when validation return holds steady or improves. |

<details>
<summary><strong>The four initial skills</strong></summary>

| Skill | When to use it |
| :--- | :--- |
| `InsertTopologyFeature` | A geometry change reveals a new relationship between a dimension and an optical property. |
| `UpdatePerformanceTrend` | A later simulation refines a trend or identifies where it stops holding. |
| `DeleteInvalidAssumption` | The evidence rules out a stored assumption. The executor logs the reason for removal. |
| `Skip` | The step repeats an observation or adds no useful design evidence. |

</details>

## Training and evaluation

The full **PCFSkill** dataset contains **479 design traces**, **2,507 steps**, and **553 questions**. Place the two JSON tables in `data/skillpcf_dataset/` and the corresponding sample directories in `data/pcf_samples/`. The [data loader](skillpcf/dataset.py) stratifies traces by fiber family and keeps linked designs in the same split.

```bash
python -m pip install -r requirements.txt
python -m skillpcf check --with-images
```

Set `OPENROUTER_API_KEY` for the backbone and judge, and `OPENAI_API_KEY` for embeddings. Set `SOLVER` to the command that runs your [Meep driver](docs/experiments.md#meep-driver).

```bash
python -m skillpcf train --with-images --solver "$SOLVER"
python -m skillpcf eval --with-images --solver "$SOLVER" \
  --checkpoint runs/skillpcf/cycle-10.pt
```

Training saves a checkpoint after each outer cycle and evaluates the final controller on held-out traces. Open `runs/skillpcf/evaluation.json` for aggregate scores and per-question measurements.

[Experiment settings](docs/experiments.md) · [Data layout](docs/experiments.md#data-layout) · [Resume training](docs/experiments.md#checkpoints) · [Metrics](docs/experiments.md#metrics)

## Citation

If you find SkillPCF useful in your research, please cite our paper.

```bibtex
@article{chen2026learning,
  title   = {Learning design skills as memory policies for agentic photonic inverse design},
  author  = {Chen, Shengchao and Shu, Ting and Ren, Sufen},
  journal = {Knowledge-Based Systems},
  volume  = {351},
  pages   = {116726},
  year    = {2026},
  doi     = {10.1016/j.knosys.2026.116726}
}
```
