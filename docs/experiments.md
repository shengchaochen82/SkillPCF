# Training SkillPCF

[Project home](../README.md) · [Method](../README.md#method) · [Demo data](../data/demo/)

## Data layout

Keep the two PCFSkill tables together. Each question names its primary trace and any other traces it compares. The split keeps these groups together and allocates approximately 70%, 15%, and 15% of traces across training, validation, and test.

```text
data/
├── demo/
├── skillpcf_dataset/
│   ├── interaction_traces.json
│   └── evaluation_queries.json
└── pcf_samples/
    └── <sample>/
        ├── params.json
        ├── sim.json
        └── images/
            ├── struct.png
            ├── field_1310.png
            └── field_1550.png
```

The [image loader](../skillpcf/images.py) pairs each trace with a unique sample using its family, final geometry, and optical measurements. An image from the final design first enters the executor at the last step. Visual questions use the files listed in the question record.

```bash
python -m skillpcf check --data-dir data/skillpcf_dataset --with-images
```

## Meep driver

SkillPCF sends each proposed design to a local solver command. The driver receives one JSON object on standard input and writes the measured quantities as JSON on standard output. It can send diagnostic messages to standard error.

The [adapter](../solvers/meep_solver.py) imports `MeepPCFSimulator` and `Q_CAP` from `vera.sim.meep_pcf`. Install VERA in the environment that runs the adapter. Set `VERA_MEEP_PYTHON` to the interpreter with Meep installed. Run this example from the repository root.

```bash
export VERA_MEEP_PYTHON="$(command -v python)"
export SOLVER="python solvers/meep_solver.py"
python solvers/meep_solver.py <<'JSON'
{
  "family": "solid_core_hex",
  "design": {"pitch_um": 1.5, "hole_d_um": 0.7, "rings": 2},
  "targets": {"target_wavelength": "1550 nm", "target_loss": "< 1e-4 dB/km"}
}
JSON
```

The adapter supports straight hexagonal solid cores, ring cores, and two- or three-core geometries on lattice sites. It reports `wavelength_nm`, `n_eff`, and `loss_db_km`. For a `target_dispersion` it also computes `dispersion_ps_nm_km` from three wavelengths. Use `--resolution`, `--until`, and `--spacing-nm` to vary the simulation grid, duration, and wavelength spacing. The verifier treats unresolved modes and losses at the solver's numerical floor as unverified.

For a different Meep driver, set `SOLVER` to its command and use the same JSON fields. Each driver should implement the material model, geometry families, and mode selection for its design tasks.

## Controller settings

The [model clients](../skillpcf/providers.py) use OpenRouter for generation and judging, OpenAI for embeddings, and a local Contriever encoder for retrieval. Training and evaluation send text to the configured services. The `--with-images` flag includes images in vision requests.

| Component | Configuration |
| :--- | :--- |
| Backbone | Llama 4 Scout by default, temperature 0, up to 2,048 output tokens |
| State and skill embeddings | `text-embedding-3-small` |
| Retrieval | `facebook/contriever`, five memory entries |
| Controller | 256 hidden units, two ordered skills per step, bank capacity 30 |
| Optimizer | AdamW, learning rate 10⁻⁴, gradient norm limit 0.5 |
| PPO | Discount 0.99, GAE λ 0.95, clip 0.2, entropy coefficient 0.01 |
| Schedule | 10 outer cycles × 50 updates, 32 traces per update, four PPO epochs with minibatches of 32 steps |
| Designer | Every two outer cycles, compare both banks on the same validation traces with fixed controller weights |
| Judge | GPT-4o mini, 4 points for technical accuracy, 3 for completeness, 2 for clarity, 1 for relevance |

Each step earns 0.5 times the fraction of valid memory edits plus a point for physical consistency. Each redundant solver request costs 0.2. The terminal reward is the mean question score for the trace. For a geometry proposal, the normalized judge score and verified target satisfaction each contribute half.

The command line uses `--decay 0.9` to distribute delayed credit and `--beta 0.6` to retain a direct reward at the last step. Set `--pooling similarity` for similarity-weighted memory pooling. The default is mean pooling. Newly added skills get a logit bonus that decays over the next cycle.

## Checkpoints

The training command needs `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, and a configured `SOLVER`. Use `--device cuda` to place the controller and retriever on a CUDA device.

```bash
python -m skillpcf train --with-images --solver "$SOLVER" --outer 2
python -m skillpcf train --with-images --solver "$SOLVER" \
  --checkpoint runs/skillpcf/cycle-02.pt --outer 10
```

The second command continues through cycle 10. Each checkpoint stores the controller, optimizer, active skills, pending cases, and random states. Use `--split-seed` to fix the data partition and `--seed` to vary policy training independently. Both default to 42. Choose a different `--output` directory for each run.

## Metrics

The [evaluation loop](../skillpcf/experiment.py) writes predictions, proposed parameters, solver measurements, and [question scores](../skillpcf/questions.py) to `evaluation.json`. The executor records deletions and their reasons in `deletions.jsonl`.

| Field | Interpretation |
| :--- | :--- |
| `f1`, `judge` | Token overlap and the 0–10 review score |
| `design`, `parameter`, `trend` | Coverage of seven PCF concepts, parameter matches within 10% relative error, and agreement on the direction of change |
| `success`, `quality` | Fraction meeting both point targets and mean normalized distance score. The absolute tolerances are 5 ps/(nm·km) for dispersion and 10⁻³ dB/km for loss. |
| `physics_rate` | Fraction of proposals that the solver verifies as satisfying the specified constraints, including one-sided loss bounds |
| `calls_per_query` | Mean number of solver runs per question. Repeat requests within a trace reuse the same measurements. |

The output includes the numbers of proposed designs, verified designs, and paired targets. A metric with no eligible examples is stored as `null`.
