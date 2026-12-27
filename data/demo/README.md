# SkillPCF · Two design traces

Both designs target a loss below **10⁻⁴ dB/km at 1550 nm**. The vortex-ring fiber meets the target on its first step. In the multi-core trace, the design goes from two cores to three as loss falls from 500 to 210.05 dB/km.

| Design | Cross-section | Field at 1550 nm | Final loss |
| :--- | :---: | :---: | ---: |
| **Vortex ring**<br>`trace_0025`<br>3 steps | <img src="images/trace_0025/struct.png" alt="Ring core with two concentric boundaries" width="160"> | <img src="images/trace_0025/field_1550.png" alt="Field intensity in the ring-core example" width="160"> | 3.316 × 10⁻¹³ dB/km<br>**Met** |
| **Multi-core**<br>`trace_0039`<br>4 steps | <img src="images/trace_0039/struct.png" alt="Three cores in a hexagonal lattice" width="160"> | <img src="images/trace_0039/field_1550.png" alt="Field intensity in the three-core example" width="160"> | 210.05 dB/km<br>**Missed** |

## Replay the decisions

From the [repository root](../../), run the demo with Python and its standard library.

```bash
python -m skillpcf demo
python -m skillpcf demo --trace trace_0025 --show-answers
```

Watch how `performance_trend` changes between steps 1 and 2 of the vortex-ring design. Compare the effective index and loss across all three observations, then check the reference answer. Each trace starts with an empty memory.

## Read the records

- [Design traces](interaction_traces.json) contain the goal, observations, selected skills and recorded edits. The replay applies edits in order. An update writes the latest value for a key, and deleting an absent key leaves memory unchanged.
- [Questions](evaluation_queries.json) link to the traces by `trace_id`. Each question identifies the memory keys needed for its answer.
- The images show each fiber’s final cross-section and field at 1550 nm. Image paths are relative to `data/`.

In `trace_0039`, core separation drops from 5.0 to 4.5 μm when the third core is added, then to 4.044 μm in the final design.
