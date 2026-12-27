"""Read the two SkillPCF tables and keep related traces in the same split."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_skillpcf_dataset(data_dir):
    root = Path(data_dir)
    data = {}
    for key, filename in (
        ("traces", "interaction_traces.json"),
        ("queries", "evaluation_queries.json"),
    ):
        path = root / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. To replay the examples, run python -m skillpcf demo"
            )
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Expected a nonempty JSON array in {path}")
        data[key] = rows
    return data


def split_skillpcf_data(traces, queries, seed=42):
    """Approximate 70/15/15 within each fiber family, respecting cross-trace references.

    Connected components are indivisible. Place larger groups first, then use
    single traces to fill the remaining family and overall quotas.
    """
    fractions = {"train": 0.70, "val": 0.15, "test": 0.15}
    families = {t["trace_id"]: t["target_specs"]["family"] for t in traces}
    if len(families) != len(traces):
        raise ValueError("Duplicate trace_id")
    groups = {tid: {tid} for tid in families}
    for q in queries:
        ids = {q["trace_id"], *(q.get("secondary_trace_ids") or [])}
        missing = ids - families.keys()
        if missing:
            raise ValueError(f"Query {q.get('query_id')} references unknown traces {sorted(missing)}")
        if len(ids) > 1:
            component = set().union(*(groups[i] for i in ids))
            for i in component:
                groups[i] = component

    rng = random.Random(seed)
    units = [groups[i] for i in sorted(groups) if i == min(groups[i])]
    rng.shuffle(units)
    units.sort(key=len, reverse=True)
    counts = Counter(families.values())
    quotas = {s: round(len(traces) * fraction) for s, fraction in fractions.items()}
    quotas["train"] += len(traces) - sum(quotas.values())
    used = Counter()
    assigned = {}
    per_family = defaultdict(Counter)
    for group in units:
        size = len(group)
        mix = Counter(families[i] for i in group)

        def cost(split, mix=mix):
            # Difference in squared deviation from the per-family targets.
            return sum(
                n * (2 * (per_family[split][f] - fractions[split] * counts[f]) + n)
                for f, n in mix.items()
            )

        choices = [s for s in fractions if used[s] + size <= quotas[s]]
        rng.shuffle(choices)
        chosen = (
            min(choices, key=cost) if choices else max(fractions, key=lambda s: quotas[s] - used[s])
        )
        per_family[chosen].update(mix)
        used[chosen] += size
        assigned.update(dict.fromkeys(group, chosen))

    result = {s: {"traces": [], "queries": []} for s in fractions}
    for key, rows in (("traces", traces), ("queries", queries)):
        for row in rows:
            result[assigned[row["trace_id"]]][key].append(row)
    return result
