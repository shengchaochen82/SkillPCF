"""Answer design questions and score predictions against reference answers."""

import json
import re
from collections import defaultdict

from .images import image_parts
from .providers import retrieve
from .verification import text_metrics

RUBRIC = {"technical_accuracy": 4, "completeness": 3, "clarity": 2, "relevance": 1}
_PROPOSAL = re.compile(
    r"\b(?:propose|recommend|suggest|should|try|choose|set|use|increase|decrease|reduce|adjust|change)\b"
    r"[^.!?\n]{0,90}\b(?:pitch|hole[_ ]d|holes?|diameter|rings?|radii|radius|core separation|"
    r"wall thickness|lattice|geometry|cross[- ]section|[a-z_]+_um)\b",
    re.IGNORECASE,
)


def questions_by_trace(queries):
    out = defaultdict(list)
    for q in queries:
        out[q["trace_id"]].append(q)
    return out


def ask_judge(ask, question, reference, prediction):
    rubric = (
        "JUDGE\nYou are a strict photonic crystal fiber reviewer. Compare the prediction "
        "to the reference for correctness and practical design usefulness. Penalize "
        "infeasible physics and missing constraints. Use only the supplied evidence. "
        "Return JSON with an integer from zero to each field maximum, the sum as "
        "'total', and a short 'rationale'.\n"
    )
    response = ask(
        rubric
        + json.dumps(
            dict(maxima=RUBRIC, question=question, reference=reference, prediction=prediction)
        ),
        judge=True,
    )
    for field, limit in RUBRIC.items():
        if type(response.get(field)) is not int or not 0 <= response[field] <= limit:
            raise ValueError(f"Invalid judge component {field}")
    total = sum(response[key] for key in RUBRIC)
    if type(response.get("total")) is not int or response["total"] != total:
        raise ValueError("Judge total differs from the component sum")
    if not isinstance(response.get("rationale"), str) or not response["rationale"].strip():
        raise ValueError("Expected a judge rationale")
    return total


def visual_evidence(row, data_dir, trace, enabled):
    paths = row.get("image_paths") or []
    if not enabled or not paths:
        return ()
    return tuple(x["image_url"]["url"] for x in image_parts(paths, data_dir, trace))


def answer(models, verifier, query, trace, banks, config):
    """Retrieve facts from the traces named in the question."""
    ids = list(dict.fromkeys([query["trace_id"], *(query.get("secondary_trace_ids") or [])]))
    facts = [(tid, fact) for tid in ids for fact in banks[tid]]
    ranked = retrieve(models, [text for _, text in facts], query["query"])
    evidence = [{"trace": facts[index][0], "fact": fact} for index, fact in ranked]
    targets = trace["target_specs"]
    context = dict(
        question=query["query"],
        targets=targets,
        evidence=evidence,
        geometry_fields=sorted(trace.get("final_params", {})),
    )
    prompt = (
        "ANSWER\nUse the retrieved design evidence to answer the photonics question. "
        "State units and distinguish measurements from proposals. Return JSON with "
        "'answer' (text) and 'design'. For any proposed geometry or modification, put the "
        "complete candidate in 'design' using the supplied geometry field names and units. "
        "Return null for 'design' when only explaining existing observations.\n"
    )
    images = visual_evidence(query, config.data_dir, trace, config.with_images)
    output = models.ask(prompt + json.dumps(context, ensure_ascii=False), images=images)
    prediction = output["answer"]
    if not isinstance(prediction, str) or not prediction.strip() or "design" not in output:
        raise ValueError("The model must return an answer and a design field")
    design = output["design"]
    if design is not None and (not isinstance(design, dict) or not design):
        raise ValueError("A proposed design must be a nonempty geometry object")
    proposed = design is not None or bool(_PROPOSAL.search(prediction))
    if proposed and design is None:
        # Extract candidate parameters from a free-text proposal.
        extraction = models.ask(
            "GEOMETRY\nExtract a proposed fiber geometry from the answer. Return JSON "
            "with 'proposed' (boolean) and 'design' (a complete parameter object or null). "
            "Use only explicitly supplied values. Historical observations are not proposals.\n"
            + json.dumps(dict(answer=prediction, fields=context["geometry_fields"]))
        )
        if type(extraction.get("proposed")) is not bool or "design" not in extraction:
            raise ValueError("Expected a geometry proposal decision")
        design = extraction["design"]
        if design is not None and (not isinstance(design, dict) or not design):
            raise ValueError("Invalid extracted geometry")
        proposed = extraction["proposed"] or design is not None
    report = verifier.verify(targets["family"], design, targets)
    if not proposed:
        report.pop("reason", None)
    reference = query["ground_truth"]
    judged = ask_judge(models.ask, {"query": query["query"], "targets": targets}, reference, prediction)
    score = judged / 10
    if proposed:
        score = 0.5 * score + 0.5 * int(report["verified"] and report["passed"] is True)
    record = dict(
        query_id=query["query_id"],
        trace_id=query["trace_id"],
        judge=judged,
        prediction=prediction,
        geometry=design,
        score=score,
        proposed=proposed,
        **text_metrics(prediction, reference),
        **report,
    )
    failure = None
    if score < config.hard_threshold or (proposed and not report["passed"]):
        kind = query["query_type"].replace("-", "_")
        if proposed and not report["verified"]:
            kind = "unverified geometry"
        elif report.get("failed_targets"):
            kind = " and ".join(report["failed_targets"])
        failure = dict(
            family=targets["family"],
            failure=kind,
            score=score,
            question=query["query"],
            prediction=prediction,
            targets=targets,
            memory=[x["fact"] for x in evidence],
            feedback=dict(report, design=design),
        )
    return record, failure


def summarize(rows):
    def mean(values):
        values = [x for x in values if x is not None]
        return sum(values) / len(values) if values else None

    designs = [row for row in rows if row["proposed"]]
    verified = [row for row in designs if row["verified"]]
    out = {
        field: mean(row[field] for row in rows)
        for field in ("f1", "judge", "design", "parameter", "trend", "score")
    }
    paired = [row for row in verified if row["quality"] is not None]
    out.update(
        queries=len(rows),
        proposed=len(designs),
        verified=len(verified),
        paired_targets=len(paired),
        calls_per_query=mean(r["calls"] for r in rows),
        success=mean(r["passed"] for r in paired),
        quality=mean(r["quality"] for r in paired),
        physics_rate=mean(bool(r["verified"] and r["passed"]) for r in designs),
    )
    return out
