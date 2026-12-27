"""Replay PCF design decisions and memory edits."""

import argparse
import json
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parents[1] / "data" / "demo"


def load_examples():
    """Pair traces and questions by ID."""
    traces = json.loads((DEMO_DIR / "interaction_traces.json").read_text(encoding="utf-8"))
    questions = json.loads((DEMO_DIR / "evaluation_queries.json").read_text(encoding="utf-8"))
    return {
        trace["trace_id"]: (trace, [q for q in questions if q["trace_id"] == trace["trace_id"]])
        for trace in traces
    }


def apply_edit(memory, edit):
    """Replay one recorded key-level edit and describe its effect."""
    action = edit["action"]
    if action == "SKIP":
        return "SKIP"
    key = edit["key"]
    if action == "DELETE":
        if key not in memory:
            return f"DELETE {key} (already absent)"
        del memory[key]
        return f"DELETE {key}"
    if action not in {"INSERT", "UPDATE"}:
        raise ValueError(f"Unknown memory action {action!r}")
    # The first observation of a performance trend can itself be an UPDATE.
    memory[key] = edit["value"]
    return f"{action} {key} = {json.dumps(memory[key], ensure_ascii=False)}"


def replay(trace, questions, show_answers=False):
    """Start each trace with empty memory and apply its edits in recorded order."""
    specs = trace["target_specs"]
    print(f"\n{trace['trace_id']} · {specs['family']}")
    print(trace["goal"])
    print(f"Target loss at {specs['target_wavelength']}: {specs['target_loss']}")

    memory = {}
    for span in trace["spans"]:
        print(f"\n  Step {span['span_id']} · {', '.join(span['selected_skills'])}")
        print(f"    {span['outcome']}")
        for edit in span["memory_operations"]:
            print(f"    {apply_edit(memory, edit)}")

    status = "met" if trace["success"] else "missed"
    print(
        f"\n  Final loss at 1550 nm: {trace['final_metrics']['loss_1550']:.5g} dB/km · target {status}"
    )
    for path in trace["image_paths"].values():
        print(f"  Image: data/{path}")
    for question in questions:
        print(f"\n  Question: {question['query']}")
        print(f"  Memory keys: {', '.join(question['required_memory_keys'])}")
        if show_answers:
            print(f"  Reference: {question['ground_truth']}")
    return memory


def main(argv=None):
    examples = load_examples()
    parser = argparse.ArgumentParser(prog="python -m skillpcf demo", description=__doc__)
    parser.add_argument("--trace", choices=examples, help="Replay only this trace.")
    parser.add_argument("--show-answers", action="store_true", help="Reveal the recorded answers.")
    args = parser.parse_args(argv)
    print("SkillPCF · Design trace replay")
    for trace_id, (trace, questions) in examples.items():
        if args.trace is None or trace_id == args.trace:
            replay(trace, questions, args.show_answers)


if __name__ == "__main__":
    main()
