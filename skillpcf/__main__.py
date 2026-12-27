"""SkillPCF command-line entry point."""

import argparse
import logging
import math
import os
import shlex
import sys
from pathlib import Path

from .dataset import load_skillpcf_dataset, split_skillpcf_data
from .images import resolve_image


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog="python -m skillpcf", description="Photonic crystal fiber inverse design"
    )
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("demo", help="Replay two recorded designs offline", add_help=False)
    for mode, purpose in (
        ("check", "Check the dataset, trace groups and image references offline"),
        ("train", "Train the policy and evolve the skill bank"),
        ("eval", "Evaluate a held-out split from a saved checkpoint"),
    ):
        p = commands.add_parser(mode, help=purpose, description=purpose)
        p.add_argument("--data-dir", type=Path, default=Path("data/skillpcf_dataset"))
        p.add_argument("--split-seed", type=int, default=42, help="Fixed trajectory partition")
        p.add_argument("--with-images", action="store_true", help="Use paired images for visual tasks")
        if mode == "check":
            continue
        p.add_argument("--seed", type=int, default=42, help="Policy and minibatch random seed")
        p.add_argument("--model", default="meta-llama/llama-4-scout", help="OpenRouter backbone ID")
        p.add_argument("--device", default="cpu")
        p.add_argument("--checkpoint", type=Path, required=mode == "eval")
        p.add_argument("--output", type=Path, default=Path("runs/skillpcf"))
        p.add_argument(
            "--solver",
            type=shlex.split,
            required=True,
            help="Trusted MEEP command, passed as an argument list without a shell",
        )
        p.add_argument("--pooling", choices=("mean", "similarity"), default="mean")
        p.add_argument(
            "--top-k",
            type=int,
            choices=range(1, 5),
            default=2,
            help="Number of distinct skills per step",
        )
        p.add_argument("--decay", type=float, default=0.9)
        p.add_argument("--beta", type=float, default=0.6)
        p.add_argument("--hard-threshold", type=float, default=0.5)
        if mode == "train":
            p.add_argument(
                "--designer-interval", type=int, default=2, help="Outer cycles between skill revisions"
            )
            p.add_argument("--capacity", type=int, default=30, help="Maximum number of active skills")
            p.add_argument("--bonus", type=float, default=1.0)
            p.add_argument("--outer", type=int, default=10)
            p.add_argument("--inner", type=int, default=50)
            p.add_argument("--batch-size", type=int, default=32)
    if argv[:1] == ["demo"]:
        return parser.parse_args(argv[:1])
    args = parser.parse_args(argv)
    if args.mode != "check":
        if not args.solver or not 0 < args.decay < 1 or not 0 <= args.beta <= 1:
            parser.error("Provide a solver, 0 < decay < 1 and 0 ≤ beta ≤ 1")
        if not 0 <= args.hard_threshold <= 1:
            parser.error("The hard-case threshold must be between 0 and 1")
        if args.mode == "train":
            if min(args.outer, args.inner, args.batch_size, args.designer_interval) <= 0:
                parser.error("Cycle, update, interval and batch counts must be positive")
            if args.capacity < 4 or not math.isfinite(args.bonus) or args.bonus < 0:
                parser.error("Provide room for the four initial skills and a finite, nonnegative bonus")
        if args.checkpoint and not args.checkpoint.is_file():
            parser.error("Checkpoint not found")
    return args


def check_images(data, root):
    indexed = {trace["trace_id"]: trace for trace in data["traces"]}
    checked, rematched = set(), set()
    for row in data["traces"] + data["queries"]:
        trace = indexed[row["trace_id"]]
        for item in [row, *row.get("spans", [])]:
            refs = item.get("image_paths") or []
            for ref in refs.values() if isinstance(refs, dict) else refs:
                key = (trace["trace_id"], ref)
                if key not in checked:
                    source = (root.resolve().parent / ref).resolve()
                    if source != resolve_image(ref, root, trace):
                        rematched.add(key)
                    checked.add(key)
    print(f"{len(checked)} image references checked, {len(rematched)} rematched in memory")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args = arguments(argv)
    if args.mode == "demo":
        from .demo import main as replay

        return replay(argv[1:])
    data = load_skillpcf_dataset(args.data_dir)
    if args.with_images:
        check_images(data, args.data_dir)
    splits = split_skillpcf_data(**data, seed=args.split_seed)
    print(
        f"{len(data['traces'])} traces · {sum(len(t['spans']) for t in data['traces'])} steps "
        f"· {len(data['queries'])} questions"
    )
    for name, part in splits.items():
        print(f"{name:5} {len(part['traces']):4} traces {len(part['queries']):4} questions")
    if args.mode == "check":
        return
    if not all(part["traces"] and part["queries"] for part in splits.values()):
        raise ValueError("All three splits need traces and questions. Use 'demo' for the examples.")
    import shutil

    if not shutil.which(args.solver[0]):
        raise ValueError("Solver program not found")
    for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        if not os.getenv(key):
            raise ValueError(f"Set {key} in the environment before making model requests")
    import torch

    from .experiment import Experiment
    from .providers import Models

    args.output.mkdir(parents=True, exist_ok=True)
    audit = logging.getLogger("skillpcf.skills.audit")
    audit.setLevel(logging.INFO)
    handler = logging.FileHandler(args.output / "deletions.jsonl", encoding="utf-8")
    audit.addHandler(handler)
    try:
        torch.manual_seed(args.seed)
        experiment = Experiment(Models(args.model, args.device), args)
        if args.checkpoint:
            experiment.load(args.checkpoint)
        if args.mode == "train":
            experiment.train(splits["train"], splits["val"])
        experiment.evaluate(splits["test"])
    finally:
        audit.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, ModuleNotFoundError) as error:
        sys.exit(f"SkillPCF: {error}")
