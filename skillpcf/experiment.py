"""Two nested loops for trace memory, policy learning and skill evolution."""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import torch

from .policy import Policy, Step, redistribute, update
from .providers import retrieve, state_vector
from .questions import answer, questions_by_trace, summarize, visual_evidence
from .skills import Skill, execute, initial_skills, propose, representatives
from .verification import Verifier, consistent


@dataclass
class Rollout:
    memory: list[str]
    steps: list[Step]
    scores: list[dict]
    failures: list[dict]


def observation(span):
    """Extract the simulation reading for one design step."""
    text = span.get("outcome", "")
    if '"span_id"' in text or "```" in text:
        return ""
    return text


def span_context(trace, span):
    """Build the controller input from the goal, targets and current design step."""
    return json.dumps(
        {
            "goal": trace["goal"],
            "targets": trace["target_specs"],
            "step": span["span_id"],
            "design": span["text_chunk"],
            "parameters": span.get("parameters", span.get("params", {})),
            "observation": observation(span),
        },
        ensure_ascii=False,
    )


class Experiment:
    def __init__(self, models, config):
        self.models = models
        self.config = config
        self.controller = Policy(models.width).to(config.device)
        self.optimizer = self.controller.optimizer()
        self.skills = initial_skills()
        self.explore = set()
        self.failures = []
        self.cycle = 0
        self.rng = random.Random(config.seed)

    def remember(self, trace, skills, training=False, bias=None):
        """Begin with empty trace memory and carry only the shared skills across traces."""
        memory, steps = [], []
        descriptions = torch.stack([self.models.embed(s.description) for s in skills])
        for i, span in enumerate(trace["spans"]):
            text = span_context(trace, span)
            retrieved = retrieve(self.models, memory, text)
            state = state_vector(self.models, text, retrieved, self.config.pooling)
            picks, logp, value = self.controller.select(
                state, descriptions, self.config.top_k, training=training, bias=bias
            )
            selected = [skills[j] for j in picks]
            # Use trace-level images as a fallback on the final step.
            source = trace if i == len(trace["spans"]) - 1 and not span.get("image_paths") else span
            images = visual_evidence(source, self.config.data_dir, trace, self.config.with_images)
            memory, quality, edits = execute(self.models.ask, selected, text, retrieved, memory, images)
            physical = consistent(
                edits, observation(span), trace["target_specs"].get("target_wavelength")
            )
            steps.append(Step(state, descriptions, picks, logp, value, 0.5 * quality + physical, bias))
        return Rollout(memory, steps, [], [])

    def rollout(self, data, skills, *, training=False, subset=None, bias=None):
        """Build memory for all referenced traces in the current split."""
        traces = {trace["trace_id"]: trace for trace in data["traces"]}
        questions = questions_by_trace(data["queries"])
        ids = list(traces) if subset is None else subset
        episodes = {tid: self.remember(traces[tid], skills, training, bias) for tid in ids}
        banks = {tid: ep.memory for tid, ep in episodes.items()}
        for tid, episode in episodes.items():
            verifier = Verifier(self.config.solver)
            for query in questions[tid]:
                for other in query.get("secondary_trace_ids") or []:
                    if other not in banks:
                        banks[other] = self.remember(traces[other], skills).memory
                row, failure = answer(self.models, verifier, query, traces[tid], banks, self.config)
                episode.scores.append(row)
                if failure:
                    episode.failures.append(failure)
            process = [s.reward for s in episode.steps]
            terminal = 0.0
            if episode.scores:
                terminal = fmean(row["score"] for row in episode.scores)
                # Geometry proposals are made at QA time, after the final observed span.
                process[-1] -= 0.2 * sum(row["redundant"] for row in episode.scores)
            rewards = redistribute(process, terminal, self.config.decay, self.config.beta)
            for step, reward in zip(episode.steps, rewards, strict=True):
                step.reward = reward
        return list(episodes.values())

    def validation_return(self, validation, skills):
        episodes = self.rollout(validation, skills)
        return fmean(sum(step.reward for step in ep.steps) for ep in episodes)

    def evolve(self, validation, failures):
        """Compare the old and proposed banks at fixed policy weights on identical data."""
        proposed = propose(self.models.ask, self.skills, failures, self.config.capacity)
        self.explore = set()
        if proposed == self.skills or len(proposed) < self.config.top_k:
            return {"changed": False}
        before = self.validation_return(validation, self.skills)
        after = self.validation_return(validation, proposed)
        accepted = after >= before
        if accepted:
            self.explore = {s.name for s in proposed} - {s.name for s in self.skills}
            self.skills = proposed
        return {"changed": accepted, "before": before, "after": after}

    def train(self, train, validation):
        ids = [t["trace_id"] for t in train["traces"]]
        if set(ids).intersection(t["trace_id"] for t in validation["traces"]):
            raise ValueError("Training and validation traces must be disjoint")
        while self.cycle < self.config.outer:
            self.controller.train()
            for k in range(self.config.inner):
                # Decay the exploration bonus for new skills over one cycle.
                bonus = self.config.bonus * (1 - k / self.config.inner)
                bias = torch.tensor([bonus if s.name in self.explore else 0.0 for s in self.skills])
                sample = self.rng.sample(ids, min(len(ids), self.config.batch_size))
                episodes = self.rollout(train, self.skills, training=True, subset=sample, bias=bias)
                self.failures = representatives(
                    self.failures + [f for ep in episodes for f in ep.failures]
                )
                stats = update(self.controller, self.optimizer, [ep.steps for ep in episodes])
                print(
                    f"Cycle {self.cycle + 1} · update {k + 1} · PPO loss {stats['loss']:.5f}",
                    flush=True,
                )
            self.controller.eval()
            self.explore.clear()
            self.cycle += 1
            if self.cycle % self.config.designer_interval == 0:
                decision = self.evolve(validation, self.failures)
                self.failures.clear()
                print(
                    f"Cycle {self.cycle} · {len(self.skills)} skills · validation {decision}",
                    flush=True,
                )
            self.save(Path(self.config.output) / f"cycle-{self.cycle:02d}.pt")

    def settings(self):
        fields = ("split_seed", "seed", "model", "top_k", "pooling", "with_images", "decay", "beta")
        if self.config.mode == "train":
            fields += (
                "hard_threshold",
                "capacity",
                "designer_interval",
                "bonus",
                "batch_size",
                "inner",
            )
        return {key: getattr(self.config, key) for key in fields}

    def save(self, path):
        """Keep pending design feedback and the random states needed for the next cycle."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "cycle": self.cycle,
                "skills": [asdict(s) for s in self.skills],
                "policy": self.controller.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "explore": sorted(self.explore),
                "rng": self.rng.getstate(),
                "torch_rng": torch.random.get_rng_state(),
                "settings": self.settings(),
                "failures": self.failures,
                "cuda_rng": torch.cuda.get_rng_state_all()
                if self.config.device.startswith("cuda")
                else [],
            },
            temporary,
        )
        temporary.replace(path)

    def load(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        for key, value in self.settings().items():
            if saved["settings"][key] != value:
                raise ValueError(f"Checkpoint expects {key}={saved['settings'][key]!r}")
        self.controller.load_state_dict(saved["policy"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.skills = [Skill(**s) for s in saved["skills"]]
        self.cycle, self.explore = saved["cycle"], set(saved["explore"])
        self.failures = saved["failures"]
        self.rng.setstate(saved["rng"])
        torch.random.set_rng_state(saved["torch_rng"])
        if self.config.device.startswith("cuda") and saved["cuda_rng"]:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])

    def evaluate(self, test):
        self.controller.eval()
        rows = [row for ep in self.rollout(test, self.skills) for row in ep.scores]
        summary = summarize(rows)
        path = Path(self.config.output) / "evaluation.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": summary,
            "queries": rows,
            "cycle": self.cycle,
            "seed": self.config.seed,
            "split_seed": self.config.split_seed,
            "model": self.config.model,
        }
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return summary
