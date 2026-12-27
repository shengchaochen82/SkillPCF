"""Match images to traces by fiber family, geometry and optical measurements."""

import base64
import json
from functools import lru_cache
from pathlib import Path


def _identity(family, geometry, metrics):
    return json.dumps([family, geometry, metrics], sort_keys=True, allow_nan=False)


@lru_cache(maxsize=2)
def _sample_index(root):
    index = {}
    for file in sorted(root.glob("*/params.json")):
        sim_file = file.with_name("sim.json")
        if not sim_file.is_file():
            continue
        params = json.loads(file.read_text())
        sim = json.loads(sim_file.read_text())
        if sim.get("sim_status") != "ok" or params["family"] != sim["family"]:
            continue
        key = _identity(params["family"], params["params"], sim["metrics"])
        index[key] = file.parent if key not in index else None
    return index


def resolve_image(ref, data_dir, trace):
    """Resolve a unique image path within the dataset."""
    root = Path(data_dir).resolve().parent
    path = (root / ref).resolve()
    samples = root / "pcf_samples"
    if path.is_relative_to(samples):
        key = _identity(trace["target_specs"]["family"], trace["final_params"], trace["final_metrics"])
        sample = _sample_index(samples).get(key)
        if sample is None:
            raise ValueError(f"No unique simulation matches {trace['trace_id']}")
        path = (sample / "images" / path.name).resolve()
        allowed = samples
    else:
        allowed = Path(data_dir).resolve() / "images"
    if not path.is_relative_to(allowed) or not path.is_file():
        raise ValueError(f"Invalid image reference: {path.name}")
    return path


def image_parts(paths, data_dir, trace):
    """Encode PNG or JPEG images as data URLs."""
    parts = []
    for ref in paths.values() if isinstance(paths, dict) else paths:
        path = resolve_image(ref, data_dir, trace)
        data = path.read_bytes()
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif data.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        else:
            raise ValueError(f"Expected PNG or JPEG: {path.name}")
        encoded = base64.b64encode(data).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    return parts
