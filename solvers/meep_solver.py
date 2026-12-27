"""JSON adapter for the VERA Meep FDTD solver.

Put the directory containing the vera package on PYTHONPATH. Set VERA_MEEP_PYTHON
or --meep-python to a Python executable with Meep installed. The adapter consumes
one {family, design, targets} record on stdin. For dispersion targets, it
estimates local curvature from three equally spaced wavelengths.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path


def wavelength_nm(value) -> float:
    match = re.fullmatch(
        r"\s*(\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*(nm|[uμµ]m)?\s*",
        str(value),
        re.IGNORECASE,
    )
    if not match:
        raise ValueError("Expected one wavelength in nm or µm")
    scale = 1 if (match[2] or "nm").lower() == "nm" else 1000
    nm = float(Decimal(match[1]) * scale)
    if not math.isfinite(nm) or nm <= 0:
        raise ValueError("Expected a positive, finite wavelength")
    return nm


def positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected a positive, finite {name}")
    return value


def geometry(family, design, resolution):
    """Validate dimensions before allocating a grid or invoking the backend."""
    if not isinstance(design, dict):
        raise TypeError("Expected a geometry object")
    params = dict(design)
    if family == "vortex_ring_core":
        if params.pop("variant", "ring_core") != "ring_core":
            raise ValueError("Unsupported ring variant")
        inner = positive(params["ring_inner_radius_um"], "inner radius")
        outer = positive(params["ring_outer_radius_um"], "outer radius")
        allowed = {"ring_inner_radius_um", "ring_outer_radius_um"}
        feature = min(inner, outer - inner)
        radius = outer + 6
    elif family in {"solid_core_hex", "multi_core", "dual_core_coupler"}:
        pitch = positive(params["pitch_um"], "pitch")
        diameter = positive(params["hole_d_um"], "hole diameter")
        rings = positive(params["rings"], "ring count")
        if int(rings) != rings:
            raise ValueError("Ring count must be an integer")
        allowed = {"pitch_um", "hole_d_um", "rings"}
        feature = min(diameter, pitch - diameter)
        radius = pitch * (rings + 0.5) + 0.5
        if family == "solid_core_hex":
            if "center_offset_um" in params:
                offset = params["center_offset_um"]
                if type(offset) not in (int, float) or not math.isfinite(offset):
                    raise ValueError("Expected a finite lattice offset")
                if abs(offset) + diameter / 2 > pitch / 2 + 0.5:
                    raise ValueError("Shifted lattice extends into the absorbing boundary")
                allowed.add("center_offset_um")
            if params.pop("lattice", "hex") not in {
                "hex",
                "hexagonal",
                "solid_core_hex",
            }:
                raise ValueError("Expected a hexagonal lattice")
        else:
            count = 3 if family == "multi_core" else 2
            if params.pop("core_count", count) != count:
                raise ValueError(f"The solver represents exactly {count} cores for this family")
            lattice = "hex_multi_core" if family == "multi_core" else "hex_dual_core"
            if params.pop("lattice", "hex") not in {"hex", "hexagonal", lattice}:
                raise ValueError("Unsupported core lattice")
            allowed.add("core_separation_um")
            sites = positive(params["core_separation_um"], "core separation") / pitch
            if not (1 <= round(sites) <= rings and math.isclose(sites, round(sites))):
                raise ValueError("Core separation would be rounded to a different lattice site")
    else:
        raise ValueError(f"Unsupported geometry family {family!r}")
    if params.keys() != allowed:
        raise ValueError(f"Unsupported dimensions {sorted(params.keys() - allowed)}")
    if feature * resolution < 1:
        raise ValueError("Overlapping or unresolved geometry at this resolution")
    if 2 * (radius + 1.5) * resolution > 2048:
        raise ValueError("Requested cross section exceeds the adapter's 2048-pixel grid limit")
    return params


def measurements(result, wavelengths, q_cap):
    if result.sim_status != "ok" or result.error:
        raise RuntimeError(result.error or result.sim_status)
    indices, losses = [], []
    for nm in wavelengths:
        # VERA preserves the wavelength in its solve but uses integer map keys.
        n = positive(result.neff_by_wl[int(nm)], "effective index")
        loss = positive(result.loss_by_wl[int(nm)], "loss in dB/m")
        # Clipping Q sets a lower bound on the loss the solver can resolve.
        floor = 8.686 * math.pi * n / (nm * 1e-9 * q_cap)
        if loss <= floor * (1 + 1e-9):
            raise RuntimeError(f"Loss at {nm:g} nm is below the solver's resolution")
        indices.append(n)
        losses.append(loss * 1000)
    middle = len(wavelengths) // 2
    nm = wavelengths[middle]
    data = {"wavelength_nm": nm, "loss_db_km": losses[middle], "n_eff": indices[middle]}
    if len(wavelengths) == 3:
        # D = -(lambda/c) d²n_eff/dlambda². Convert s/m² to ps/(nm km).
        h = (wavelengths[2] - wavelengths[0]) * 0.5e-9
        curvature = (indices[0] - 2 * indices[1] + indices[2]) / h**2
        data["dispersion_ps_nm_km"] = -(nm * 1e-9 / 299792458) * curvature * 1e6
    return data


def solve(request, args):
    if not isinstance(request, dict) or set(request) != {"family", "design", "targets"}:
        raise ValueError("Expected family, design and targets")
    targets, family = request["targets"], request["family"]
    if not isinstance(targets, dict) or targets.get("family", family) != family:
        raise ValueError("Invalid targets or conflicting family")
    if min(args.resolution, args.until, args.spacing_nm) <= 0:
        raise ValueError("Simulation parameters must be positive")
    params = geometry(family, request["design"], args.resolution)
    keys = {"target_wavelength", "wavelength_nm"} & targets.keys()
    if len(keys) != 1:
        raise ValueError("Provide one target wavelength")
    nm = wavelength_nm(targets[keys.pop()])
    wavelengths = (nm,)
    if "target_dispersion" in targets or "dispersion_ps_nm_km" in targets:
        wavelengths = (nm - args.spacing_nm, nm, nm + args.spacing_nm)
        if wavelengths[0] <= 0 or len(set(map(int, wavelengths))) != 3:
            raise ValueError("Invalid wavelength spacing for dispersion")

    # Preserve virtual-environment symlinks when selecting the worker interpreter.
    python = Path(args.meep_python).expanduser().absolute()
    if not python.is_file() or not os.access(python, os.X_OK) or len(str(python).split()) != 1:
        raise ValueError("Supply a single executable Python path without whitespace")
    from vera.sim.meep_pcf import Q_CAP, MeepPCFSimulator

    with tempfile.TemporaryDirectory(prefix="skillpcf-") as workdir:
        simulator = MeepPCFSimulator(
            python_cmd=str(python),
            workdir=workdir,
            num_workers=1,
            resolution=args.resolution,
            until=args.until,
        )
        result = simulator.run(family, params, wavelengths=wavelengths)
    return measurements(result, wavelengths, Q_CAP)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meep-python", default=os.getenv("VERA_MEEP_PYTHON", sys.executable))
    parser.add_argument("--resolution", type=int, default=20, help="pixels per µm")
    parser.add_argument("--until", type=int, default=400, help="Meep time after sources stop")
    parser.add_argument("--spacing-nm", type=int, default=10, help="dispersion half-spacing")
    args = parser.parse_args()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    try:
        with redirect_stdout(sys.stderr):
            answer = solve(json.loads(sys.stdin.readline()), args)
        print(json.dumps(answer, allow_nan=False))
    except (
        ImportError,
        OSError,
        ArithmeticError,
        LookupError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"Meep verification failed ({type(exc).__name__}) {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
