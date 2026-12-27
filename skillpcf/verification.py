"""Offline trace checks and a JSON adapter for a user-configured optical solver."""

from __future__ import annotations

import json
import math
import operator
import re
import subprocess
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation

_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_DISP_UNIT = r"ps\s*/\s*(?:\(nm\s*[·* ]\s*km\)|nm/km)"
_LENGTH = {"nm": Decimal(1), "μm": Decimal(1000), "um": Decimal(1000)}
_WAVELENGTH = rf"{_NUMBER}\s*[μun]m"


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("−", "-")
    text = text.replace("≤", "<=").replace("≥", ">=")
    text = re.sub(r"(?<=\d)\s+(?=[eE][+-]?\d)", "", text)
    text = re.sub(rf"\b(n_eff|D|α|loss)\s*\(({_WAVELENGTH})\)", r"\1@\2", text)
    text = re.sub(rf"[\[(]\s*at\s+({_WAVELENGTH})\s*[\])]", r"(\1)", text, flags=re.I)
    return re.sub(r"(?<=\d)\s*[×x]\s*10\s*\^?\s*([+-]?\d+)", r"e\1", text)


def _number(value) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError("Expected a number")
    result = Decimal(str(value))
    if not math.isfinite(result) or (result and float(result) == 0):
        raise ValueError("Number outside finite float range")
    return result


def _wavelength_nm(raw) -> Decimal | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        match = re.fullmatch(rf"\s*({_NUMBER})\s*([μun]m)?\s*", _normalize(raw), re.IGNORECASE)
        if not match:
            raise ValueError("Invalid wavelength or unit")
        raw = Decimal(match[1]) * _LENGTH[(match[2] or "nm").lower()]
    nm = _number(raw)
    if nm <= 0:
        raise ValueError("Expected a positive wavelength")
    return nm


# Names are matched as whole labels, including the unit and wavelength suffixes
# found in serialized trace memory. D is case-sensitive to avoid hole diameter d.
_CONCEPTS = {
    "pitch": "pitch",
    "hole_d": r"hole[ _-](?:d|diameter)|d[ _-]hole",
    "rings": r"ring[ _-]count|rings",
    "dispersion": r"dispersion(?:[ _-]coefficient)?|(?-i:D)",
    "loss": r"loss(?:es|[ _-]coefficient)?|α|alpha",
    "wavelength": r"wavelength|λ",
    "n_eff": r"n[ _-]?eff|effective[ _-]index",
}
_PARAMETERS = {
    **_CONCEPTS,
    "core_sep": r"core[ _-]sep(?:aration)?",
    "core_count": r"core[ _-]count|cores",
    "ring_inner": r"ring[ _-]inner(?:[ _-]radius)?",
    "ring_outer": r"ring[ _-]outer(?:[ _-]radius)?",
}
_NAMES = "|".join(f"(?P<{name}>{expr})" for name, expr in _PARAMETERS.items())
_LABEL = re.compile(
    rf"(?<!\w)(?:(?P<pre>{_WAVELENGTH})_)?(?:{_NAMES})"
    rf"(?:(?:_|\s*@\s*|\s+at\s+)(?P<post>{_WAVELENGTH}|{_NUMBER}))?"
    r"(?:_(?P<unit>db_km|db_m|ps_nm_km|[uμn]m))?(?!\w)",
    re.IGNORECASE,
)
_VALUE = re.compile(
    rf"(?P<number>{_NUMBER})(?:\s*(?P<unit>dB\s*/\s*\w+|{_DISP_UNIT}|[μun]m))?"
    rf"(?!\w|\.\w|\s*(?:db|ps)\b)(?:\s*(?:\(|@|at\s+)\s*(?P<wave>{_WAVELENGTH})\)?)?",
    re.IGNORECASE,
)
_APPROX = r"(?:(?:around|about|approximately)\s+|[~≈]\s*)?"
_LEAD = re.compile(
    r"""(?:^['"]?\s*(?:[=:≈~]|is\b|of\b|was\b)?\s*['"]?|\b(?:from|to)\s+)""" + _APPROX,
    re.IGNORECASE,
)
_TO = re.compile(r"(?:\bto\b|→|->)\s*" + _APPROX, re.IGNORECASE)
_DIRECTION = re.compile(
    r"\b(?:(?P<up>increas\w*|rose|rises?|higher|grew|up)|"
    r"(?P<down>decreas\w*|reduc\w*|fell|falls?|lower|drop\w*|down)|"
    r"unchanged|stable|constant)\b",
    re.IGNORECASE,
)
_PREFIX_DIRECTION = re.compile(_DIRECTION.pattern + r"\s+(?:optical\s+)?$", re.IGNORECASE)
_NUMERIC_START = re.compile(r"[+-]?(?:\d|\.\d|nan\b|inf(?:inity)?\b)", re.IGNORECASE)


def _name(match) -> str:
    return next(key for key in _PARAMETERS if match[key])


def _value(match, label) -> Decimal:
    value = _number(Decimal(match["number"]))
    unit = re.sub(r"\s+", "", (match["unit"] or label["unit"] or "").lower())
    if unit in ("db/km", "db_km") and label["loss"]:
        return value
    if unit in ("db/m", "db_m") and label["loss"]:
        return value * 1000
    if unit.startswith("ps") and label["dispersion"]:
        return value
    if _name(label) in {"pitch", "hole_d", "core_sep", "wavelength", "ring_inner", "ring_outer"}:
        # Bare geometry lengths use micrometres. All wavelengths use nanometres.
        return value * _LENGTH[unit or ("nm" if label["wavelength"] else "um")]
    if unit:
        raise ValueError("Incompatible unit")
    return value


def _facts(text: str):
    """Extract named point values and signed changes from text or JSON fragments."""
    labels = list(_LABEL.finditer(text))
    for i, label in enumerate(labels):
        name = _name(label)
        stop = labels[i + 1].start() if i + 1 < len(labels) else len(text)
        tail = re.split(r"[,;\n]|\.(?:\s|$)|\band\b", text[label.end() : stop], maxsplit=1)[0]
        prefix = text[labels[i - 1].end() if i else 0 : label.start()]
        direction = _PREFIX_DIRECTION.search(prefix) or _DIRECTION.search(tail)
        trend = None
        if direction:
            trend = 1 if direction["up"] else -1 if direction["down"] else 0
        wave = _wavelength_nm(label["pre"] or label["post"])
        value = None
        for lead in _LEAD.finditer(tail):
            first = _VALUE.match(tail, lead.end())
            if not first and _NUMERIC_START.match(tail, lead.end()):
                raise ValueError("Invalid number or unit")
            if first:
                value = _value(first, label)
                start, endpoint = value, first
                for change in _TO.finditer(tail, first.end()):
                    last = _VALUE.match(tail, change.end())
                    if not last and _NUMERIC_START.match(tail, change.end()):
                        raise ValueError("Invalid final number or unit")
                    if last:
                        endpoint = last
                        value = _value(last, label)
                        trend = int(value > start) - int(value < start)
                tagged = _wavelength_nm(endpoint["wave"] or first["wave"])
                if wave and tagged and wave != tagged:
                    raise ValueError("Conflicting wavelengths for one reading")
                wave = tagged or wave
                break
        if name in ("rings", "core_count") and value is None:
            count = re.search(r"\b(\d+)\s+$", prefix)
            if count:
                value = Decimal(count[1])
        yield (name, wave), value, trend


def consistent(edits: list[str], outcome: str, wavelength=None) -> int:
    """Compare the physical quantities in a memory edit with the observed values."""
    physical = {"loss", "dispersion", "n_eff"}

    def readings(text):
        # A simulator block can label only its last metric with the wavelength.
        for block in re.split(r"[;\n]", _normalize(text)):
            facts = list(_facts(block))
            waves = {w for (key, w), _, _ in facts if w and key in physical}
            waves.update(v for (key, _), v, _ in facts if key == "wavelength" and v is not None)
            for tag in re.findall(rf"(?:\bat\s+|^\s*)({_WAVELENGTH})\b", block, re.IGNORECASE):
                waves.add(_wavelength_nm(tag))
            common = waves.pop() if len(waves) == 1 else None
            for (name, wave), value, _ in facts:
                if name in physical and value is not None:
                    yield name, wave or common or _wavelength_nm(wavelength), value

    try:
        measured = list(readings(outcome))
        claims = [fact for edit in edits for fact in readings(edit)]
        for name, wave, value in claims:
            candidates = [
                v for key, w, v in measured if key == name and (not wave or not w or wave == w)
            ]
            if not candidates or not all(value == v for v in candidates):
                return 0
        return int(bool(claims))
    except (InvalidOperation, ValueError, KeyError, TypeError):
        return 0


def text_metrics(prediction: str, reference: str) -> dict:
    """Score multiset token overlap, concept coverage, parameters and trends.

    Use the last extracted value per (parameter, wavelength). A missing answer
    for an identifiable reference item counts as a miss.
    """

    def extract(text):
        text = _normalize(text)
        tokens = Counter(re.findall(rf"{_NUMBER}|\w+", text.casefold()))
        concepts = {_name(m) for m in _LABEL.finditer(text)}
        params, trends = {}, {}
        try:
            for key, value, trend in _facts(text):
                if value is not None:
                    params[key] = value
                if trend is not None:
                    trends[key] = trend
        except (InvalidOperation, ValueError, KeyError):
            params.clear()
            trends.clear()
        return tokens, concepts, params, trends

    pred, concepts, values, trends = extract(prediction)
    truth, _, targets, signs = extract(reference)
    total = sum(pred.values()) + sum(truth.values())
    matched = sum(k in values and abs(values[k] - v) < abs(v) / 10 for k, v in targets.items())
    return {
        "f1": 2 * sum((pred & truth).values()) / total if total else 0.0,
        "design": len(concepts.intersection(_CONCEPTS)) / len(_CONCEPTS),
        "parameter": matched / len(targets) if targets else None,
        "trend": sum(trends.get(k) == v for k, v in signs.items()) / len(signs) if signs else None,
    }


_LOSS = "loss_db_km"
_DISP = "dispersion_ps_nm_km"
_WAVE = "wavelength_nm"
_FIELDS = {"target_loss": _LOSS, "target_dispersion": _DISP, "target_wavelength": _WAVE}
_UNITS = {_LOSS: r"dB\s*/\s*km", _DISP: _DISP_UNIT, _WAVE: r"[μun]m"}
_COMPARE = {"<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge}
_TOLERANCE = {_LOSS: Decimal("0.001"), _DISP: Decimal(5)}
_EPS = Decimal("1e-12")


def _constraints(family, targets):
    if not isinstance(targets, dict) or targets.get("family", family) != family:
        raise ValueError("Invalid targets or mismatched family")
    constraints = {}
    for key, raw in targets.items():
        if key == "family":
            continue
        field = _FIELDS.get(key, key)
        if field not in _UNITS or field in constraints:
            raise ValueError("Unknown or repeated target")
        op = None
        if isinstance(raw, str):
            match = re.fullmatch(
                rf"\s*(<=?|>=?)?\s*({_NUMBER})\s*({_UNITS[field]})?\s*",
                _normalize(raw),
                re.IGNORECASE,
            )
            if not match:
                raise ValueError("Invalid target value or unit")
            op, number, unit = match.groups()
            raw = Decimal(number)
            if field == _WAVE:
                raw *= _LENGTH[(unit or "nm").lower()]
        value = _number(raw)
        if (field == _WAVE and (op or value <= 0)) or (field == _LOSS and value < 0):
            raise ValueError("Invalid wavelength or loss target")
        constraints[field] = (op, value)
    if not constraints.keys() & _TOLERANCE.keys():
        raise ValueError("Missing optical target")
    return constraints


def _measure(raw, constraints):
    if not isinstance(raw, dict) or raw.get("error") or raw.get("verified", True) is not True:
        raise ValueError("Solver did not verify the design")
    observed = {k: _number(raw[k]) for k in (*_UNITS, "n_eff") if k in raw}
    if constraints.keys() - observed.keys():
        raise ValueError("Missing required measurement")
    if observed.get(_LOSS, 0) < 0 or observed.get(_WAVE, 1) <= 0:
        raise ValueError("Invalid measured loss or wavelength")
    if _WAVE in constraints and observed[_WAVE] != constraints[_WAVE][1]:
        raise ValueError("Wrong measurement wavelength")
    return observed


def _score(observed, constraints):
    failed, distances = [], []
    for field, tolerance in _TOLERANCE.items():
        if field not in constraints:
            continue
        op, target = constraints[field]
        if op:
            passed = _COMPARE[op](observed[field], target)
        else:
            error = abs(observed[field] - target)
            passed = error < tolerance
            distances.append(error / (abs(target) + _EPS))
        if not passed:
            failed.append("loss" if field == _LOSS else "dispersion")
    quality = None
    if len(distances) == 2:
        quality = float(1 - sum(distances) / 2)
        if not math.isfinite(quality):
            quality = None
    return failed, quality


class Verifier:
    """Send the proposed geometry and optical targets to the solver over stdin.

    The command must return one JSON object on stdout with numeric loss_db_km
    and/or dispersion_ps_nm_km, plus wavelength_nm if a wavelength was requested.
    Only complete measurements are cached. Counters are per request.
    """

    def __init__(self, command: list[str] | None = None):
        if command is not None and (
            not isinstance(command, list) or not all(isinstance(arg, str) for arg in command)
        ):
            raise TypeError("Expected a solver argument list")
        self._command = tuple(command or ())
        self._cache = {}

    def reset(self) -> None:
        """Discard all previous measurements, for example between data splits."""
        self._cache.clear()

    def verify(self, family: str, design: dict | None, targets: dict) -> dict:
        result = {"verified": False, "passed": None, "quality": None, "calls": 0, "redundant": 0}
        if not self._command:
            return dict(result, reason="No solver configured")
        if (
            not isinstance(family, str)
            or not family.strip()
            or not isinstance(design, dict)
            or not design
        ):
            return dict(result, reason="Missing family or geometry")
        try:
            constraints = _constraints(family, targets)
            request = json.dumps(
                {"family": family, "design": design, "targets": targets},
                sort_keys=True,
                allow_nan=False,
            )
        except (TypeError, ValueError, ArithmeticError, RecursionError):
            return dict(result, reason="Invalid geometry or targets")
        if request in self._cache:
            result["redundant"] = 1
            observed = self._cache[request]
        else:
            result["calls"] = 1
            try:
                proc = subprocess.run(
                    self._command,
                    input=request + "\n",
                    encoding="utf-8",
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=300,
                    shell=False,
                )
                observed = _measure(json.loads(proc.stdout, parse_float=Decimal), constraints)
            except OSError:
                return dict(result, calls=0, reason="Cannot start solver")
            except subprocess.SubprocessError:
                return dict(result, reason="Solver failed or timed out")
            except (ValueError, TypeError, ArithmeticError, RecursionError):
                return dict(result, reason="Invalid or incomplete solver measurements")
            self._cache[request] = observed
        failed, quality = _score(observed, constraints)
        return dict(
            result,
            verified=True,
            passed=not failed,
            failed_targets=failed,
            quality=quality,
            measurements={k: float(v) for k, v in observed.items()},
        )
