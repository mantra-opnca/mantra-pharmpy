"""Translate every structural candidate a PharmPy search space describes.

This is a translation of the candidate set, not a search: nothing is fitted, ranked or dropped. Each
candidate the expression describes has an entry, with the reason where there is no package for it.
"""

from __future__ import annotations

import hashlib
import json
from itertools import product
from typing import Any

import pharmpy
from pharmpy.mfl import Absorption, Elimination, LagTime, ModelFeature, ModelFeatures, Peripherals, Transits
from pharmpy.model import Model
from pharmpy.modeling.mfl import generate_transformations, get_model_features

from .errors import TranslationRefused
from .from_pharmpy import from_pharmpy
from .version import ADAPTER, ADAPTER_VERSION

MANIFEST_SCHEMA = "mantra-pharmpy.search-expansion/v1"
STRUCTURAL = (Absorption, Elimination, LagTime, Transits, Peripherals)


def candidate_features(model: Model, expression: str) -> list[tuple[ModelFeature, ...]]:
    """One feature of every kind in the expression, in every combination."""
    space = ModelFeatures.create(expression)
    space = space if space.is_expanded() else space.expand(model)
    other = sorted({type(f).__name__ for f in space if not isinstance(f, STRUCTURAL)})
    if other:
        raise ValueError(f"only structural PK features are expanded, not {other}")
    groups: dict[str, list[ModelFeature]] = {}
    for feature in space:
        groups.setdefault(type(feature).__name__, []).append(feature)
    return list(product(*groups.values()))


def expand_search_space(
    model: Model, expression: str, **import_options: Any
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """`(packages by candidate id, manifest)`. `import_options` go to `from_pharmpy`.

    A candidate is `translated`, `refused` (the package cannot state it, or lacks a unit),
    or `not_built` (PharmPy could not build it, or built a model without the features asked for).
    """
    packages: dict[str, dict[str, Any]] = {}
    entries = []
    combinations = candidate_features(model, expression)
    for number, features in enumerate(combinations, 1):
        entry: dict[str, Any] = {"id": f"candidate_{number:0{len(str(len(combinations)))}}",
                                 "features": [str(f) for f in features]}
        entries.append(entry)
        candidate = model
        try:
            for feature in features:
                for transform in generate_transformations([feature]):
                    candidate = transform(candidate)
            candidate = candidate.update_source()
            found = _features(candidate)
        except Exception as error:  # a PharmPy transformation raises many types
            entry |= {"status": "not_built", "reason": f"{type(error).__name__}: {error}"}
            continue
        missing = [str(f) for f in features if str(f) not in {str(g) for g in found}]
        if missing:
            entry |= {"status": "not_built",
                      "reason": f"PharmPy's model does not have {missing}; it has {[str(f) for f in found]}"}
            continue
        try:
            package, certificate = from_pharmpy(candidate.replace(name=entry["id"]), **import_options)
        except TranslationRefused as refused:
            entry |= {"status": "refused", "reason": str(refused)}
            continue
        if certificate["status"] != "verified":
            why = [f"{e['construct']}: {e['explanation']}" for e in certificate["entries"] if e["class"] in ("unsupported", "lossy")]
            entry |= {"status": "refused", "reason": "; ".join(why) or certificate["verification"].get("compile_note", "")}
            continue
        entry |= {"status": "translated", "package_sha256": _digest(package),
                  "held_parameter_request": certificate["held_parameter_request"]}
        packages[entry["id"]] = package
    counts = {s: sum(e["status"] == s for e in entries) for s in ("translated", "refused", "not_built")}
    return packages, {
        "schema_version": MANIFEST_SCHEMA,
        "adapter": ADAPTER,
        "adapter_version": ADAPTER_VERSION,
        "pharmpy_version": pharmpy.__version__,
        "source_model": model.name,
        "source_expression": expression,
        "counts": counts,
        "candidates": entries,
    }


def _features(model: Model) -> list[ModelFeature]:
    found = get_model_features(model)
    return list(ModelFeatures.create(found) if isinstance(found, str) else found)


def _digest(document: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
