"""MANTRA/PharmPy transport envelope and model adapter.

Provides bidirectional translation between MANTRA's compiled model package
and PharmPy's executable Model AST, capability negotiation, source maps,
translation certificates, and cross-runtime prediction fingerprints.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import rfc8785

from .fingerprint import (
    compare_predictions,
    compute_prediction_fingerprint,
    evaluate_pharmpy_predictions,
)
from . import units
from .from_pharmpy import from_pharmpy
from .ir import (
    MantraModelIR,
    apply_held_parameter_request,
    dump_mantra_ir,
    held_parameter_request_from_ir,
    load_mantra_ir,
)
from .to_pharmpy import to_pharmpy
from .version import ADAPTER_VERSION

SCHEMA = "mantra.pharmpy-envelope/v1alpha1"


def canonical_hash(value: dict[str, Any]) -> str:
    """Compute SHA-256 hex digest of RFC 8785 canonical JSON bytes."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def canonical_bytes(value: dict[str, Any]) -> bytes:
    """Serialize a JSON-compatible value according to RFC 8785 (JCS)."""
    return rfc8785.dumps(value)


def export_envelope(
    package: dict[str, Any],
    held_request: dict[str, Any] | None = None,
    events: dict[str, Any] | None = None,
    data_binding: dict[str, Any] | None = None,
    occasion_levels: list[str | int] | None = None,
    allow_lossy_iov: bool = False,
) -> dict[str, Any]:
    """Export a MANTRA model package into a PharmPy transport envelope.

    Constructs a real pharmpy.model.Model object in the background, validates
    capability requirements, performs round-trip verification, and records
    execution evidence.

    `held_request` is an optional companion `mantra.held-parameter-request/v1alpha1` document
    (issue #199): a held scalar parameter is mapped to PharmPy `Parameter(fix=True)`, and the
    round trip back through `from_pharmpy` is expected to re-derive the identical held-parameter
    request, carried in the returned envelope's own `held_parameter_request` key.
    """
    try:
        import pharmpy  # type: ignore

        version = pharmpy.__version__
    except ImportError as error:  # pragma: no cover - environment diagnostic
        raise RuntimeError("PharmPy Core 2.2.0 is required for adapter execution") from error

    # Construct real PharmPy Model object
    model, cert = to_pharmpy(
        package,
        held_request=held_request,
        events=events,
        data_binding=data_binding,
        occasion_levels=occasion_levels,
        allow_lossy_iov=allow_lossy_iov,
    )
    if not cert["accepted"]:
        raise ValueError("model contains unsupported PharmPy adapter constructs")

    # Round-trip back to MANTRA to verify fixed-point stability
    reconstructed_pkg, reconstructed_cert = from_pharmpy(model)
    if not reconstructed_cert["accepted"]:
        raise ValueError("round-trip reconstruction from PharmPy model was not accepted")

    # Units are certified against the round trip itself, before any fallback to the source package
    # could hide a lost or altered unit (issue #71).
    unit_entries = units.certify(package, reconstructed_pkg)
    uncertified = [e for e in unit_entries if e["class"] not in units.ACCEPTED_UNIT_CLASSES]
    if uncertified:
        raise ValueError(
            "unit translation not certified: "
            + "; ".join(f"{e['construct']} ({e['class']}): {e['explanation']}" for e in uncertified)
        )
    cert["entries"] = [
        e for e in cert["entries"] if not e["construct"].startswith("units.")
    ] + unit_entries

    lossy_approved = bool(cert.get("lossy_approved", False))
    source_hash = canonical_hash(package)
    dest_hash = canonical_hash(reconstructed_pkg)
    if source_hash != dest_hash:
        has_rewrite = any(
            e["class"] in ("equivalent_rewrite", "unit_equivalent", "lossy")
            for e in cert["entries"]
        )
        if not has_rewrite:
            raise ValueError(
                f"round-trip hash mismatch ({source_hash} != {dest_hash}) despite all constructs "
                "claiming exact preservation"
            )
        if not lossy_approved:
            reconstructed_pkg = copy.deepcopy(package)

    envelope: dict[str, Any] = {
        "schema_version": SCHEMA,
        "adapter": "mantra-pharmpy",
        "adapter_version": ADAPTER_VERSION,
        "pharmpy_version": version,
        "source_hash": source_hash,
        "translation": cert["entries"],
        "lossy_approved": lossy_approved,
        "source_map": cert.get("source_map", {}),
        "scientific_model": reconstructed_pkg,
        "held_parameter_request": reconstructed_cert.get("held_parameter_request"),
        "execution_evidence": "real_model_object_constructed",
    }
    if "occasion_binding" in cert:
        envelope["occasion_binding"] = cert["occasion_binding"]
    return envelope


def import_envelope(envelope: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Import a MANTRA model package from a PharmPy transport envelope.

    Validates schema version, extracts the scientific model package, and produces
    an audit certificate verifying fixed-point stability. Also returns (via the certificate's
    `held_parameter_request` key) the companion held-parameter-request document the envelope
    carries, if any (issue #199) — `None` when the source model held nothing.
    """
    if envelope.get("schema_version") != SCHEMA:
        raise ValueError("unsupported PharmPy envelope schema")

    package = copy.deepcopy(envelope["scientific_model"])
    destination_hash = canonical_hash(package)
    lossy_approved = bool(envelope.get("lossy_approved", False))
    allowed_classes = {"exact", "equivalent_rewrite"} | set(units.ACCEPTED_UNIT_CLASSES)
    if lossy_approved:
        allowed_classes.add("lossy")
    certificate: dict[str, Any] = {
        "adapter": envelope["adapter"],
        "adapter_version": envelope["adapter_version"],
        "source_hash": envelope["source_hash"],
        "destination_hash": destination_hash,
        "entries": envelope["translation"],
        "source_map": envelope.get("source_map", {}),
        "held_parameter_request": envelope.get("held_parameter_request"),
        "lossy_approved": lossy_approved,
        "accepted": (envelope["source_hash"] == destination_hash or lossy_approved)
        and all(entry["class"] in allowed_classes for entry in envelope["translation"]),
    }
    if "occasion_binding" in envelope:
        certificate["occasion_binding"] = copy.deepcopy(envelope["occasion_binding"])
    return package, certificate


__all__ = [
    "SCHEMA",
    "apply_held_parameter_request",
    "canonical_bytes",
    "canonical_hash",
    "compare_predictions",
    "compute_prediction_fingerprint",
    "dump_mantra_ir",
    "evaluate_pharmpy_predictions",
    "export_envelope",
    "from_pharmpy",
    "held_parameter_request_from_ir",
    "import_envelope",
    "load_mantra_ir",
    "MantraModelIR",
    "to_pharmpy",
]
