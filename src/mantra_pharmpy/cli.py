from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .adapter import (
    compute_prediction_fingerprint,
    export_envelope,
    from_pharmpy,
    import_envelope,
    to_pharmpy,
)
from .data import bind, propose_binding
from .errors import TranslationRefused
from .code_export import export_code
from .search import expand_search_space
from .update_check import render_text, update_check


def _resolve_output(positional: Path | None, flag: Path | None, flag_name: str = "output") -> Path:
    target = flag or positional
    if target is None:
        raise SystemExit(f"error: {flag_name} path is required (positional or -o/--output)")
    return target


def _parse_times(raw_times: list[str] | None) -> list[float]:
    if not raw_times:
        return [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
    parsed: list[float] = []
    for token in raw_times:
        for part in token.split(","):
            part = part.strip()
            if part:
                parsed.append(float(part))
    return parsed


def _parse_occasion_levels(raw_levels: list[str] | None) -> list[str] | None:
    if not raw_levels:
        return None
    parsed: list[str] = []
    for token in raw_levels:
        for part in token.split(","):
            part = part.strip()
            if part:
                parsed.append(part)
    return parsed or None


def _add_iov_export_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--events",
        type=Path,
        default=None,
        help="Optional companion mantra.events/v1alpha5 document for occasion-level (IOV) export (issue #172)",
    )
    subparser.add_argument(
        "--data-binding",
        type=Path,
        default=None,
        help="Optional companion mantra.data-binding/v1alpha2 document for occasion-level (IOV) export (issue #172)",
    )
    subparser.add_argument(
        "--occasion-levels",
        type=str,
        nargs="+",
        default=None,
        help="Optional space- or comma-separated occasion category levels (e.g. 1,2,3) for IOV export",
    )
    subparser.add_argument(
        "--allow-lossy-iov",
        action="store_true",
        default=False,
        help="Opt into lossy lowering of non-column occasion rules against --events into synthesized OCC = 1..K_max",
    )


def _write_pharmpy_model(model: Any, output_path: Path) -> None:
    """Serialize a PharmPy Model to `output_path`, preserving `name` and `description`."""
    payload = model.to_dict()
    payload["name"] = model.name
    payload["description"] = model.description
    output_path.write_bytes((json.dumps(payload, indent=2) + "\n").encode())


def _read_pharmpy_model(model_path: Path) -> Any:
    """Read a PharmPy Model from `model_path` (either serialized PharmPy JSON/.ppmod or external control stream)."""
    from pharmpy.model import Model
    import pharmpy.modeling as pm

    text = model_path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{"):
        data = json.loads(text)
        if isinstance(data, dict) and {"parameters", "random_variables", "statements"} <= set(data):
            model = Model.from_dict(data)
            return model.replace(
                name=data.get("name") or model_path.stem,
                description=data.get("description", ""),
            )
    return pm.read_model(model_path)


def _write_json(path: Path, document: Any) -> None:
    path.write_bytes((json.dumps(document, indent=2) + "\n").encode())


def _import_model(args: argparse.Namespace) -> int:
    """Write a package only when its certificate says `verified`, and the certificate always."""
    out_path = _resolve_output(args.output, args.output_flag)

    def option(path: Path | None) -> Any:
        return json.loads(path.read_text(encoding="utf-8")) if path else None

    package = None
    try:
        package, certificate = from_pharmpy(
            _read_pharmpy_model(args.model),
            unit_overrides=option(args.units),
            covariates=option(args.covariates),
            administration_ids=option(args.administration_ids),
        )
        problem = "; ".join(
            f"{entry['construct']}: {entry['explanation']}"
            for entry in certificate["entries"]
            if entry["class"] in ("unsupported", "lossy")
        ) or certificate["verification"].get("compile_note", "")
    except TranslationRefused as refused:
        certificate, problem = refused.certificate, str(refused)
    if args.certificate:
        _write_json(args.certificate, certificate)
    if certificate["status"] == "verified":
        _write_json(out_path, package)
        held_request = certificate.get("held_parameter_request")
        if held_request is not None:
            _write_json(args.held_request_output or out_path.with_suffix(".held-request.json"), held_request)
        return 0
    print(f"error: {certificate['status']}: {problem}", file=sys.stderr)
    if certificate["status"] == "incomplete" and args.draft_output:
        _write_json(args.draft_output, package)
        print(f"wrote the unverified draft {args.draft_output}", file=sys.stderr)
    return 1


def _propose_binding(args: argparse.Namespace) -> int:
    """The ledger is always written; the profile, table and events only for a complete binding."""
    decisions = json.loads(args.decisions.read_text(encoding="utf-8")) if args.decisions else None
    certificate = json.loads(args.certificate.read_text(encoding="utf-8"))
    try:
        proposal = propose_binding(_read_pharmpy_model(args.model), certificate, decisions)
        _write_json(args.ledger_output, proposal.ledger)
        events = bind(proposal)[0] if args.events_output or not proposal.complete else None
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    args.csv_output.write_bytes(proposal.csv.encode())
    _write_json(args.profile_output, proposal.profile)
    if args.events_output:
        _write_json(args.events_output, events)
    elif proposal.ledger["restored_series_values"]:
        print(
            "note: `mantra bind-data` alone drops the repeated covariate values the ledger lists under "
            "`restored_series_values`; use --events-output to bind with them",
            file=sys.stderr,
        )
    return 0


def _export_code(args: argparse.Namespace) -> int:
    """Write model text that passed its checks, and the report always."""
    held = json.loads(args.held_request.read_text(encoding="utf-8")) if args.held_request else None
    try:
        code, report = export_code(json.loads(args.model.read_text(encoding="utf-8")), args.target, held_request=held)
    except ValueError as error:
        if args.report and getattr(error, "certificate", None):
            _write_json(args.report, error.certificate)
        print(f"error: {error}", file=sys.stderr)
        return 1
    args.output.write_bytes(code.encode())
    if args.report:
        _write_json(args.report, report)
    if report["status"] != "read_back":
        print(f"note: {report['status']}: {report['notes'][-1]}", file=sys.stderr)
    return 0


def _expand_search(args: argparse.Namespace) -> int:
    """Write a package per translated candidate and a manifest of every candidate."""

    def option(path: Path | None) -> Any:
        return json.loads(path.read_text(encoding="utf-8")) if path else None

    try:
        packages, manifest = expand_search_space(
            _read_pharmpy_model(args.model), args.mfl,
            unit_overrides=option(args.units), covariates=option(args.covariates),
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for name, package in packages.items():
        _write_json(args.output_directory / f"{name}.model.json", package)
    _write_json(args.output_directory / "manifest.json", manifest)
    print(json.dumps(manifest["counts"]), file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="mantra-pharmpy")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # export-envelope
    export_env = subparsers.add_parser("export-envelope")
    export_env.add_argument("model", type=Path)
    export_env.add_argument("output", type=Path, nargs="?", default=None)
    export_env.add_argument("-o", "--output", dest="output_flag", type=Path, default=None)
    export_env.add_argument(
        "--held-request",
        type=Path,
        default=None,
        help="Optional companion mantra.held-parameter-request/v1alpha1 document (issue #199)",
    )
    _add_iov_export_args(export_env)

    # import-envelope
    import_env = subparsers.add_parser("import-envelope")
    import_env.add_argument("envelope", type=Path)
    import_env.add_argument("model_output", type=Path, nargs="?", default=None)
    import_env.add_argument("certificate_output", type=Path, nargs="?", default=None)
    import_env.add_argument("-o", "--output", dest="output_flag", type=Path, default=None)
    import_env.add_argument("--certificate", dest="certificate_flag", type=Path, default=None)

    # export-model
    export_mod = subparsers.add_parser("export-model")
    export_mod.add_argument("model", type=Path, help="MANTRA model JSON file")
    export_mod.add_argument("output", type=Path, nargs="?", default=None, help="Target PharmPy model output file")
    export_mod.add_argument("-o", "--output", dest="output_flag", type=Path, default=None, help="Target PharmPy model output file")
    export_mod.add_argument("--certificate", type=Path, default=None, help="Optional certificate output JSON")
    export_mod.add_argument(
        "--held-request",
        type=Path,
        default=None,
        help="Optional companion mantra.held-parameter-request/v1alpha1 document (issue #199): "
        "held scalar parameters and covariance targets are mapped to PharmPy Parameter(fix=True)",
    )
    _add_iov_export_args(export_mod)

    # import-model
    import_mod = subparsers.add_parser("import-model")
    import_mod.add_argument("model", type=Path, help="PharmPy model file")
    import_mod.add_argument("output", type=Path, nargs="?", default=None, help="Target MANTRA model JSON file")
    import_mod.add_argument("-o", "--output", dest="output_flag", type=Path, default=None, help="Target MANTRA model JSON file")
    import_mod.add_argument("--certificate", type=Path, default=None, help="Optional certificate output JSON")
    import_mod.add_argument(
        "--units",
        type=Path,
        default=None,
        help="Optional JSON mapping of parameter/individual-parameter/endpoint IDs to UCUM unit strings",
    )
    import_mod.add_argument(
        "--covariates",
        type=Path,
        default=None,
        help='JSON declaring each data column the model reads, e.g. {"WGT": {"kind": "time_varying", '
        '"unit": "kg", "imputation": "step_backward"}}',
    )
    import_mod.add_argument(
        "--administration-ids",
        type=Path,
        default=None,
        help='JSON giving a dosed compartment its ADMID where the doses share one, e.g. {"DEPOT": 1, "CENTRAL": 2}',
    )
    import_mod.add_argument(
        "--draft-output",
        type=Path,
        default=None,
        help="Write the package here when the import is incomplete (a missing unit); it is not a verified model",
    )
    import_mod.add_argument(
        "--held-request-output",
        type=Path,
        default=None,
        help="Optional output path for a companion mantra.held-parameter-request/v1alpha1 "
        "document (issue #199), written only when the source PharmPy model has a fixed "
        "parameter; defaults to <output> with a .held-request.json suffix",
    )

    # propose-binding
    binding = subparsers.add_parser("propose-binding", help="Propose a MANTRA data binding for a model's dataset")
    binding.add_argument("model", type=Path, help="The PharmPy model file that was imported")
    binding.add_argument("--certificate", type=Path, required=True, help="The certificate import-model wrote")
    binding.add_argument("--decisions", type=Path, default=None, help="JSON with the decisions the ledger asks for")
    binding.add_argument("--ledger-output", type=Path, required=True)
    binding.add_argument("--profile-output", type=Path, required=True)
    binding.add_argument("--csv-output", type=Path, required=True)
    binding.add_argument("--events-output", type=Path, default=None, help="Bind too, and write the event document")

    # fingerprint
    code = subparsers.add_parser("export-code", help="Write a package as NONMEM, nlmixr2 or rxode2 text")
    code.add_argument("model", type=Path, help="MANTRA model package")
    code.add_argument("--target", required=True, choices=["nonmem", "nlmixr", "rxode"])
    code.add_argument("--held-request", type=Path, help="mantra.held-parameter-request/v1alpha1 document")
    code.add_argument("--output", type=Path, required=True)
    code.add_argument("--report", type=Path, help="Where to write the checks made and the renamed parameters")

    search = subparsers.add_parser(
        "expand-search", help="Translate every structural candidate of a PharmPy search space, without ranking"
    )
    search.add_argument("model", type=Path, help="PharmPy model or NONMEM control stream")
    search.add_argument("--mfl", required=True, help="Search space, for example 'ABSORPTION([FO,ZO]);PERIPHERALS(0..1)'")
    search.add_argument("--units", type=Path, help="Units, as for import-model; name every candidate's parameters")
    search.add_argument("--covariates", type=Path, help="Covariate declarations, as for import-model")
    search.add_argument("--output-directory", type=Path, required=True)

    fp_parser = subparsers.add_parser("fingerprint")
    fp_parser.add_argument("model", type=Path, help="MANTRA model JSON file")
    fp_parser.add_argument("--dose", type=float, default=100.0, help="Administered dose amount")
    fp_parser.add_argument(
        "--times",
        type=str,
        nargs="+",
        default=None,
        help="Observation times (space-separated or comma-separated)",
    )
    fp_parser.add_argument("--dvid", type=int, default=1, help="Dependent variable DVID (default: 1)")

    update = subparsers.add_parser("update-check", help="Say whether a newer release of the adapter is published")
    update.add_argument("--json", action="store_true", help="Print one JSON document")

    args = parser.parse_args()

    if args.command == "update-check":
        check = update_check()
        print(json.dumps(check) if args.json else render_text(check))

    elif args.command == "export-envelope":
        out_path = _resolve_output(args.output, args.output_flag)
        package = json.loads(args.model.read_text(encoding="utf-8"))
        held_request = (
            json.loads(args.held_request.read_text(encoding="utf-8")) if args.held_request else None
        )
        events = json.loads(args.events.read_text(encoding="utf-8")) if args.events else None
        data_binding = (
            json.loads(args.data_binding.read_text(encoding="utf-8")) if args.data_binding else None
        )
        occasion_levels = _parse_occasion_levels(args.occasion_levels)
        out_path.write_bytes(
            (
                json.dumps(
                    export_envelope(
                        package,
                        held_request=held_request,
                        events=events,
                        data_binding=data_binding,
                        occasion_levels=occasion_levels,
                        allow_lossy_iov=args.allow_lossy_iov,
                    ),
                    indent=2,
                )
                + "\n"
            ).encode()
        )

    elif args.command == "import-envelope":
        model_out = _resolve_output(args.model_output, args.output_flag, "model_output")
        cert_out = args.certificate_flag or args.certificate_output
        envelope = json.loads(args.envelope.read_text(encoding="utf-8"))
        package, certificate = import_envelope(envelope)
        model_out.write_bytes((json.dumps(package, indent=2) + "\n").encode())
        if cert_out is not None:
            cert_out.write_bytes((json.dumps(certificate, indent=2) + "\n").encode())

    elif args.command == "export-model":
        out_path = _resolve_output(args.output, args.output_flag)
        package = json.loads(args.model.read_text(encoding="utf-8"))
        held_request = (
            json.loads(args.held_request.read_text(encoding="utf-8")) if args.held_request else None
        )
        events = json.loads(args.events.read_text(encoding="utf-8")) if args.events else None
        data_binding = (
            json.loads(args.data_binding.read_text(encoding="utf-8")) if args.data_binding else None
        )
        occasion_levels = _parse_occasion_levels(args.occasion_levels)
        model, cert = to_pharmpy(
            package,
            held_request=held_request,
            events=events,
            data_binding=data_binding,
            occasion_levels=occasion_levels,
            allow_lossy_iov=args.allow_lossy_iov,
        )
        _write_pharmpy_model(model, out_path)
        if args.certificate:
            args.certificate.write_bytes((json.dumps(cert, indent=2) + "\n").encode())

    elif args.command == "import-model":
        return _import_model(args)

    elif args.command == "propose-binding":
        return _propose_binding(args)

    elif args.command == "export-code":
        return _export_code(args)

    elif args.command == "expand-search":
        return _expand_search(args)

    elif args.command == "fingerprint":
        package = json.loads(args.model.read_text(encoding="utf-8"))
        model, _ = to_pharmpy(package)
        times = _parse_times(args.times)
        fp = compute_prediction_fingerprint(model, times=times, dose=args.dose, dvid=args.dvid)
        print(json.dumps(fp, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
