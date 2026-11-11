import json
import subprocess
from pathlib import Path

from mantra_pharmpy import canonical_hash


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    root = _root()
    return subprocess.run(
        ["uv", "run", "--project", str(root / "adapters" / "pharmpy"), "mantra-pharmpy", *args],
        capture_output=True,
        text=True,
        check=True,
    )


def test_cli_export_and_import_model_round_trip(tmp_path):
    """Issue #208: `mantra-pharmpy export-model` and `import-model` must serialize and deserialize
    PharmPy models (including `Bolus`/`Infusion` doses and held-parameter requests) cleanly."""
    root = _root()
    for fname in (
        "one_compartment_oral.model.json",
        "mammillary_three_compartment.model.json",
        "two_compartment_iv_bolus.model.json",
    ):
        model_path = root / "fixtures" / fname
        orig_pkg = json.loads(model_path.read_text())
        exported_mod = tmp_path / f"{model_path.stem}.mod"
        export_cert = tmp_path / f"{model_path.stem}.export-cert.json"
        imported_json = tmp_path / f"{model_path.stem}.imported.json"
        import_cert = tmp_path / f"{model_path.stem}.import-cert.json"

        _run_cli(
            "export-model",
            str(model_path),
            "-o",
            str(exported_mod),
            "--certificate",
            str(export_cert),
        )
        assert exported_mod.exists()
        assert json.loads(export_cert.read_text())["accepted"] is True

        _run_cli(
            "import-model",
            str(exported_mod),
            "-o",
            str(imported_json),
            "--certificate",
            str(import_cert),
        )
        assert imported_json.exists()
        assert json.loads(import_cert.read_text())["accepted"] is True
        rebuilt_pkg = json.loads(imported_json.read_text())
        assert canonical_hash(rebuilt_pkg) == canonical_hash(orig_pkg)


def test_cli_export_and_import_model_with_held_request(tmp_path):
    root = _root()
    model_path = root / "fixtures" / "one_compartment_oral.model.json"
    held_req_path = tmp_path / "held.json"
    held_req = {
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "parameter", "id": "V"}],
    }
    held_req_path.write_bytes(json.dumps(held_req).encode())

    exported_mod = tmp_path / "oral_held.mod"
    imported_json = tmp_path / "oral_imported.json"
    held_out = tmp_path / "oral_imported.held-request.json"

    _run_cli(
        "export-model",
        str(model_path),
        str(exported_mod),
        "--held-request",
        str(held_req_path),
    )
    _run_cli(
        "import-model",
        str(exported_mod),
        str(imported_json),
        "--held-request-output",
        str(held_out),
    )
    assert held_out.exists()
    assert json.loads(held_out.read_text()) == held_req


def test_cli_comma_separated_times_and_output_flags(tmp_path):
    root = _root()
    model_path = root / "fixtures" / "one_compartment_oral.model.json"
    env_path = tmp_path / "env.json"
    out_model = tmp_path / "out.json"
    out_cert = tmp_path / "cert.json"

    _run_cli("export-envelope", str(model_path), "-o", str(env_path))
    _run_cli(
        "import-envelope",
        str(env_path),
        "-o",
        str(out_model),
        "--certificate",
        str(out_cert),
    )
    assert json.loads(out_cert.read_text())["accepted"] is True

    res = _run_cli("fingerprint", str(model_path), "--dose", "100.0", "--times", "0.5,1.0,2.0,4.0")
    fp = json.loads(res.stdout)
    assert fp["times"] == [0.5, 1.0, 2.0, 4.0]
    assert len(fp["predictions"]) == 4


def test_cli_iov_export_and_import_with_events_and_lossy_opt_in(tmp_path):
    """Issue #172: CLI `--events`, `--data-binding`, `--occasion-levels`, and `--allow-lossy-iov`
    flags on `export-model` and `export-envelope`."""
    root = _root()
    form_path = root / "fixtures" / "one_compartment_oral_iov_formulation.model.json"
    events_path = root / "fixtures" / "one_compartment_oral_iov.events.json"

    exported_mod = tmp_path / "iov_lossy.mod"
    export_cert = tmp_path / "iov_lossy.cert.json"
    env_path = tmp_path / "iov_lossy.env.json"
    imported_mod = tmp_path / "iov_imported.model.json"
    import_cert = tmp_path / "iov_imported.cert.json"

    _run_cli(
        "export-model",
        str(form_path),
        "-o",
        str(exported_mod),
        "--events",
        str(events_path),
        "--allow-lossy-iov",
        "--certificate",
        str(export_cert),
    )
    cert_data = json.loads(export_cert.read_text())
    assert cert_data["accepted"] is True
    assert cert_data["lossy_approved"] is True
    assert cert_data["occasion_binding"]["synthesized_occ"]["k_max"] == 2

    _run_cli(
        "export-envelope",
        str(form_path),
        "-o",
        str(env_path),
        "--events",
        str(events_path),
        "--allow-lossy-iov",
    )
    _run_cli(
        "import-envelope",
        str(env_path),
        "-o",
        str(imported_mod),
        "--certificate",
        str(import_cert),
    )
    imp_cert_data = json.loads(import_cert.read_text())
    assert imp_cert_data["accepted"] is True
    assert imp_cert_data["lossy_approved"] is True
