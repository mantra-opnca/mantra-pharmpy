import json
import math
import subprocess
from pathlib import Path

import pharmpy.modeling as pm
import pytest

from mantra_pharmpy import canonical_hash, export_envelope, from_pharmpy, import_envelope, to_pharmpy


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _strip_component_and_endpoint_meta(model):
    """Return a copy of `model` with `components` and `endpoints` removed from `MANTRA-METADATA`."""
    prefix = "MANTRA-METADATA:"
    assert model.description.startswith(prefix)
    meta = json.loads(model.description[len(prefix) :])
    meta.pop("components", None)
    meta.pop("endpoints", None)
    return model.replace(description=prefix + json.dumps(meta))


def test_ast_reconstruction_without_cached_components_or_endpoints():
    """`from_pharmpy` must reconstruct `components` and `endpoints` from the PharmPy AST itself,
    not by blindly reading back cached `MANTRA-METADATA`."""
    root = _root()
    fixtures = [
        "one_compartment_oral.model.json",
        "mammillary_two_compartment.model.json",
        "mammillary_three_compartment.model.json",
        "mammillary_four_compartment_extravascular.model.json",
        "two_compartment_iv_bolus.model.json",
        "one_compartment_iv_bolus_michaelis_menten.model.json",
    ]
    for fname in fixtures:
        pkg = json.loads((root / "fixtures" / fname).read_text())
        model, cert = to_pharmpy(pkg)
        assert cert["accepted"] is True

        stripped = _strip_component_and_endpoint_meta(model)
        reconstructed, recon_cert = from_pharmpy(stripped)
        assert recon_cert["accepted"] is True, (fname, recon_cert["entries"])

        orig_comp = pkg["scientific_model"]["components"][0]
        recon_comp = reconstructed["scientific_model"]["components"][0]
        assert recon_comp["kind"] == orig_comp["kind"], fname
        assert recon_comp["id"] == orig_comp["id"], fname
        if orig_comp["kind"] != "generic_ode":
            assert recon_comp == orig_comp, fname
        else:
            assert recon_comp["compartments"] == orig_comp["compartments"], fname
            assert recon_comp["dosing"] == orig_comp["dosing"], fname

        orig_ep = pkg["scientific_model"]["endpoints"][0]
        recon_ep = reconstructed["scientific_model"]["endpoints"][0]
        assert recon_ep == orig_ep, fname


def test_michaelis_menten_and_zero_order_analytical_components_reconstruct_from_ast():
    root = _root()
    base = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())

    # 1. one_compartment_michaelis_menten
    mm_pkg = json.loads(json.dumps(base))
    mm_pkg["scientific_model"]["parameters"] = [
        {"id": "VMAX", "value": 40.0, "unit": {"symbol": "mg/h"}, "domain": "positive", "role": "structural"},
        {"id": "KM", "value": 2.0, "unit": {"symbol": "mg/L"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
    ]
    mm_pkg["scientific_model"]["random_effects"] = [
        {"id": "IIV", "effects": ["ETA_VMAX"], "covariance": [[0.09]]}
    ]
    mm_pkg["scientific_model"]["individual_parameters"] = [
        {
            "id": "Vmax_i",
            "unit": {"symbol": "mg/h"},
            "expression": {
                "op": "multiply",
                "args": [
                    {"op": "fixed", "id": "VMAX"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_VMAX"}},
                ],
            },
        },
        {"id": "Km_i", "unit": {"symbol": "mg/L"}, "expression": {"op": "fixed", "id": "KM"}},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
    ]
    mm_pkg["scientific_model"]["components"] = [
        {
            "kind": "one_compartment_michaelis_menten",
            "id": "PK",
            "administration": "iv_bolus",
            "vmax": "Vmax_i",
            "km": "Km_i",
            "volume": "V_i",
        }
    ]
    mm_pkg["scientific_model"]["endpoints"] = [
        {
            "id": "DV",
            "component": "PK",
            "prediction": "central_concentration",
            "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        }
    ]

    model, cert = to_pharmpy(mm_pkg)
    assert cert["accepted"] is True
    reconstructed, recon_cert = from_pharmpy(_strip_component_and_endpoint_meta(model))
    assert recon_cert["accepted"] is True
    assert reconstructed["scientific_model"] == mm_pkg["scientific_model"]

    # 2. one_compartment_zero_order_elimination
    zo_pkg = json.loads(json.dumps(mm_pkg))
    zo_pkg["scientific_model"]["parameters"][0] = {
        "id": "K0",
        "value": 5.0,
        "unit": {"symbol": "mg/h"},
        "domain": "positive",
        "role": "structural",
    }
    del zo_pkg["scientific_model"]["parameters"][1]
    zo_pkg["scientific_model"]["individual_parameters"] = [
        {
            "id": "K0_i",
            "unit": {"symbol": "mg/h"},
            "expression": {
                "op": "multiply",
                "args": [
                    {"op": "fixed", "id": "K0"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_VMAX"}},
                ],
            },
        },
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
    ]
    zo_pkg["scientific_model"]["components"] = [
        {
            "kind": "one_compartment_zero_order_elimination",
            "id": "PK",
            "administration": "infusion",
            "rate": "K0_i",
            "volume": "V_i",
        }
    ]
    model_zo, cert_zo = to_pharmpy(zo_pkg)
    assert cert_zo["accepted"] is True
    reconstructed_zo, recon_cert_zo = from_pharmpy(_strip_component_and_endpoint_meta(model_zo))
    assert recon_cert_zo["accepted"] is True
    assert reconstructed_zo["scientific_model"] == zo_pkg["scientific_model"]


def test_pharmpy_add_and_remove_peripheral_compartment_transforms():
    """Transforming a model with `pharmpy.modeling.add_peripheral_compartment` and
    `remove_peripheral_compartment` must update the reconstructed MANTRA component."""
    root = _root()
    oral_pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    model, _ = to_pharmpy(oral_pkg)

    # 1. Add peripheral compartment to 1-compartment oral model -> 2-compartment mammillary_linear
    two_comp_model = pm.add_peripheral_compartment(model)
    # Without unit overrides for the new PharmPy parameters POP_QP1/POP_VP1/QP1/VP1, missing units
    # are reported in the certificate (issue #71).
    rebuilt_unannotated, cert_unannotated = from_pharmpy(two_comp_unannotated := two_comp_model)
    assert cert_unannotated["accepted"] is False
    comp = rebuilt_unannotated["scientific_model"]["components"][0]
    assert comp == {
        "kind": "mammillary_linear",
        "id": "PK",
        "dosing": {
            "mode": "depot",
            "depots": [{"rate_constant": "Ka_i", "dosing": "bolus", "dose_fraction": None}],
        },
        "central_clearance": "CL_i",
        "central_volume": "V_i",
        "peripherals": [{"clearance": "QP1", "volume": "VP1"}],
    }

    # Supplying UCUM units for the newly added peripheral parameters produces an accepted package.
    rebuilt_annotated, cert_annotated = from_pharmpy(
        two_comp_unannotated,
        unit_overrides={
            "POP_QP1": "L/h",
            "POP_VP1": "L",
            "QP1": "L/h",
            "VP1": "L",
        },
    )
    assert cert_annotated["accepted"] is True

    # 2. Remove peripheral compartment from 2-compartment IV bolus model -> 1-compartment IV bolus
    two_pkg = json.loads((root / "fixtures" / "mammillary_two_compartment.model.json").read_text())
    m2, _ = to_pharmpy(two_pkg)
    m1 = pm.remove_peripheral_compartment(m2)
    rebuilt_1, cert_1 = from_pharmpy(m1)
    assert cert_1["accepted"] is True
    assert rebuilt_1["scientific_model"]["components"] == [
        {
            "kind": "one_compartment_linear",
            "id": "PK",
            "administration": "iv_bolus",
            "clearance": "CL_i",
            "volume": "V_i",
        }
    ]
    assert [p["id"] for p in rebuilt_1["scientific_model"]["parameters"]] == [
        "CL",
        "V",
        "SIGMA_ADD",
        "SIGMA_PROP",
    ]

    # 3. Remove peripheral compartment from 3-compartment infusion model -> 2-compartment infusion
    three_pkg = json.loads((root / "fixtures" / "mammillary_three_compartment.model.json").read_text())
    m3, _ = to_pharmpy(three_pkg)
    m3_reduced = pm.remove_peripheral_compartment(m3)
    rebuilt_3_red, cert_3_red = from_pharmpy(m3_reduced)
    assert cert_3_red["accepted"] is True
    assert rebuilt_3_red["scientific_model"]["components"] == [
        {
            "kind": "mammillary_linear",
            "id": "PK",
            "dosing": {"mode": "direct", "route": "infusion"},
            "central_clearance": "CL_i",
            "central_volume": "V_i",
            "peripherals": [{"clearance": "Q1_i", "volume": "V2_i"}],
        }
    ]


def test_pharmpy_error_model_transformations():
    """Changing the residual error model via `pharmpy.modeling` (`set_additive_error_model`,
    `set_proportional_error_model`, `set_combined_error_model`) updates the MANTRA endpoint
    likelihood and converts PharmPy's variance-parameterized RUV to MANTRA's SD parameterization."""
    root = _root()
    oral_pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    model, _ = to_pharmpy(oral_pkg)

    # 1. set_additive_error_model (default variance parameter `sigma = 0.01` -> SD `0.1`)
    m_add = pm.set_additive_error_model(model)
    rebuilt_add, cert_add = from_pharmpy(m_add, unit_overrides={"sigma": "mg/L"})
    assert cert_add["accepted"] is True
    assert rebuilt_add["scientific_model"]["endpoints"][0]["likelihood"] == {
        "kind": "additive_normal",
        "sigma_add": "sigma",
    }
    sigma_param = next(
        p for p in rebuilt_add["scientific_model"]["parameters"] if p["id"] == "sigma"
    )
    assert sigma_param["value"] == pytest.approx(math.sqrt(0.01))
    assert any(
        e["construct"] == "endpoint.DV.residual.additive_normal"
        and e["class"] == "equivalent_rewrite"
        for e in cert_add["entries"]
    )

    # 2. set_proportional_error_model (handles PharmPy's IPREDADJ Piecewise zero-guard)
    m_prop = pm.set_proportional_error_model(model)
    rebuilt_prop, cert_prop = from_pharmpy(m_prop, unit_overrides={"sigma": "1"})
    assert cert_prop["accepted"] is True
    assert rebuilt_prop["scientific_model"]["endpoints"][0]["likelihood"] == {
        "kind": "proportional_normal",
        "sigma_prop": "sigma",
    }
    sigma_prop = next(
        p for p in rebuilt_prop["scientific_model"]["parameters"] if p["id"] == "sigma"
    )
    assert sigma_prop["value"] == pytest.approx(math.sqrt(0.09))
    assert not any(
        ip["id"] == "IPREDADJ" for ip in rebuilt_prop["scientific_model"]["individual_parameters"]
    )

    # 3. set_combined_error_model + use_thetas_for_error_stdev (SD parameters directly)
    m_comb = pm.use_thetas_for_error_stdev(pm.set_combined_error_model(model))
    rebuilt_comb, cert_comb = from_pharmpy(
        m_comb,
        unit_overrides={"SD_epsilon_a": "mg/L", "SD_epsilon_p": "1"},
    )
    assert cert_comb["accepted"] is True
    assert rebuilt_comb["scientific_model"]["endpoints"][0]["likelihood"] == {
        "kind": "combined_normal",
        "sigma_add": "SD_epsilon_a",
        "sigma_prop": "SD_epsilon_p",
    }
    sd_a = next(
        p for p in rebuilt_comb["scientific_model"]["parameters"] if p["id"] == "SD_epsilon_a"
    )
    sd_p = next(
        p for p in rebuilt_comb["scientific_model"]["parameters"] if p["id"] == "SD_epsilon_p"
    )
    assert sd_a["value"] == pytest.approx(0.1)
    assert sd_p["value"] == pytest.approx(0.3)


def test_pharmpy_iiv_and_parameter_bound_transformations():
    """Splitting/joining IIV blocks and changing parameter bounds/estimates in `pharmpy.modeling`
    round-trip into the corresponding MANTRA IR structures."""
    root = _root()
    oral_pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    model, _ = to_pharmpy(oral_pkg)

    # Split ETA_KA from the joint IIV distribution (leaving [ETA_CL, ETA_V] joint)
    split_model = pm.split_joint_distribution(model, ["ETA_KA"])
    rebuilt_split, cert_split = from_pharmpy(split_model)
    assert cert_split["accepted"] is True
    re_block = rebuilt_split["scientific_model"]["random_effects"][0]
    assert re_block["structure"] == {
        "kind": "block_diagonal",
        "blocks": [["ETA_KA"], ["ETA_CL", "ETA_V"]],
    }

    # Split completely into diagonal NormalDistributions
    diag_model = pm.split_joint_distribution(model)
    rebuilt_diag, cert_diag = from_pharmpy(diag_model)
    assert cert_diag["accepted"] is True
    assert rebuilt_diag["scientific_model"]["random_effects"][0]["structure"] == {
        "kind": "block_diagonal",
        "blocks": [["ETA_CL"], ["ETA_V"], ["ETA_KA"]],
    }

    # Re-join all three into a single JointNormalDistribution (PharmPy's create_joint_distribution
    # inspects model.execution_steps when choosing initial values for newly created covariance cells)
    joined_model = pm.create_joint_distribution(
        pm.add_estimation_step(split_model, "FOCE", laplace=True),
        ["ETA_CL", "ETA_V", "ETA_KA"],
    )
    rebuilt_joined, cert_joined = from_pharmpy(joined_model)
    assert cert_joined["accepted"] is True
    assert "structure" not in rebuilt_joined["scientific_model"]["random_effects"][0]

    # Modify initial estimates and bounds in PharmPy
    bounded_model = pm.set_initial_estimates(model, {"CL": 5.5})
    bounded_model = pm.set_upper_bounds(bounded_model, {"CL": 50.0})
    bounded_model = pm.set_lower_bounds(bounded_model, {"V": 2.0})
    rebuilt_bounded, cert_bounded = from_pharmpy(bounded_model)
    assert cert_bounded["accepted"] is True
    params_by_id = {p["id"]: p for p in rebuilt_bounded["scientific_model"]["parameters"]}
    assert params_by_id["CL"]["value"] == 5.5
    assert params_by_id["CL"]["domain"] == {"bounded": {"lower": 0.0, "upper": 50.0}}
    assert params_by_id["V"]["domain"] == {"greater_than": {"lower": 2.0}}


def test_all_six_parameter_domains_round_trip():
    """All 6 MANTRA `ParameterDomain` variants (`real`, `positive`, `nonnegative`, `bounded`,
    `greater_than`, `less_than`) round-trip through `to_pharmpy` and `from_pharmpy`."""
    root = _root()
    pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    domains = [
        "positive",
        "nonnegative",
        "real",
        {"greater_than": {"lower": 1.5}},
        {"less_than": {"upper": 100.0}},
        {"bounded": {"lower": 0.1, "upper": 50.0}},
    ]
    for dom in domains:
        test_pkg = json.loads(json.dumps(pkg))
        test_pkg["scientific_model"]["parameters"][0]["domain"] = dom
        model, cert = to_pharmpy(test_pkg)
        assert cert["accepted"] is True
        reconstructed, recon_cert = from_pharmpy(model)
        assert recon_cert["accepted"] is True
        assert reconstructed["scientific_model"]["parameters"][0]["domain"] == dom
        envelope = export_envelope(test_pkg)
        imported, imp_cert = import_envelope(envelope)
        assert imp_cert["accepted"] is True
        assert canonical_hash(imported) == canonical_hash(test_pkg)


def test_held_parameter_request_validation_refuses_correlation_cell_and_unknown_targets():
    """Issue #325: a `correlation_cell` target has no PharmPy equivalent and must be refused by
    name, as must unknown parameter IDs, unknown target kinds, and wrong schema versions."""
    root = _root()
    pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())

    with pytest.raises(ValueError, match="correlation_cell"):
        to_pharmpy(
            pkg,
            held_request={
                "schema_version": "mantra.held-parameter-request/v1alpha1",
                "held": [{"kind": "correlation_cell", "block": "IIV", "effects": ["ETA_CL", "ETA_V"]}],
            },
        )

    with pytest.raises(ValueError, match="unsupported held target kind"):
        to_pharmpy(
            pkg,
            held_request={
                "schema_version": "mantra.held-parameter-request/v1alpha1",
                "held": [{"kind": "mystery_target", "id": "CL"}],
            },
        )

    with pytest.raises(ValueError, match="which the package does not declare"):
        to_pharmpy(
            pkg,
            held_request={
                "schema_version": "mantra.held-parameter-request/v1alpha1",
                "held": [{"kind": "parameter", "id": "DOES_NOT_EXIST"}],
            },
        )

    with pytest.raises(ValueError, match="unsupported held-parameter-request schema"):
        to_pharmpy(
            pkg,
            held_request={
                "schema_version": "mantra.held-parameter-request/v99",
                "held": [{"kind": "parameter", "id": "CL"}],
            },
        )


def test_unsupported_component_and_endpoint_constructs_are_refused():
    """Constructs with no lossless PharmPy representation (`output` endpoint predictions,
    component `dose_values`, component `outputs`, non-IV routes on MM/zero-order elimination,
    non-bolus or fractional depots) must be explicitly refused rather than silently dropped."""
    root = _root()
    base = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())

    # 1. Endpoint `output` prediction
    pkg_out = json.loads(json.dumps(base))
    pkg_out["scientific_model"]["endpoints"][0]["prediction"] = {"output": {"id": "CP"}}
    with pytest.raises(ValueError, match="unsupported endpoint prediction"):
        to_pharmpy(pkg_out)

    # 2. Component `dose_values`
    pkg_dv = json.loads(json.dumps(base))
    pkg_dv["scientific_model"]["components"][0]["dose_values"] = {
        "lag": {"source": "literal", "value": 0.5}
    }
    with pytest.raises(ValueError, match="unsupported component dose_values"):
        to_pharmpy(pkg_dv)

    # 3. Component `outputs`
    pkg_outputs = json.loads(json.dumps(base))
    pkg_outputs["scientific_model"]["components"][0]["outputs"] = [{"id": "CP"}]
    with pytest.raises(ValueError, match="unsupported component outputs"):
        to_pharmpy(pkg_outputs)

    # 4. Non-IV route on Michaelis-Menten
    pkg_mm = json.loads(json.dumps(base))
    pkg_mm["scientific_model"]["components"] = [
        {
            "kind": "one_compartment_michaelis_menten",
            "id": "PK",
            "administration": "extravascular_first_order",
            "vmax": "CL_i",
            "km": "Ka_i",
            "volume": "V_i",
        }
    ]
    with pytest.raises(ValueError, match="unsupported administration route"):
        to_pharmpy(pkg_mm)

    # 5. Fractional depot on mammillary_linear
    pkg_frac = json.loads(
        (root / "fixtures" / "mammillary_four_compartment_extravascular.model.json").read_text()
    )
    pkg_frac["scientific_model"]["components"][0]["dosing"]["depots"][0]["dose_fraction"] = 0.5
    with pytest.raises(ValueError, match="unsupported mammillary_linear depot dose_fraction"):
        to_pharmpy(pkg_frac)


def test_central_amount_prediction_round_trips():
    root = _root()
    pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    pkg["scientific_model"]["endpoints"][0]["prediction"] = "central_amount"
    model, cert = to_pharmpy(pkg)
    assert cert["accepted"] is True
    reconstructed, recon_cert = from_pharmpy(_strip_component_and_endpoint_meta(model))
    assert recon_cert["accepted"] is True
    assert reconstructed["scientific_model"]["endpoints"][0]["prediction"] == "central_amount"


def test_transformed_pharmpy_model_evaluates_in_mantra_cli(tmp_path):
    """End-to-end verification that a model modified via `pharmpy.modeling` and translated back via
    `from_pharmpy` compiles and evaluates its `LaplaceContinuous` objective in `mantra`."""
    root = _root()
    binary = root / "target" / "release" / "mantra"
    if not binary.exists():
        binary = root / "target" / "debug" / "mantra"
    if not binary.exists():
        pytest.skip("build the mantra CLI first")

    pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    events = root / "fixtures" / "one_compartment_oral.events.json"

    model, _ = to_pharmpy(pkg)
    # Transform in PharmPy: update CL initial estimate and switch to additive residual error
    transformed = pm.set_initial_estimates(model, {"CL": 5.0})
    transformed = pm.set_additive_error_model(transformed)

    rebuilt_pkg, cert = from_pharmpy(transformed, unit_overrides={"sigma": "mg/L"})
    assert cert["accepted"] is True

    out_model = tmp_path / "transformed.model.json"
    out_model.write_bytes(json.dumps(rebuilt_pkg).encode())

    res = subprocess.run(
        [str(binary), "evaluate-population", str(out_model), str(events)],
        capture_output=True,
        text=True,
        check=True,
    )
    evaluation = json.loads(res.stdout)
    assert math.isfinite(evaluation["objective"])


def test_pharmpy_add_iov_and_remove_iov_modes():
    """Issue #172: `pm.add_iov` across `disjoint`, `joint`, `explicit`, and `same-as-iiv` modes,
    followed by `pm.remove_iov` (partial and full), translates cleanly into MANTRA packages."""
    import pandas as pd

    root = _root()
    oral_pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    base_model, _ = to_pharmpy(oral_pkg)
    dataset = pd.DataFrame(
        {
            "ID": [1, 1, 1, 1, 1, 1],
            "TIME": [0.0, 1.0, 24.0, 25.0, 48.0, 49.0],
            "AMT": [100.0, 0.0, 100.0, 0.0, 100.0, 0.0],
            "DV": [0.0, 2.5, 0.0, 2.4, 0.0, 2.6],
            "OCC": [1, 1, 2, 2, 3, 3],
            "EVID": [1, 0, 1, 0, 1, 0],
            "MDV": [1, 0, 1, 0, 1, 0],
        }
    )
    m_with_ds = base_model.replace(dataset=dataset)

    # 1. disjoint mode on ETA_CL and ETA_V -> zero cross-covariance held via covariance_cell (issues #34, #325)
    m_disjoint = pm.add_iov(m_with_ds, "OCC", ["ETA_CL", "ETA_V"], distribution="disjoint")
    pkg_disjoint, cert_disjoint = from_pharmpy(m_disjoint)
    assert cert_disjoint["accepted"] is True
    iov_block = pkg_disjoint["scientific_model"]["random_effects"][1]
    assert iov_block["effects"] == ["KAPPA_CL", "KAPPA_V"]
    assert "structure" not in iov_block
    assert iov_block["covariance"][0][1] == 0.0
    assert cert_disjoint["held_parameter_request"] == {
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "covariance_cell", "block": "IOV", "effects": ["KAPPA_CL", "KAPPA_V"]}],
    }
    assert cert_disjoint["occasion_binding"]["categories"] == ["1", "2", "3"]

    # Partial remove_iov: remove ETA_IOV_1_1 (KAPPA_CL) while keeping KAPPA_V
    m_partial = pm.remove_iov(m_disjoint, to_remove=["ETA_IOV_1_1"])
    pkg_partial, cert_partial = from_pharmpy(m_partial)
    assert cert_partial["accepted"] is True
    assert len(pkg_partial["scientific_model"]["random_effects"]) == 2
    assert pkg_partial["scientific_model"]["random_effects"][1]["effects"] == ["KAPPA_V"]

    # Full remove_iov: restores the original IIV-only model package!
    m_removed = pm.remove_iov(m_disjoint)
    pkg_removed, cert_removed = from_pharmpy(m_removed)
    assert cert_removed["accepted"] is True
    assert len(pkg_removed["scientific_model"]["random_effects"]) == 1
    assert canonical_hash(pkg_removed) == canonical_hash(oral_pkg)

    # 2. joint mode on ETA_CL and ETA_V -> single dense 2x2 IOV block
    m_joint = pm.add_iov(m_with_ds, "OCC", ["ETA_CL", "ETA_V"], distribution="joint")
    pkg_joint, cert_joint = from_pharmpy(m_joint)
    assert cert_joint["accepted"] is True
    iov_joint = pkg_joint["scientific_model"]["random_effects"][1]
    assert iov_joint["effects"] == ["KAPPA_CL", "KAPPA_V"]
    assert "structure" not in iov_joint
    assert cert_joint["held_parameter_request"] is None
    assert len(iov_joint["covariance"]) == 2 and len(iov_joint["covariance"][0]) == 2

    # 3. explicit mode: [["ETA_CL", "ETA_V"], ["ETA_KA"]]
    m_explicit = pm.add_iov(
        m_with_ds,
        "OCC",
        [["ETA_CL", "ETA_V"], ["ETA_KA"]],
        distribution="explicit",
    )
    pkg_explicit, cert_explicit = from_pharmpy(m_explicit)
    assert cert_explicit["accepted"] is True
    iov_explicit = pkg_explicit["scientific_model"]["random_effects"][1]
    assert iov_explicit["effects"] == ["KAPPA_CL", "KAPPA_V", "KAPPA_KA"]
    assert "structure" not in iov_explicit
    assert cert_explicit["held_parameter_request"] == {
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [
            {"kind": "covariance_cell", "block": "IOV", "effects": ["KAPPA_CL", "KAPPA_KA"]},
            {"kind": "covariance_cell", "block": "IOV", "effects": ["KAPPA_V", "KAPPA_KA"]},
        ],
    }

    # 4. same-as-iiv mode
    m_same_iiv = pm.add_iov(m_with_ds, "OCC", distribution="same-as-iiv")
    pkg_same_iiv, cert_same_iiv = from_pharmpy(m_same_iiv)
    assert cert_same_iiv["accepted"] is True
    iov_same = pkg_same_iiv["scientific_model"]["random_effects"][1]
    assert iov_same["effects"] == ["KAPPA_CL", "KAPPA_V", "KAPPA_KA"]
