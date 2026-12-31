import json

import pytest
from pathlib import Path
import pharmpy.model as pmm

from support import ROOT, adapter_cli
from support import mantra as run_mantra
from mantra_pharmpy import (
    canonical_bytes,
    canonical_hash,
    compare_predictions,
    compute_prediction_fingerprint,
    evaluate_pharmpy_predictions,
    export_envelope,
    from_pharmpy,
    import_envelope,
    to_pharmpy,
)


def test_bounded_package_round_trip_is_accepted():
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    envelope = export_envelope(package)
    rebuilt, certificate = import_envelope(envelope)
    assert rebuilt["scientific_model"] == package["scientific_model"]
    assert certificate["accepted"] is True
    assert envelope["execution_evidence"] == "real_model_object_constructed"
    assert "source_map" in envelope


def test_object_valued_domains_round_trip_through_the_ir():
    from mantra_pharmpy.ir import dump_mantra_ir, load_mantra_ir

    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    parameters[1]["domain"] = {"greater_than": {"lower": 5.0}}
    parameters[2]["domain"] = {"bounded": {"lower": 0.01, "upper": 10.0}}
    rebuilt = dump_mantra_ir(load_mantra_ir(package))
    assert rebuilt["scientific_model"]["parameters"] == parameters


def test_pharmpy_fix_round_trips_as_a_companion_held_parameter_request():
    """Issue #199: a PharmPy `Parameter(fix=True)` has no MANTRA `PopulationParameter` field to
    carry it (holding is a sidecar analysis-request artifact, never part of the model package) --
    it must round-trip as a companion `mantra.held-parameter-request/v1alpha1` document instead of
    being silently dropped."""
    import pharmpy.modeling as pm

    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    model, _ = to_pharmpy(package)
    fixed_model = pm.fix_parameters(model, ["V"])
    assert [p.fix for p in fixed_model.parameters if p.name == "V"] == [True]

    reconstructed, cert = from_pharmpy(fixed_model)
    held_request = cert["held_parameter_request"]
    assert held_request == {
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "parameter", "id": "V"}],
    }
    # The MANTRA package itself stays completely clean -- no `fix` field anywhere.
    for parameter in reconstructed["scientific_model"]["parameters"]:
        assert "fix" not in parameter

    # Round trip back through to_pharmpy with the companion document re-applies the FIX flag --
    # to exactly V, not to any other structural/residual parameter (SIGMA_*_VAR nuisance scale
    # parameters are separately, always fix=True for their own reason, unrelated to this feature).
    rebuilt_model, _ = to_pharmpy(reconstructed, held_request=held_request)
    assert [p.fix for p in rebuilt_model.parameters if p.name == "V"] == [True]
    assert [
        p.fix for p in rebuilt_model.parameters if p.name in ("CL", "Ka", "SIGMA_ADD", "SIGMA_PROP")
    ] == [False, False, False, False]

    # export_envelope/import_envelope carry the companion document too.
    envelope = export_envelope(reconstructed, held_request=held_request)
    assert envelope["held_parameter_request"] == held_request
    _, imported_cert = import_envelope(envelope)
    assert imported_cert["held_parameter_request"] == held_request


def test_no_fixed_parameters_means_no_companion_held_request():
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    model, _ = to_pharmpy(package)
    reconstructed, cert = from_pharmpy(model)
    assert cert["held_parameter_request"] is None
    envelope = export_envelope(reconstructed)
    assert envelope["held_parameter_request"] is None


def test_to_pharmpy_builds_real_model_object():
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    model, cert = to_pharmpy(package)
    assert isinstance(model, pmm.Model)
    assert cert["accepted"] is True
    assert model.name == "oral-one-compartment"
    assert "CL" in [p.name for p in model.parameters]
    assert "V" in [p.name for p in model.parameters]
    assert "Ka" in [p.name for p in model.parameters]
    assert "ETA_CL" in [v.name for v in model.random_variables.iiv.free_symbols]


def test_all_routes_and_mammillary_round_trip_exact_hash():
    root = ROOT
    fixtures = [
        "one_compartment_oral.model.json",
        "mammillary_two_compartment.model.json",
        "mammillary_three_compartment.model.json",
        "mammillary_four_compartment_extravascular.model.json",
        "two_compartment_iv_bolus.model.json",
        "one_compartment_iv_bolus_michaelis_menten.model.json",
    ]

    for f_name in fixtures:
        pkg_path = root / "fixtures" / f_name
        if not pkg_path.exists():
            continue
        pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
        h_orig = canonical_hash(pkg["scientific_model"])

        model, cert = to_pharmpy(pkg)
        assert cert["accepted"] is True
        assert isinstance(model, pmm.Model)

        reconstructed, recon_cert = from_pharmpy(model)
        assert recon_cert["accepted"] is True
        h_recon = canonical_hash(reconstructed["scientific_model"])

        assert h_orig == h_recon, f"Hash mismatch on {f_name}: orig {h_orig} vs recon {h_recon}"


def test_all_residual_error_models():
    root = ROOT
    base_pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))

    for err_kind in ["additive_normal", "proportional_normal", "combined_normal", "log_normal"]:
        pkg = json.loads(json.dumps(base_pkg))
        if err_kind == "additive_normal":
            pkg["scientific_model"]["endpoints"][0]["likelihood"] = {
                "kind": "additive_normal",
                "sigma_add": "SIGMA_ADD",
            }
        elif err_kind == "proportional_normal":
            pkg["scientific_model"]["endpoints"][0]["likelihood"] = {
                "kind": "proportional_normal",
                "sigma_prop": "SIGMA_PROP",
            }
        elif err_kind == "log_normal":
            pkg["scientific_model"]["endpoints"][0]["likelihood"] = {
                "kind": "log_normal",
                "sigma_log": "SIGMA_ADD",
            }

        model, cert = to_pharmpy(pkg)
        assert cert["accepted"] is True
        assert isinstance(model, pmm.Model)

        reconstructed, _ = from_pharmpy(model)
        assert reconstructed["scientific_model"]["endpoints"][0]["likelihood"]["kind"] == err_kind


def test_cross_runtime_prediction_fingerprint_matches_mantra():
    root = ROOT
    pkg_path = root / "fixtures" / "one_compartment_oral.model.json"
    events_path = root / "fixtures" / "one_compartment_oral.events.json"

    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    model, _ = to_pharmpy(pkg)

    # Run MANTRA simulation
    sim_res = run_mantra("simulate", str(pkg_path), str(events_path))
    mantra_sim = json.loads(sim_res.stdout)
    sub1_obs = [r for r in mantra_sim if r["record_state"] == "observed" and r["subject"] == "subject-1"]
    mantra_preds = [r["prediction"] for r in sub1_obs]
    mantra_times = [r["time"] for r in sub1_obs]

    # Evaluate with PharmPy
    pharmpy_preds = evaluate_pharmpy_predictions(model, times=mantra_times, dose=100.0)

    cmp_res = compare_predictions(mantra_preds, pharmpy_preds, atol=1e-10)
    assert cmp_res["passed"] is True, f"Prediction mismatch: max diff {cmp_res['max_abs_diff']}"
    assert cmp_res["max_abs_diff"] < 1e-12

    # Deterministic fingerprint test
    fp = compute_prediction_fingerprint(model, times=mantra_times, dose=100.0)
    assert "fingerprint" in fp
    assert len(fp["predictions"]) == len(mantra_times)


def test_unsupported_route_stops_translation():
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    package["scientific_model"]["components"][0]["administration"] = "two_compartment_magic"
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported" in str(error)
    else:
        raise AssertionError("unsupported translation was silently accepted")


def test_library_distribution_likelihood_stops_translation():
    """Issue #82: a Stan-named `distribution` likelihood has no PharmPy equivalent, so translation
    must stop with an explicit unsupported error rather than emit a lossy Gaussian model."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    residual = next(p["id"] for p in parameters if p["role"] == "residual")
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "distribution",
        "family": "gamma_mean",
        "parameters": {
            "mu": {"prediction": {}},
            "alpha": {"residual": {"id": residual}},
        },
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: distribution" in str(error)
    else:
        raise AssertionError("a distribution likelihood was silently translated")


def test_mixed_likelihood_stops_translation():
    """Issue #82, stage 5: a `mixed_likelihood` (inflation, hurdle, CUB) has no PharmPy equivalent, so
    translation must stop with an explicit unsupported error rather than emit a Gaussian model."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    residual = next(p["id"] for p in parameters if p["role"] == "residual")
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "mixed_likelihood",
        "components": [
            {"kind": "distribution", "family": "poisson", "parameters": {"lambda": {"prediction": {}}}},
            {"kind": "point_mass", "value": 0.0, "weight": {"residual": {"id": residual}}},
        ],
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: mixed_likelihood" in str(error)
    else:
        raise AssertionError("a mixed_likelihood was silently translated")


def test_observed_lag_likelihood_stops_translation():
    """Issue #82, stage 6: an `observed_lag_likelihood` (a Markov chain on the previous observation)
    has no PharmPy equivalent, so translation must stop with an explicit unsupported error rather
    than emit a model that ignores the lag."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    branch = {"kind": "distribution", "family": "bernoulli", "parameters": {"theta": {"prediction": {"link": "logit"}}}}
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "observed_lag_likelihood",
        "initial": branch,
        "transitions": [{"from": 0.0, "to": branch}, {"from": 1.0, "to": branch}],
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: observed_lag_likelihood" in str(error)
    else:
        raise AssertionError("an observed_lag_likelihood was silently translated")


def test_hidden_markov_likelihood_stops_translation():
    """Issue #82, stage 7: a `hidden_markov_likelihood` (a latent Markov chain scored by the forward
    algorithm) has no PharmPy equivalent, so translation must stop with an explicit unsupported
    error rather than emit a model with a single fixed observation distribution."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    emission = {"kind": "distribution", "family": "poisson", "parameters": {"lambda": {"prediction": {"link": "identity"}}}}
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "hidden_markov_likelihood",
        "states": [{"id": "a", "emission": emission}, {"id": "b", "emission": emission}],
        "initial": [{"state": "a"}, {"state": "b", "logit": {"constant": {"value": 0.0}}}],
        "transitions": [
            {"from": "a", "to": [{"state": "a"}, {"state": "b", "logit": {"constant": {"value": 0.0}}}]},
            {"from": "b", "to": [{"state": "a", "logit": {"constant": {"value": 0.0}}}, {"state": "b"}]},
        ],
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: hidden_markov_likelihood" in str(error)
    else:
        raise AssertionError("a hidden_markov_likelihood was silently translated")


def test_power_normal_stops_translation():
    """Issue #188: `power_normal` has no PharmPy equivalent construct, so translation must stop
    with an explicit unsupported error rather than silently falling back to a Gaussian model."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    residual = next(p["id"] for p in parameters if p["role"] == "residual")
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "power_normal",
        "sigma_prop": residual,
        "power": residual,
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: power_normal" in str(error)
    else:
        raise AssertionError("a power_normal likelihood was silently translated")


def test_combined_sd_normal_stops_translation():
    """Issue #188: `combined_sd_normal` (the SD-additive combined error) has no PharmPy
    equivalent construct, so translation must stop with an explicit unsupported error rather
    than silently falling back to `combined_normal`'s variance-additive formula."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    residual = next(p["id"] for p in parameters if p["role"] == "residual")
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "combined_sd_normal",
        "sigma_add": residual,
        "sigma_prop": residual,
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: combined_sd_normal" in str(error)
    else:
        raise AssertionError("a combined_sd_normal likelihood was silently translated")


def test_transform_both_sides_stops_translation():
    """Issue #188: `transform_both_sides` (dTBS) has no PharmPy equivalent construct, so
    translation must stop with an explicit unsupported error rather than silently falling back
    to a Gaussian model on the untransformed scale."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    residual = next(p["id"] for p in parameters if p["role"] == "residual")
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "transform_both_sides",
        "transform": {"kind": "box_cox", "lambda": residual},
        "error": {"kind": "additive_normal", "sigma_add": residual},
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: transform_both_sides" in str(error)
    else:
        raise AssertionError("a transform_both_sides likelihood was silently translated")


def test_sample_size_scaled_stops_translation():
    """Issue #188: `sample_size_scaled` (MBMA sample-size scaling) has no PharmPy equivalent
    construct, so translation must stop with an explicit unsupported error rather than silently
    falling back to the unscaled error model."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    residual = next(p["id"] for p in parameters if p["role"] == "residual")
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "sample_size_scaled",
        "n": {"kind": "event", "statistic": "n"},
        "error": {"kind": "additive_normal", "sigma_add": residual},
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: sample_size_scaled" in str(error)
    else:
        raise AssertionError("a sample_size_scaled likelihood was silently translated")


def test_aggregate_likelihood_stops_translation():
    """Issue #206: an `aggregate_likelihood` scores several reported quantities of one summary
    record jointly. PharmPy has no equivalent construct -- and silently translating only the term
    that scores the record's value would drop the rest of the joint density -- so translation must
    stop with an explicit unsupported error."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    residual = next(p["id"] for p in parameters if p["role"] == "residual")
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "aggregate_likelihood",
        "terms": [
            {
                "id": "mean",
                "observation": {"kind": "value"},
                "likelihood": {"kind": "additive_normal", "sigma_add": residual},
            }
        ],
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: aggregate_likelihood" in str(error)
    else:
        raise AssertionError("an aggregate_likelihood was silently translated")


def test_mbma_truncated_summary_stops_translation():
    """Issue #206: `mbma_truncated_summary` scores a reported mean against truncated moments
    jointly with the censored count. PharmPy has no equivalent, and translating it as the
    underlying error model would drop both the truncation and the count factor."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    residual = next(p["id"] for p in parameters if p["role"] == "residual")
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "mbma_truncated_summary",
        "error": {"kind": "additive_normal", "sigma_add": residual},
        "sample_size": "n",
        "censoring": {"count": "n_censored", "threshold": "lloq"},
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: mbma_truncated_summary" in str(error)
    else:
        raise AssertionError("an mbma_truncated_summary was silently translated")


def test_mbma_order_statistic_summary_stops_translation():
    """Issue #206: `mbma_order_statistic_summary` scores a reported median and IQR through their
    joint order-statistic density. PharmPy has no equivalent, and translating it as the underlying
    error model would silently turn order statistics back into individual observations."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    parameters = package["scientific_model"]["parameters"]
    residual = next(p["id"] for p in parameters if p["role"] == "residual")
    package["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "mbma_order_statistic_summary",
        "error": {"kind": "additive_normal", "sigma_add": residual},
        "sample_size": "n",
        "quantiles": [
            {"probability": 0.25, "statistic": "q1"},
            {"probability": 0.5},
            {"probability": 0.75, "statistic": "q3"},
        ],
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported likelihood kind: mbma_order_statistic_summary" in str(error)
    else:
        raise AssertionError("an mbma_order_statistic_summary was silently translated")


def test_occasion_level_block_without_categories_or_malformed_rule_stops_export():
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    bad_pkg = json.loads(json.dumps(package))
    bad_pkg["scientific_model"]["random_effects"].append(
        {
            "id": "IOV",
            "effects": ["KAPPA_CL"],
            "covariance": [[0.05]],
            "level": {"occasion": {"trigger": {"series_change": {"series": "period"}}}},
        }
    )
    with pytest.raises(ValueError, match="missing a valid 'trigger'"):
        to_pharmpy(bad_pkg)

    # Valid OccasionRule on series_change, but no category levels supplied via events/data_binding/occasion_levels
    unpaired_pkg = json.loads(json.dumps(package))
    unpaired_pkg["scientific_model"]["random_effects"].append(
        {
            "id": "IOV",
            "effects": ["KAPPA_CL"],
            "covariance": [[0.05]],
            "level": {
                "occasion": {
                    "trigger": {"kind": "series_change", "series": "period"},
                    "sharing": {
                        "mode": "pooled_by_key",
                        "key": {"source": "series_value", "series": "period"},
                    },
                    "before_first_boundary": "reject",
                }
            },
        }
    )
    with pytest.raises(ValueError, match="requires at least 2 occasion category levels"):
        to_pharmpy(unpaired_pkg)

    # Period-level and Group-level blocks are always refused
    for tier_level, match_str in (
        (
            {
                "period": {
                    "trigger": {"kind": "series_change", "series": "subperiod"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "reject",
                }
            },
            "period-level",
        ),
        ({"group": {"covariate": "SITE"}}, "group-level"),
    ):
        tier_pkg = json.loads(json.dumps(package))
        tier_pkg["scientific_model"]["random_effects"].append(
            {
                "id": "NESTED",
                "effects": ["ZETA_CL"],
                "covariance": [[0.02]],
                "level": tier_level,
            }
        )
        with pytest.raises(ValueError, match=match_str):
            to_pharmpy(tier_pkg)


def test_initial_state_stops_export():
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_iv_initial_state.model.json").read_text(encoding="utf-8"))
    try:
        to_pharmpy(package)
    except ValueError as error:
        assert "unsupported component initial_state" in str(error)
    else:
        raise AssertionError("declared initial amounts were silently dropped on export")


def test_pharmpy_iov_imports_and_non_same_iov_stops_import():
    import pandas as pd
    import pharmpy.modeling as modeling
    import sympy
    from pharmpy.model import NormalDistribution, Parameter, Parameters, RandomVariables

    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    model, _ = to_pharmpy(package)
    dataset = pd.DataFrame(
        {
            "ID": [1, 1, 1, 1],
            "TIME": [0.0, 1.0, 12.0, 13.0],
            "AMT": [100.0, 0.0, 100.0, 0.0],
            "DV": [0.0, 1.0, 0.0, 1.2],
            "OCC": [1, 1, 2, 2],
            "EVID": [1, 0, 1, 0],
            "MDV": [1, 0, 1, 0],
        }
    )
    iov_model = modeling.add_iov(model.replace(dataset=dataset), "OCC", ["ETA_CL"])
    assert iov_model.random_variables.iov.names
    reconstructed, cert = from_pharmpy(iov_model)
    assert cert["accepted"] is True
    assert "occasion_binding" in cert
    assert cert["occasion_binding"]["column"] == "OCC"
    assert cert["occasion_binding"]["categories"] == ["1", "2"]
    iov_blocks = [
        b
        for b in reconstructed["scientific_model"]["random_effects"]
        if b.get("level") is not None
    ]
    assert len(iov_blocks) == 1
    assert iov_blocks[0]["effects"] == ["IOV_1"]
    assert iov_blocks[0]["level"] == {
        "occasion": {
            "trigger": {"kind": "series_change", "series": "occ"},
            "sharing": {
                "mode": "pooled_by_key",
                "key": {"source": "series_value", "series": "occ"},
            },
            "before_first_boundary": "reject",
        }
    }

    # Breaking the SAME variance invariant (different variance parameters per occasion slice)
    # must be refused with "unsupported inter-occasion variability".
    non_same_params = list(iov_model.parameters) + [
        Parameter("OMEGA_IOV_1_OCC2", 0.02, lower=0.0)
    ]
    non_same_rvs = [
         (
            NormalDistribution.create(
                dist.names[0], "iov", 0, sympy.Symbol("OMEGA_IOV_1_OCC2")
            )
            if dist.names == ("ETA_IOV_1_2",)
            else dist
        )
        for dist in iov_model.random_variables
    ]
    broken_model = iov_model.replace(
        parameters=Parameters.create(non_same_params),
        random_variables=RandomVariables.create(non_same_rvs),
    )
    with pytest.raises(ValueError, match="unsupported inter-occasion variability"):
        from_pharmpy(broken_model)


def test_unsupported_expression_stops_translation():
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    package["scientific_model"]["individual_parameters"][0]["expression"] = {
        "op": "black_box_magic",
        "value": 4.0,
    }
    try:
        to_pharmpy(package)
    except ValueError as error:
        assert "unsupported" in str(error)
    else:
        raise AssertionError("unsupported expression was silently accepted")


def test_linear_algebra_node_is_an_explicit_unsupported_in_the_adapter():
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    one = {"op": "constant", "value": 1.0}
    package["scientific_model"]["individual_parameters"][0]["expression"] = {
        "op": "linear_algebra",
        "function": "det",
        "n": 1,
        "matrix": [one],
    }
    with pytest.raises(ValueError, match="unsupported MANTRA expression operator: linear_algebra"):
        to_pharmpy(package)


def test_a_network_is_refused_by_name_in_the_adapter():
    # Issue #56: a declared network and a call of one are refused by name, never dropped.
    root = ROOT
    package = json.loads((root / "fixtures" / "neural_covariate.model.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="unsupported scientific-model field.*networks"):
        to_pharmpy(package)
    del package["scientific_model"]["networks"]
    with pytest.raises(ValueError, match="unsupported MANTRA expression operator: network"):
        to_pharmpy(package)


def test_rfc8785_shared_golden_vector():
    root = ROOT
    vector = json.loads((root / "fixtures" / "canonical-json.golden.json").read_text(encoding="utf-8"))
    assert canonical_bytes(vector["input"]).decode() == vector["canonical"]
    assert canonical_hash(vector["input"]) == vector["sha256"]


def test_cli_commands_and_fingerprint(tmp_path):
    root = ROOT
    model_path = root / "fixtures" / "one_compartment_oral.model.json"
    env_path = tmp_path / "envelope.json"
    rebuilt_path = tmp_path / "rebuilt.model.json"
    cert_path = tmp_path / "cert.json"

    # 1. export-envelope
    res = adapter_cli("export-envelope", str(model_path), str(env_path))
    assert env_path.exists()
    env_data = json.loads(env_path.read_text(encoding="utf-8"))
    assert env_data["execution_evidence"] == "real_model_object_constructed"

    # 2. import-envelope
    res = adapter_cli("import-envelope", str(env_path), str(rebuilt_path), str(cert_path))
    assert rebuilt_path.exists()
    assert cert_path.exists()
    cert_data = json.loads(cert_path.read_text(encoding="utf-8"))
    assert cert_data["accepted"] is True

    # 3. fingerprint
    res = adapter_cli("fingerprint", str(model_path), "--times", "0.5", "1.0", "2.0")
    fp_data = json.loads(res.stdout)
    assert "fingerprint" in fp_data
    assert len(fp_data["predictions"]) == 3


# ---------------------------------------------------------------------------------------------
# Issue #46: several continuous endpoints on one structural component.
# ---------------------------------------------------------------------------------------------


def _two_assay_package():
    """The oral one-compartment fixture observed by two assays of one analyte."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    package["scientific_model"]["endpoints"] = [
        {
            "id": "ASSAY_A",
            "component": "PK",
            "prediction": "central_concentration",
            "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        },
        {
            "id": "ASSAY_B",
            "component": "PK",
            "prediction": "central_concentration",
            "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"},
        },
    ]
    return package


def _parent_metabolite_package():
    """A `generic_ode` parent -> metabolite chain; each endpoint reads its own compartment."""
    state = lambda name: {"op": "state", "id": name}  # noqa: E731
    individual = lambda name: {"op": "individual", "id": name}  # noqa: E731
    parameter = lambda id, value, role: {  # noqa: E731
        "id": id, "value": value, "unit": {"symbol": "1"}, "domain": "positive" if role == "structural" else "nonnegative", "role": role,
    }
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "parent-metabolite",
            "parameters": [
                parameter("K12", 0.35, "structural"),
                parameter("KE", 0.25, "structural"),
                parameter("KM", 0.12, "structural"),
                parameter("SIGMA_ADD", 0.6, "residual"),
                parameter("SIGMA_MET", 0.15, "residual"),
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "k12", "unit": {"symbol": "1"}, "expression": {"op": "fixed", "id": "K12"}},
                {"id": "ke", "unit": {"symbol": "1"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}},
                {"id": "km", "unit": {"symbol": "1"}, "expression": {"op": "fixed", "id": "KM"}},
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Parent", "Metabolite"],
                "derivatives": [
                    {"op": "multiply", "args": [
                        {"op": "subtract", "left": {"op": "constant", "value": 0.0},
                         "right": {"op": "add", "args": [individual("k12"), individual("ke")]}},
                        state("Parent")]},
                    {"op": "subtract",
                     "left": {"op": "multiply", "args": [individual("k12"), state("Parent")]},
                     "right": {"op": "multiply", "args": [individual("km"), state("Metabolite")]}},
                ],
                "dosing": {"mode": "direct", "dose_compartment": "Parent"},
            }],
            "endpoints": [
                {"id": "DV_Parent", "component": "PK",
                 "prediction": {"compartment": {"id": "Parent"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}},
                {"id": "DV_Metabolite", "component": "PK",
                 "prediction": {"compartment": {"id": "Metabolite"}},
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_MET"}},
            ],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def test_two_endpoints_export_one_dependent_variable_each_and_round_trip_exactly():
    for package in (_two_assay_package(), _parent_metabolite_package()):
        model, certificate = to_pharmpy(package)
        assert certificate["accepted"] is True
        assert {str(k): v for k, v in model.dependent_variables.items()} == {"Y": 1, "Y_2": 2}
        assert "DVID" in [column.name for column in model.datainfo]
        constructs = {entry["construct"]: entry["class"] for entry in certificate["entries"]}
        first, second = (e["id"] for e in package["scientific_model"]["endpoints"])
        assert constructs["endpoints.dvid"] == "exact"
        assert any(c.startswith(f"endpoint.{first}.residual.") for c in constructs)
        assert any(c.startswith(f"endpoint.{second}.residual.") for c in constructs)
        # Each dependent variable references only its own endpoint's residual parameter.
        assignments = {str(s.symbol): s for s in model.statements if hasattr(s, "symbol")}
        sigmas = {
            0: {e for e in ("SIGMA_ADD",)},
            1: {"SIGMA_PROP", "SIGMA_MET"},
        }
        y_free = {name: {str(f) for f in assignments[name].expression.free_symbols} for name in ("Y", "Y_2")}
        assert y_free["Y"] & sigmas[0] and not (y_free["Y"] & sigmas[1])
        assert y_free["Y_2"] & sigmas[1] and not (y_free["Y_2"] & sigmas[0])

        # Reconstruction is asserted directly: `export_envelope` falls back to the source package
        # on a hash mismatch, which would mask a wrong multi-endpoint reconstruction.
        reconstructed, reconstruction_certificate = from_pharmpy(model)
        assert canonical_hash(reconstructed["scientific_model"]) == canonical_hash(
            package["scientific_model"]
        )
        verified = [
            e for e in reconstruction_certificate["entries"] if e["construct"].endswith(".dvid")
        ]
        assert [e["class"] for e in verified] == ["exact", "exact"]

        envelope = export_envelope(package)
        rebuilt, imported = import_envelope(envelope)
        assert rebuilt["scientific_model"] == package["scientific_model"]
        assert imported["accepted"] is True


def test_single_endpoint_export_is_unchanged_by_multi_endpoint_support():
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    model, certificate = to_pharmpy(package)
    assert {str(k): v for k, v in model.dependent_variables.items()} == {"Y": 1}
    assert "DVID" not in [column.name for column in model.datainfo]
    assert not any(e["construct"].startswith("endpoint.") for e in certificate["entries"])
    assert "endpoints.dvid" not in {e["construct"] for e in certificate["entries"]}


def test_multi_dv_pharmpy_model_is_never_read_as_one_endpoint():
    model, _ = to_pharmpy(_two_assay_package())
    # Without the MANTRA metadata a two-DV model still has two endpoints, each with its own DVID.
    bare = model.replace(description="")
    unit_overrides = {p.name: "1" for p in model.parameters}
    package, certificate = from_pharmpy(bare, unit_overrides=unit_overrides)
    assert [e["id"] for e in package["scientific_model"]["endpoints"]] == ["DV", "DV_2"]
    assert certificate["endpoint_binding"] == [
        {"symbol": "Y", "dvid": 1, "endpoint": "DV"},
        {"symbol": "Y_2", "dvid": 2, "endpoint": "DV_2"},
    ]

    # Metadata that disagrees with the statements is not used: swap the two endpoints' residual laws
    # in the metadata. The live model object still says which residual belongs to which DVID.
    prefix = "MANTRA-METADATA:"
    meta = json.loads(model.description[len(prefix):])
    meta["endpoints"][0]["likelihood"], meta["endpoints"][1]["likelihood"] = (
        meta["endpoints"][1]["likelihood"],
        meta["endpoints"][0]["likelihood"],
    )
    tampered = model.replace(description=prefix + json.dumps(meta))
    package, certificate = from_pharmpy(tampered)
    assert canonical_hash(package) == canonical_hash(_two_assay_package())
    assert "endpoint.ASSAY_A.metadata" in {e["construct"] for e in certificate["entries"]}

    # An endpoint missing from the metadata is still an endpoint.
    meta = json.loads(model.description[len(prefix):])
    meta["endpoints"] = meta["endpoints"][:1]
    package, _ = from_pharmpy(model.replace(description=prefix + json.dumps(meta)))
    assert [e["id"] for e in package["scientific_model"]["endpoints"]] == ["ASSAY_A", "DV_2"]


def test_generic_ode_dosing_other_than_direct_is_an_explicit_unsupported():
    import pytest

    for dosing in (
        {"mode": "transit", "target_compartment": "Parent", "rate": "k12", "n": {"fixed": 3.0}, "bioavailability": "km"},
        None,
    ):
        package = _parent_metabolite_package()
        component = package["scientific_model"]["components"][0]
        if dosing is None:
            del component["dosing"]
        else:
            component["dosing"] = dosing
        with pytest.raises(ValueError, match="unsupported generic_ode dosing"):
            to_pharmpy(package)


def test_two_endpoint_predictions_match_mantra_per_endpoint(tmp_path):
    package = _parent_metabolite_package()
    package_path = tmp_path / "chain.model.json"
    package_path.write_bytes(json.dumps(package).encode())
    times = [0.5, 1.0, 2.0, 4.0, 8.0]
    records = [
        {"subject": "s1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
         "administration": "iv", "amount": 100.0}
    ]
    row = 1
    for time in times:
        for endpoint in ("DV_Parent", "DV_Metabolite"):
            records.append(
                {"subject": "s1", "time": time, "order": None, "source_row": row,
                 "endpoint": endpoint, "kind": "observation", "value": 1.0}
            )
            row += 1
    events_path = tmp_path / "chain.events.json"
    events_path.write_bytes(json.dumps({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg"},
        "records": records,
    }).encode())
    simulated = run_mantra("simulate", str(package_path), str(events_path))
    rows = [r for r in json.loads(simulated.stdout) if r["record_state"] == "observed"]
    model, _ = to_pharmpy(package)
    for dvid, endpoint in ((1, "DV_Parent"), (2, "DV_Metabolite")):
        mantra = [r["prediction"] for r in rows if r["endpoint"] == endpoint]
        pharmpy = evaluate_pharmpy_predictions(model, times=times, dose=100.0, dvid=dvid)
        # MANTRA integrates `generic_ode` with a BDF solver at ~1e-6 tolerance; PharmPy's side is
        # Radau at 1e-12, so the cross-runtime bound is the solver's, not the endpoints'.
        comparison = compare_predictions(mantra, pharmpy, atol=1e-8, rtol=1e-5)
        assert comparison["passed"] is True, (endpoint, comparison)
    # PharmPy's per-DVID predictions are anchored to the hand-derived closed forms
    # A(t) = D e^{-a t} and M(t) = D k12 / (a - km) (e^{-km t} - e^{-a t}), a = k12 + ke, eta = 0.
    import math

    a = 0.35 + 0.25
    for dvid, closed in (
        (1, lambda t: 100.0 * math.exp(-a * t)),
        (2, lambda t: 100.0 * 0.35 / (a - 0.12) * (math.exp(-0.12 * t) - math.exp(-a * t))),
    ):
        predictions = evaluate_pharmpy_predictions(model, times=times, dose=100.0, dvid=dvid)
        for time, value in zip(times, predictions):
            assert abs(value - closed(time)) < 1e-8, (dvid, time, value, closed(time))
    # The two endpoints genuinely differ, so a fingerprint that read one compartment would fail.
    parent = evaluate_pharmpy_predictions(model, times=times, dose=100.0, dvid=1)
    metabolite = evaluate_pharmpy_predictions(model, times=times, dose=100.0, dvid=2)
    assert max(abs(a - b) for a, b in zip(parent, metabolite)) > 1.0
    fingerprints = {
        dvid: compute_prediction_fingerprint(model, times=times, dose=100.0, dvid=dvid)["fingerprint"]
        for dvid in (1, 2)
    }
    assert fingerprints[1] != fingerprints[2]


def _leaf_package():
    """The oral fixture with a dense IIV block whose `CL_i`/`V_i` read covariance cells and a
    residual parameter (issue #97)."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    model = package["scientific_model"]
    block = model["random_effects"][0]
    block["covariance"] = [[0.055, 0.01, 0.0], [0.01, 0.028, 0.0], [0.0, 0.0, 0.075]]
    cell = lambda row, col, form: {  # noqa: E731
        "op": "omega", "block": block["id"], "row": row, "col": col, "form": form}
    extra = {
        "CL_i": {"op": "exp", "arg": {"op": "multiply", "args": [
            {"op": "constant", "value": -0.5}, cell("ETA_CL", "ETA_CL", "variance")]}},
        "V_i": {"op": "multiply", "args": [
            {"op": "exp", "arg": {"op": "multiply", "args": [
                {"op": "constant", "value": 0.4}, cell("ETA_CL", "ETA_V", "sd")]}},
            {"op": "exp", "arg": {"op": "multiply", "args": [
                {"op": "constant", "value": 0.2}, cell("ETA_V", "ETA_CL", "variance")]}},
            {"op": "exp", "arg": {"op": "multiply", "args": [
                {"op": "constant", "value": 0.3}, cell("ETA_V", "ETA_V", "sd")]}},
            {"op": "exp", "arg": {"op": "multiply", "args": [
                {"op": "constant", "value": 0.1},
                {"op": "sigma", "id": "SIGMA_PROP", "form": "variance"}]}}]},
    }
    for parameter in model["individual_parameters"]:
        if parameter["id"] in extra:
            parameter["expression"] = {
                "op": "multiply", "args": [parameter["expression"], extra[parameter["id"]]]}
    return package, block["id"]


def test_omega_and_sigma_leaves_export_as_covariance_and_residual_parameters():
    """Issue #97: an `omega` leaf is the PharmPy covariance parameter of its cell (variance), or
    its exact algebraic function (SD, correlation); a `sigma` leaf is the residual parameter
    (squared for the variance form). Nothing is dropped or turned into an unresolved symbol."""
    import sympy

    package, _ = _leaf_package()
    model, certificate = to_pharmpy(package)
    statements = {
        s.symbol.name: s.expression._sympy_()
        for s in model.statements
        if hasattr(s, "symbol") and s.symbol.name in ("CL_i", "V_i")
    }
    cl = statements["CL_i"]
    v = statements["V_i"]
    names = {str(symbol) for symbol in cl.free_symbols | v.free_symbols}
    assert {"OMEGA_ETA_CL", "OMEGA_ETA_V", "OMEGA_ETA_CL_ETA_V", "SIGMA_PROP"} <= names
    omega_cl, omega_v, omega_cv, sigma_prop = sympy.symbols(
        "OMEGA_ETA_CL OMEGA_ETA_V OMEGA_ETA_CL_ETA_V SIGMA_PROP"
    )
    eta_cl, eta_v = sympy.symbols("ETA_CL ETA_V")
    # The V_i extras: corr(CL, V) * 0.4, covariance * 0.2, sd(V) * 0.3, sigma^2 * 0.1.
    exponent = (
        0.4 * omega_cv / sympy.sqrt(omega_cl * omega_v)
        + 0.2 * omega_cv
        + 0.3 * sympy.sqrt(omega_v)
        + 0.1 * sigma_prop**2
    )
    extras = sympy.exp(exponent)
    base_v = sympy.Symbol("V") * sympy.exp(eta_v)
    assert sympy.simplify(v - base_v * extras) == 0
    assert sympy.simplify(cl / (sympy.Symbol("CL") * sympy.exp(eta_cl)) - sympy.exp(-0.5 * omega_cl)) == 0


def test_omega_and_sigma_reads_round_trip_as_leaves_not_unresolved_fixed_symbols():
    """Importing a PharmPy statement that reads a covariance parameter or a residual parameter must
    give back an `omega`/`sigma` leaf: as a plain `fixed` read it would compile, and every
    derivative would treat it as a constant (issue #97)."""
    import sympy
    from mantra_pharmpy.expr import mantra_ast_to_sympy

    package, block_id = _leaf_package()
    model, _ = to_pharmpy(package)
    rebuilt, _ = from_pharmpy(model)
    scientific = rebuilt["scientific_model"]

    def leaves(node, found):
        if isinstance(node, dict):
            if node.get("op") in ("omega", "sigma"):
                found.append(node)
            if node.get("op") == "fixed":
                assert not node["id"].startswith("OMEGA_"), node
            for value in node.values():
                leaves(value, found)
        elif isinstance(node, list):
            for value in node:
                leaves(value, found)
        return found

    found = leaves(scientific["individual_parameters"], [])
    assert {(n["op"], n.get("form")) for n in found} == {("omega", "variance"), ("sigma", "scale")}
    cells = {frozenset((n["row"], n["col"])) for n in found if n["op"] == "omega"}
    assert cells == {frozenset(("ETA_CL",)), frozenset(("ETA_V",)), frozenset(("ETA_CL", "ETA_V"))}
    # The rebuilt package still names the block its leaves read.
    assert {n["block"] for n in found if n["op"] == "omega"} == {block_id}
    assert scientific["random_effects"][0]["id"] == block_id

    # Same model, read back: every individual parameter is the same function of the covariance
    # parameters and the residual parameter as the one exported.
    names = {
        (block_id, a, b): (
            f"OMEGA_{a}" if a == b else f"OMEGA_{min(a, b, key=['ETA_CL', 'ETA_V', 'ETA_KA'].index)}_"
            f"{max(a, b, key=['ETA_CL', 'ETA_V', 'ETA_KA'].index)}"
        )
        for a in ("ETA_CL", "ETA_V", "ETA_KA")
        for b in ("ETA_CL", "ETA_V", "ETA_KA")
    }
    for original, imported in zip(
        package["scientific_model"]["individual_parameters"], scientific["individual_parameters"]
    ):
        assert original["id"] == imported["id"]
        difference = sympy.simplify(
            mantra_ast_to_sympy(original["expression"], names)
            - mantra_ast_to_sympy(imported["expression"], names)
        )
        assert difference == 0, (original["id"], difference)


def test_rebuilt_leaf_package_evaluates_to_the_same_objective_in_mantra(tmp_path):
    """The imported package is a valid MANTRA model whose Laplace objective equals the original's:
    the leaves survive the PharmPy round trip with their meaning, not just their shape."""
    root = ROOT
    package, _ = _leaf_package()
    model, _ = to_pharmpy(package)
    rebuilt, _ = from_pharmpy(model)
    events = root / "fixtures" / "one_compartment_oral.events.json"

    def objective(pkg, name):
        path = tmp_path / f"{name}.model.json"
        path.write_bytes(json.dumps(pkg).encode())
        out = run_mantra("evaluate-population", str(path), str(events))
        return json.loads(out.stdout)["objective"]

    original = objective(package, "original")
    assert abs(objective(rebuilt, "rebuilt") - original) < 1e-9 * max(1.0, abs(original))


def test_dose_route_set_stops_export_instead_of_defaulting_to_iv_bolus():
    """Issue #259: a `routes` model has no `administration`; the exporter used to read a missing
    one as `iv_bolus` and silently export the wrong dose type. It must stop, and say why."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_multi_route.model.json").read_text(encoding="utf-8"))
    try:
        to_pharmpy(package)
    except ValueError as error:
        assert "unsupported dose-route set" in str(error)
    else:
        raise AssertionError("a dose-route set was silently exported as a single route")
    # A one-compartment component with neither field is also refused, never assumed IV.
    del package["scientific_model"]["components"][0]["routes"]
    try:
        to_pharmpy(package)
    except ValueError as error:
        assert "refusing to assume iv_bolus" in str(error)
    else:
        raise AssertionError("a missing administration was silently read as iv_bolus")


def test_dose_route_sets_of_every_kernel_stop_export():
    """Issue #259: a mammillary, generic_ode or matrix_exponential route set has no PharmPy
    translation; none may be exported as a single route."""
    root = ROOT
    for fixture, needle in [
        ("mammillary_multi_route_depot.model.json", "unsupported mammillary_linear dosing mode: routes"),
        ("mammillary_multi_route_absorption.model.json", "unsupported mammillary_linear dosing mode: routes"),
        ("generic_ode_multi_route.model.json", "unsupported generic_ode dosing"),
        ("generic_ode_multi_route_transit.model.json", "unsupported generic_ode dosing"),
    ]:
        package = json.loads((root / "fixtures" / fixture).read_text(encoding="utf-8"))
        try:
            to_pharmpy(package)
        except ValueError as error:
            assert needle in str(error), (fixture, str(error))
        else:
            raise AssertionError(f"{fixture}: a dose-route set was silently exported")


def test_complex_administration_and_depot_release_stop_export():
    """Issue #171: a complex administration and a depot release have no PharmPy translation; an
    unknown dosing mode or depot field is refused, never exported as an undosed central."""
    root = ROOT
    complex_package = json.loads(
        (root / "fixtures" / "mammillary_complex_transit_late_depot.model.json").read_text(encoding="utf-8")
    )
    released = json.loads(
        (root / "fixtures" / "mammillary_multi_depot_absorption.model.json").read_text(encoding="utf-8")
    )
    released["scientific_model"]["components"][0]["dosing"]["depots"][0]["release"] = {
        "duration": {"source": "literal", "value": 2.0}
    }
    unknown = json.loads(
        (root / "fixtures" / "mammillary_multi_depot_absorption.model.json").read_text(encoding="utf-8")
    )
    unknown["scientific_model"]["components"][0]["dosing"] = {"mode": "someday"}
    for package, needle in [
        (complex_package, "unsupported mammillary_linear dosing mode: complex"),
        (released, "unsupported mammillary_linear depot field: release"),
        (unknown, "unsupported mammillary_linear dosing mode: someday"),
    ]:
        try:
            to_pharmpy(package)
        except ValueError as error:
            assert needle in str(error), str(error)
        else:
            raise AssertionError(f"{needle}: silently exported")


def _factor_declared(package, lower, keep_matrix=False):
    """`package` with its first random-effect block declared by the Cholesky factor `lower`."""
    package = json.loads(json.dumps(package))
    block = package["scientific_model"]["random_effects"][0]
    n = len(lower)
    if keep_matrix:
        block["covariance"] = [
            [sum(lower[i][k] * lower[j][k] for k in range(n)) for j in range(n)] for i in range(n)
        ]
    else:
        del block["covariance"]
    block["covariance_cholesky"] = lower
    return package


def test_factor_declared_covariance_round_trips_through_the_ir_as_declared():
    """Issue #278: a block declared by its Cholesky factor, alone or beside its matrix, is written
    back as it was read. Read as a matrix only, a factor-only block was an empty covariance."""
    from mantra_pharmpy.ir import dump_mantra_ir, load_mantra_ir

    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    n = len(package["scientific_model"]["random_effects"][0]["effects"])
    lower = [[0.3 if i == j else (0.05 if j < i else 0.0) for j in range(n)] for i in range(n)]
    for keep_matrix in (False, True):
        declared = _factor_declared(package, lower, keep_matrix)
        ir = load_mantra_ir(declared)
        # The IR's covariance is the factor's product either way.
        assert ir.random_effects[0].covariance[n - 1][n - 1] == pytest.approx(
            sum(value * value for value in lower[n - 1])
        )
        rebuilt = dump_mantra_ir(ir)
        assert rebuilt["scientific_model"]["random_effects"] == declared["scientific_model"]["random_effects"]
        assert canonical_hash(rebuilt) == canonical_hash(declared)


def test_factor_declared_covariance_exports_as_its_product_and_names_the_rewrite():
    """PharmPy holds a covariance by its cells: a factor is exported as its product, the
    certificate says so, and the envelope still carries the package as it was declared."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    effects = package["scientific_model"]["random_effects"][0]["effects"]
    n = len(effects)
    lower = [[0.3 if i == j else (0.05 if j < i else 0.0) for j in range(n)] for i in range(n)]
    declared = _factor_declared(package, lower)
    model, cert = to_pharmpy(declared)
    assert cert["accepted"] is True
    entry = next(e for e in cert["entries"] if e["construct"].endswith(".covariance_cholesky"))
    assert entry["class"] == "equivalent_rewrite"
    inits = {p.name: p.init for p in model.parameters}
    for i, effect in enumerate(effects):
        assert inits[f"OMEGA_{effect}"] == pytest.approx(
            sum(value * value for value in lower[i]), rel=1e-15
        )
    envelope = export_envelope(declared)
    rebuilt, certificate = import_envelope(envelope)
    assert rebuilt["scientific_model"]["random_effects"] == declared["scientific_model"]["random_effects"]
    assert certificate["accepted"] is True


def test_a_covariance_factor_its_cells_cannot_hold_stops_export():
    """A pivot of `1e-9` beside an off-diagonal of `0.05` is `4e-16` of its variance: the cells of
    the product are those of a singular matrix. That is a different model, and export stops."""
    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    n = len(package["scientific_model"]["random_effects"][0]["effects"])
    if n < 2:
        pytest.skip("needs a block of at least two effects")
    lower = [[0.3 if i == j else (0.05 if j < i else 0.0) for j in range(n)] for i in range(n)]
    lower[n - 1][n - 1] = 1e-9
    with pytest.raises(ValueError, match="unsupported covariance factor"):
        to_pharmpy(_factor_declared(package, lower))
    with pytest.raises(ValueError):
        export_envelope(_factor_declared(package, lower))


def _oral_package():
    root = ROOT
    return json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))


def test_a_block_diagonal_structure_exports_one_distribution_per_group_and_round_trips():
    """Issue #34: a declared structure's cross-group covariances are structural zeros, so the
    PharmPy model has a distribution per group (JointNormal for CL/V, Normal for KA), and reading it
    back gives the one MANTRA block with the same structure, not one block per distribution."""
    package = _oral_package()
    block = package["scientific_model"]["random_effects"][0]
    block["structure"] = {"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]]}
    model, certificate = to_pharmpy(package)
    distributions = list(model.random_variables.iiv)
    assert [list(d.names) for d in distributions] == [["ETA_CL", "ETA_V"], ["ETA_KA"]]
    assert isinstance(distributions[0], pmm.JointNormalDistribution)
    assert isinstance(distributions[1], pmm.NormalDistribution)
    classes = {e["construct"]: e["class"] for e in certificate["entries"]}
    assert classes[f"random_effects.{block['id']}.structure"] == "exact"
    assert f"random_effects.{block['id']}.dense" not in classes

    rebuilt, _ = from_pharmpy(model)
    blocks = rebuilt["scientific_model"]["random_effects"]
    assert len(blocks) == 1
    assert blocks[0]["effects"] == ["ETA_CL", "ETA_V", "ETA_KA"]
    assert blocks[0]["structure"] == block["structure"]
    assert blocks[0]["covariance"] == block["covariance"]


def test_a_block_without_a_structure_is_dense_even_where_its_covariances_are_zero():
    """Issue #34: MANTRA estimates every covariance of a block that declares no structure, the
    zero ones included, so exporting a numerically diagonal block as independent Normals (and
    certifying it exact) would fix covariances MANTRA estimates."""
    package = _oral_package()
    block = package["scientific_model"]["random_effects"][0]
    block["covariance"] = [[0.09, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.16]]
    model, certificate = to_pharmpy(package)
    distributions = list(model.random_variables.iiv)
    assert len(distributions) == 1
    assert isinstance(distributions[0], pmm.JointNormalDistribution)
    classes = {e["construct"]: e["class"] for e in certificate["entries"]}
    assert classes[f"random_effects.{block['id']}.dense"] == "equivalent_rewrite"
    assert f"random_effects.{block['id']}.diagonal" not in classes


def test_a_random_effect_field_the_adapter_does_not_translate_is_refused():
    package = _oral_package()
    block = package["scientific_model"]["random_effects"][0]
    block["same"] = [{"source": ["ETA_CL"], "replicas": [["ETA_V"]]}]
    with pytest.raises(ValueError, match="same"):
        to_pharmpy(package)


def test_a_scientific_model_field_the_adapter_does_not_translate_is_refused():
    # Issue #98: a parameter relation (like iov_lumped or bounded_variability) changes what is
    # estimated, so dropping it on export would export a different model.
    package = _oral_package()
    package["scientific_model"]["parameter_relations"] = [
        {"id": "R", "kind": "same", "dependent": ["V"], "source": ["CL"]}
    ]
    with pytest.raises(ValueError, match="parameter_relations"):
        to_pharmpy(package)


def test_a_frem_package_is_refused_by_name():
    # Issue #212: the exact joint covariate density has no PharmPy translation.
    root = ROOT
    package = json.loads((root / "fixtures/frem/one_compartment_oral_frem.model.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="FREM model package"):
        to_pharmpy(package)


def _with_time_in_clearance(unit):
    """The bounded oral fixture exported to PharmPy, with `CL_i` scaled by `1 + KT TIME` and the
    dataset's time column given `unit` (none when `unit` is None)."""
    import sympy
    from pharmpy.model import Assignment, Parameter

    root = ROOT
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    model = to_pharmpy(package)
    model = model[0] if isinstance(model, tuple) else model
    statements = []
    for statement in model.statements:
        if isinstance(statement, Assignment) and statement.symbol.name == "CL_i":
            statement = Assignment.create(
                statement.symbol, statement.expression * (1 + sympy.Symbol("KT") * sympy.Symbol("TIME"))
            )
        statements.append(statement)
    model = model.replace(
        statements=model.statements.__class__(statements),
        parameters=model.parameters + Parameter.create("KT", 0.01),
    )
    if unit is not None:
        datainfo = model.datainfo
        column = datainfo.idv_column
        column = column.replace(variable_mapping=column.variable.set_property("unit", unit))
        model = model.replace(datainfo=datainfo.set_column(column))
    return model


def test_nonmem_time_imports_as_the_literal_event_time_in_its_declared_unit():
    """Issue #303: `TIME` used to become `fixed(TIME)`, a parameter that does not exist."""
    package, certificate = from_pharmpy(_with_time_in_clearance("h"), unit_overrides={"KT": "1/h", "endpoints.DV": "mg/L"})
    # No closed form has a coefficient that varies with time.
    assert package["scientific_model"]["components"][0]["kind"] == "generic_ode"
    assert certificate["accepted"] is True
    clearance = next(
        p for p in package["scientific_model"]["individual_parameters"] if p["id"] == "CL_i"
    )
    text = json.dumps(clearance["expression"])
    assert '{"op": "time", "unit": {"symbol": "h"}}' in text
    assert '"id": "TIME"' not in text
    assert any(entry["construct"] == "statements.CL_i.time" for entry in certificate["entries"])


def test_a_time_read_without_a_declared_unit_stops_import():
    with pytest.raises(ValueError, match="declares no unit for its time column"):
        from_pharmpy(_with_time_in_clearance(None))


def test_an_unknown_symbol_stops_translation_instead_of_becoming_a_parameter():
    import sympy
    from mantra_pharmpy.expr import KnownSymbols, sympy_to_mantra_ast

    known = KnownSymbols({"CL": "fixed"})
    assert sympy_to_mantra_ast(sympy.Symbol("CL"), known) == {"op": "fixed", "id": "CL"}
    with pytest.raises(ValueError, match="symbol WGT is not a parameter"):
        sympy_to_mantra_ast(sympy.Symbol("CL") * sympy.Symbol("WGT"), known)


def _cell_package():
    root = ROOT
    path = root / "validation" / "parameter_holding" / "fixtures" / "cell_initial.model.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _held(*targets):
    return {"schema_version": "mantra.held-parameter-request/v1alpha1", "held": list(targets)}


def _fixed_omegas(model):
    return sorted(p.name for p in model.parameters if p.name.startswith("OMEGA") and p.fix)


def test_a_held_covariance_cell_is_that_cells_pharmpy_fix_and_round_trips():
    """Issue #209: a held cell fixes the one covariance parameter PharmPy keeps for it and no
    variance, and the fixed parameter reads back as the same `covariance_cell` target."""
    cell = {"kind": "covariance_cell", "block": "IIV", "effects": ["ETA_CL", "ETA_V"]}
    model, cert = to_pharmpy(_cell_package(), held_request=_held(cell))
    assert _fixed_omegas(model) == ["OMEGA_ETA_CL_ETA_V"]
    assert any(e["construct"] == "random_effects.IIV.fix" and e["class"] == "exact" for e in cert["entries"])

    reconstructed, back = from_pharmpy(model)
    assert back["held_parameter_request"] == _held(cell)
    # The package carries no hold, and re-exporting with the companion document fixes the same cell.
    again, _ = to_pharmpy(reconstructed, held_request=back["held_parameter_request"])
    assert _fixed_omegas(again) == ["OMEGA_ETA_CL_ETA_V"]


def test_a_held_group_fixes_its_variances_and_covariances_and_round_trips():
    group = {"kind": "random_effect_group", "block": "IIV", "effects": ["ETA_KA"]}
    model, _ = to_pharmpy(_cell_package(), held_request=_held(group))
    assert _fixed_omegas(model) == ["OMEGA_ETA_KA"]
    _, back = from_pharmpy(model)
    assert back["held_parameter_request"] == _held(group)

    pair = {"kind": "random_effect_group", "block": "IIV", "effects": ["ETA_CL", "ETA_V"]}
    model, _ = to_pharmpy(_cell_package(), held_request=_held(pair))
    assert _fixed_omegas(model) == ["OMEGA_ETA_CL", "OMEGA_ETA_CL_ETA_V", "OMEGA_ETA_V"]
    _, back = from_pharmpy(model)
    assert back["held_parameter_request"] == _held(pair)


def test_a_held_cell_beside_a_held_variance_stays_a_cell():
    cell = {"kind": "covariance_cell", "block": "IIV", "effects": ["ETA_CL", "ETA_V"]}
    variance = {"kind": "random_effect_group", "block": "IIV", "effects": ["ETA_CL"]}
    model, _ = to_pharmpy(_cell_package(), held_request=_held(variance, cell))
    assert _fixed_omegas(model) == ["OMEGA_ETA_CL", "OMEGA_ETA_CL_ETA_V"]
    _, back = from_pharmpy(model)
    assert back["held_parameter_request"] == _held(variance, cell)


def test_a_covariance_target_naming_nothing_of_the_package_is_refused():
    with pytest.raises(ValueError, match="ETA_Q"):
        to_pharmpy(
            _cell_package(),
            held_request=_held({"kind": "covariance_cell", "block": "IIV", "effects": ["ETA_CL", "ETA_Q"]}),
        )
    with pytest.raises(ValueError, match="NOPE"):
        to_pharmpy(
            _cell_package(),
            held_request=_held({"kind": "covariance_cell", "block": "NOPE", "effects": ["ETA_CL", "ETA_V"]}),
        )


def test_fixed_variances_joined_through_a_partial_set_of_fixed_covariances_are_refused():
    """All three variances fixed and CL-V and V-KA fixed (so the three join) but CL-KA free: no
    target says that, and dropping it would run a different fit."""
    import pharmpy.modeling as pm

    model, _ = to_pharmpy(_cell_package())
    fixed = pm.fix_parameters(model, ["OMEGA_ETA_CL", "OMEGA_ETA_V", "OMEGA_ETA_KA", "OMEGA_ETA_CL_ETA_V", "OMEGA_ETA_V_ETA_KA"])
    with pytest.raises(ValueError, match="no held target says"):
        from_pharmpy(fixed)


def _series_change_iov_package(sharing_mode: str = "pooled_by_key") -> dict:
    root = ROOT
    pkg = json.loads((root / "fixtures" / "one_compartment_oral_iov_formulation.model.json").read_text(encoding="utf-8"))
    sharing = (
        {
            "mode": "pooled_by_key",
            "key": {"source": "series_value", "series": "period"},
        }
        if sharing_mode == "pooled_by_key"
        else {"mode": "independent"}
    )
    pkg["scientific_model"]["random_effects"][1]["level"] = {
        "occasion": {
            "trigger": {"kind": "series_change", "series": "period"},
            "sharing": sharing,
            "before_first_boundary": "reject",
        }
    }
    return pkg


def test_iov_series_change_pooled_and_independent_round_trip():
    """Issue #172 (RQ1-RQ4): `series_change` with `pooled_by_key` is `exact`, while `independent`
    verified against `events` with no revisited series values is `equivalent_rewrite`."""
    root = ROOT
    events = json.loads((root / "fixtures" / "one_compartment_oral_iov.events.json").read_text(encoding="utf-8"))
    binding = json.loads((root / "fixtures" / "one_compartment_oral_iov.binding.json").read_text(encoding="utf-8"))

    # 1. pooled_by_key with data_binding and events -> exact
    pkg_pooled = _series_change_iov_package("pooled_by_key")
    model, cert = to_pharmpy(pkg_pooled, events=events, data_binding=binding)
    assert cert["accepted"] is True
    assert cert["lossy_approved"] is False
    occ_entry = next(
        e for e in cert["entries"] if e["construct"] == "random_effects.IOV.level.occasion"
    )
    assert occ_entry["class"] == "exact"
    assert cert["occasion_binding"]["column"] == "PERIOD"
    assert cert["occasion_binding"]["categories"] == ["1", "2", "3"]
    assert cert["occasion_binding"]["data_binding_series_column"] == binding["series_columns"][0]

    reconstructed, recon_cert = from_pharmpy(model)
    assert recon_cert["accepted"] is True
    assert canonical_hash(reconstructed) == canonical_hash(pkg_pooled)

    env = export_envelope(pkg_pooled, events=events, data_binding=binding)
    imported_pkg, imp_cert = import_envelope(env)
    assert imp_cert["accepted"] is True
    assert canonical_hash(imported_pkg) == canonical_hash(pkg_pooled)
    assert imp_cert["occasion_binding"]["categories"] == ["1", "2", "3"]

    # 2. independent with non-revisiting events -> equivalent_rewrite
    pkg_ind = _series_change_iov_package("independent")
    with pytest.raises(ValueError, match="requires `events` to verify non-revisitation"):
        to_pharmpy(pkg_ind, occasion_levels=["1", "2", "3"])

    model_ind, cert_ind = to_pharmpy(pkg_ind, events=events, data_binding=binding)
    assert cert_ind["accepted"] is True
    ind_entry = next(
        e for e in cert_ind["entries"] if e["construct"] == "random_effects.IOV.level.occasion"
    )
    assert ind_entry["class"] == "equivalent_rewrite"

    env_ind = export_envelope(pkg_ind, events=events, data_binding=binding)
    imported_ind, imp_cert_ind = import_envelope(env_ind)
    assert imp_cert_ind["accepted"] is True
    assert canonical_hash(imported_ind) == canonical_hash(pkg_ind)


def test_iov_dense_block_diagonal_cholesky_held_and_omega_leaf_round_trip():
    """Issue #172: IOV blocks support multi-effect covariance Pi, `covariance_cholesky` factors,
    companion `held_request` covariance holds (`random_effect_group` and `covariance_cell`),
    `omega` expression leaves, and reject `structure` on non-subject blocks (issue #34)."""
    pkg = _series_change_iov_package("pooled_by_key")
    # Expand IOV to 2 effects (KAPPA_CL, KAPPA_V) with held covariance_cell and omega leaf
    pkg["scientific_model"]["random_effects"][1]["effects"] = ["KAPPA_CL", "KAPPA_V"]
    pkg["scientific_model"]["random_effects"][1]["covariance"] = [
        [0.04, 0.0],
        [0.0, 0.09],
    ]
    pkg["scientific_model"]["individual_parameters"][1]["expression"] = {
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "V"},
            {
                "op": "exp",
                "arg": {
                    "op": "add",
                    "args": [
                        {"op": "random_effect", "id": "ETA_V"},
                        {"op": "random_effect", "id": "KAPPA_V"},
                        {
                            "op": "omega",
                            "block": "IIV",
                            "row": "ETA_CL",
                            "col": "ETA_CL",
                            "form": "variance",
                        },
                    ],
                },
            },
        ],
    }
    held = _held({"kind": "covariance_cell", "block": "IOV", "effects": ["KAPPA_CL", "KAPPA_V"]})
    model, cert = to_pharmpy(pkg, held_request=held, occasion_levels=["1", "2", "3"])
    assert cert["accepted"] is True
    assert _fixed_omegas(model) == ["OMEGA_IOV_KAPPA_CL_KAPPA_V"]

    reconstructed, recon_cert = from_pharmpy(model)
    assert recon_cert["accepted"] is True
    assert recon_cert["held_parameter_request"] == held
    assert canonical_hash(reconstructed) == canonical_hash(pkg)

    # MANTRA reads an `omega` leaf of the subject-level block only, so a model that reads an
    # occasion variance is refused, where it used to give a package the compiler rejects.
    import copy

    occasion_leaf = copy.deepcopy(pkg)
    leaf = occasion_leaf["scientific_model"]["individual_parameters"][1]["expression"]["args"][1]["arg"]["args"][2]
    leaf.update(block="IOV", row="KAPPA_CL", col="KAPPA_CL")
    reads_occasion, _ = to_pharmpy(occasion_leaf, held_request=held, occasion_levels=["1", "2", "3"])
    with pytest.raises(ValueError, match="omega leaf"):
        from_pharmpy(reads_occasion)

    # Declaring `structure` on an occasion block is refused (issue #34)
    structured_iov_pkg = copy.deepcopy(pkg)
    structured_iov_pkg["scientific_model"]["random_effects"][1]["structure"] = {
        "kind": "block_diagonal",
        "blocks": [["KAPPA_CL"], ["KAPPA_V"]],
    }
    with pytest.raises(ValueError, match="subject-level block only"):
        to_pharmpy(structured_iov_pkg, occasion_levels=["1", "2", "3"])

    # Cholesky-declared dense IOV block
    chol_pkg = _series_change_iov_package("pooled_by_key")
    # `mantra inspect-model` takes an occasion block's factor only beside its covariance.
    chol_pkg["scientific_model"]["random_effects"][1]["covariance"] = [[0.04]]
    chol_pkg["scientific_model"]["random_effects"][1]["covariance_cholesky"] = [[0.2]]
    m_chol, cert_chol = to_pharmpy(chol_pkg, occasion_levels=["1", "2"])
    assert cert_chol["accepted"] is True
    recon_chol, _ = from_pharmpy(m_chol)
    assert canonical_hash(recon_chol) == canonical_hash(chol_pkg)


def test_iov_lossy_synthesized_occ_opt_in_and_default_refusal():
    """Issue #172 (RQ3 & RQ4): dose-triggered, `series_occurrence`, pre-boundary, and revisited
    `independent` occasion rules are rejected by default (`class: unsupported`) and exported only
    when `allow_lossy_iov=True` with `events` (`class: lossy`, `lossy_approved: True`)."""
    root = ROOT
    form_pkg = json.loads(
        (root / "fixtures" / "one_compartment_oral_iov_formulation.model.json").read_text(encoding="utf-8")
    )
    events = json.loads((root / "fixtures" / "one_compartment_oral_iov.events.json").read_text(encoding="utf-8"))

    # 1. Refused by default when allow_lossy_iov=False
    with pytest.raises(ValueError, match="allow_lossy_iov=True"):
        to_pharmpy(form_pkg, events=events)

    # 2. Refused when allow_lossy_iov=True but events is omitted
    with pytest.raises(ValueError, match="requires `events`"):
        to_pharmpy(form_pkg, allow_lossy_iov=True)

    # 3. Exported when allow_lossy_iov=True with events
    model, cert = to_pharmpy(form_pkg, events=events, allow_lossy_iov=True)
    assert cert["accepted"] is True
    assert cert["lossy_approved"] is True
    occ_entry = next(
        e for e in cert["entries"] if e["construct"] == "random_effects.IOV.level.occasion"
    )
    assert occ_entry["class"] == "lossy"
    synth = cert["occasion_binding"]["synthesized_occ"]
    assert synth["k_max"] == 2
    assert synth["categories"] == ["1", "2"]
    assert synth["subject_group_counts"] == {"subject-1": 2, "subject-2": 2, "subject-3": 1}

    env = export_envelope(form_pkg, events=events, allow_lossy_iov=True)
    assert env["lossy_approved"] is True
    _, imp_cert = import_envelope(env)
    assert imp_cert["accepted"] is True
    assert imp_cert["lossy_approved"] is True
