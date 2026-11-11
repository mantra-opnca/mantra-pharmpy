# MANTRA PharmPy Model-Object Adapter (`mantra-pharmpy`)

`mantra-pharmpy` provides a bidirectional model-object adapter between MANTRA's scientific model specifications (`mantra.model-package/v1alpha5`) and [PharmPy](https://pharmpy.github.io/)'s executable `pharmpy.model.Model` Abstract Syntax Tree (AST).

This adapter fulfills **G0 Commutability Exit Criterion #6** ([AGENTS.md](../../AGENTS.md), Issue #7) and is maintained as a dedicated repository submodule (`jprybylski/mantra-pharmpy`) mounted at `adapters/pharmpy` (Issue #104). It provides certified model-object translation, AST reconstruction after `pharmpy.modeling` transformations, exact fixed-point round-tripping, and machine-precision cross-runtime prediction equivalence.

---

## Why Use a PharmPy Adapter with MANTRA?

A natural question is why a model-object adapter to PharmPy is useful — and whether all PharmPy features can automatically use MANTRA as their fitting engine.

### 1. What `mantra-pharmpy` Enables

1. **Programmatic Model Manipulation via `pharmpy.modeling` with MANTRA as the Fitting Engine:**
   PharmPy provides a rich Python library of symbolic AST transformations (`pharmpy.modeling`) for structural, statistical, and parameter-level edits. With `mantra-pharmpy`, you can:
   - Export a MANTRA model package to a `pharmpy.model.Model` via `to_pharmpy`,
   - Apply `pharmpy.modeling` transformations in Python — such as adding or removing peripheral compartments (`add_peripheral_compartment`, `remove_peripheral_compartment`), changing residual error models (`set_additive_error_model`, `set_proportional_error_model`, `set_combined_error_model`, `use_thetas_for_error_stdev`), splitting or joining $\Omega$ blocks (`split_joint_distribution`, `create_joint_distribution`), fixing/unfixing parameters or covariance cells (`fix_parameters`, `unfix_parameters`), or updating parameter bounds and initial estimates (`set_initial_estimates`, `set_lower_bounds`, `set_upper_bounds`),
   - Reconstruct a certified `mantra.model-package/v1alpha5` package (plus any companion `mantra.held-parameter-request/v1alpha1` sidecar) via `from_pharmpy(model, unit_overrides=...)`, and
   - Run `mantra fit`, `mantra uncertainty`, `mantra geometry`, or `mantra vpc` on the resulting model using MANTRA's `LaplaceContinuous` (or `AdaptiveGaussHermiteContinuous`, `LaplaceExpectedCurvatureContinuous`, `FirstOrderGaussianContinuous`, `FirstOrderConditionalGaussianContinuous`) engine.

2. **Certified Import/Export & Project Lineage (`mantra project add-model`):**
   External PharmPy models within the certified structural/statistical subset can be imported with explicit UCUM unit bindings (`--units`) and cryptographic translation certificates, then registered in a MANTRA project with provenance (`mantra project add-model <model.json> --imported-from <source.mod> --adapter mantra-pharmpy --certificate <cert.json>`). Any construct that cannot be represented without changing the mathematical model is refused by name rather than silently dropped.

3. **Independent Cross-Runtime Trajectory Verification:**
   `evaluate_pharmpy_predictions` and `compute_prediction_fingerprint` evaluate the exported PharmPy `CompartmentalSystem` / ODE system independently via `scipy.integrate.solve_ivp` (Radau / RK45) and PharmPy's analytical solvers, providing an independent cross-runtime oracle against `mantra simulate`.

4. **Post-Processing Interoperability (`ModelfitResults`):**
   MANTRA parameter estimates and uncertainty draws can populate PharmPy's `ModelfitResults` to drive downstream PharmPy post-processing routines (for example, `pharmpy.tools.frem.results.calculate_results_from_samples`, as demonstrated in [`validation/scripts/frem_pharmpy_evidence.py`](../../validation/scripts/frem_pharmpy_evidence.py) and [`validation/scripts/frem_categorical_pharmpy_example.py`](../../validation/scripts/frem_categorical_pharmpy_example.py)).

### 2. Can All PharmPy Features Automatically Use MANTRA as the Fitting Engine?

**No — PharmPy's high-level estimation and automated search tools (`pharmpy.tools.fit`, `run_amd`, `run_modelsearch`, `run_iivsearch`, `run_ruvsearch`, `run_covsearch`, `run_scm`, `run_allometry`) cannot use MANTRA as a drop-in `esttool`**, for two fundamental reasons:

1. **Closed Estimation-Tool Dispatcher in PharmPy:**
   PharmPy's workflow dispatcher (`pharmpy.workflows.args.ALLOWED_ESTTOOLS` and `pharmpy.tools.modelfit`) hardcodes `('dummy', 'nonmem', 'nlmixr', 'pharmpy')` and provides no external plugin registration point.
2. **Scientific Contract Differences:**
   MANTRA is not a NONMEM/FOCEI clone. PharmPy's automated search tools generate NONMEM/FOCEI-specific idioms that violate MANTRA's scientific invariants:
   - **Objectives:** MANTRA optimizes `LaplaceContinuous`, `AdaptiveGaussHermiteContinuous`, `LaplaceExpectedCurvatureContinuous`, `FirstOrderGaussianContinuous`, or `FirstOrderConditionalGaussianContinuous` — never NONMEM's FOCE-I.
   - **Explicit Units:** Every MANTRA parameter and individual parameter requires a valid UCUM unit (`issue #71`); PharmPy transformations create unitless symbols (`POP_QP1`, `sigma`, etc.) that require explicit `unit_overrides` before MANTRA compilation.
   - **Typed Covariates & Event-Triggered Occasions:** PharmPy encodes covariates and inter-occasion variability (`add_iov`) as tabular dataset-column (`OCC`) `Piecewise` reads carried forward from a NONMEM dataset, whereas MANTRA requires explicit typed subject/time-varying covariates and event-triggered occasion definitions (`issue #52`).
   - **Exact Joint FREM Objective:** PharmPy's FREM workflow builds a NONMEM workaround (encoding covariates as pseudo-observations with a tiny fixed $\sigma$), whereas MANTRA's `mantra frem` scores the joint parameter-covariate Gaussian density exactly (`issue #212`).

### 3. Feature Mapping: `pharmpy.modeling` vs. Native MANTRA Workflows

| Workflow / Capability | PharmPy Feature | How to Use with MANTRA |
| :--- | :--- | :--- |
| **Compartmental edits** (1-comp $\leftrightarrow$ $N$-comp mammillary) | `pm.add_peripheral_compartment`, `pm.remove_peripheral_compartment` | Transform in Python with `pharmpy.modeling` $\rightarrow$ `from_pharmpy(..., unit_overrides=...)` $\rightarrow$ `mantra fit` |
| **Residual error edits** (additive, proportional, combined, lognormal) | `pm.set_additive_error_model`, `pm.set_proportional_error_model`, `pm.set_combined_error_model`, `pm.use_thetas_for_error_stdev` | Transform in Python with `pharmpy.modeling` $\rightarrow$ `from_pharmpy(..., unit_overrides=...)` $\rightarrow$ `mantra fit` |
| **$\Omega$ block structure edits** (dense $\leftrightarrow$ block-diagonal) | `pm.split_joint_distribution`, `pm.create_joint_distribution` | Transform in Python with `pharmpy.modeling` $\rightarrow$ `from_pharmpy` $\rightarrow$ `mantra fit` |
| **Inter-occasion variability (IOV)** (`Piecewise` over `OCC` $\leftrightarrow$ `RandomEffectLevel::Occasion`) | `pm.add_iov` (`disjoint`, `joint`, `explicit`, `same-as-iiv`), `pm.remove_iov` | Transform in Python $\rightarrow$ `from_pharmpy` emits `RandomEffectLevel::Occasion` + `cert["occasion_binding"]` $\rightarrow$ `mantra bind-data` / `mantra evaluate-population` |
| **Parameter fixing & bounds** (scalar $\theta$ and $\Omega$/$\Pi$ cells/groups) | `pm.fix_parameters`, `pm.unfix_parameters`, `pm.set_initial_estimates`, `pm.set_lower_bounds`, `pm.set_upper_bounds` | Transform in Python $\rightarrow$ `from_pharmpy` emits `held_parameter_request` sidecar $\rightarrow$ `mantra fit --held-parameters` |
| **Structural model space screening** | `pharmpy.tools.run_modelsearch` | Use native **`mantra screen-models`** (compositional model-space evidence & Laplace/FIM diagnostics), or generate candidates with `pharmpy.modeling` and fit each with `mantra fit` |
| **Covariate screening** | `pharmpy.tools.run_covsearch`, `run_scm` | Use native **`mantra screen-covariates`** (LRT, Wald, and Rao score tests on typed covariates) |
| **Full Random Effects Model (FREM)** | `pharmpy.tools.run_frem` | Fit with native **`mantra frem`** (exact joint covariate density); optionally pass draws to `pharmpy.tools.frem.results.calculate_results_from_samples` |
| **Automated model tuning (IIV/RUV/refinement)** | `pharmpy.tools.run_amd`, `run_iivsearch`, `run_ruvsearch` | Use native **`mantra project tune`** (geometry-guided proposal and audit pipeline) |
| **Visual Predictive Check (VPC)** | `pharmpy.tools.run_vpc` | Use native **`mantra vpc`** |

### Example: Using `pharmpy.modeling` with `mantra` as the Fitting Engine in Python

```python
import json
import subprocess
import pharmpy.modeling as pm
from mantra_pharmpy import to_pharmpy, from_pharmpy

# 1. Load a MANTRA model package and convert to a PharmPy Model AST
pkg = json.loads(open("fixtures/one_compartment_oral.model.json").read_text())
model, export_cert = to_pharmpy(pkg)
assert export_cert["accepted"]

# 2. Apply PharmPy transformations
model = pm.add_peripheral_compartment(model)
model = pm.set_additive_error_model(model)
model = pm.split_joint_distribution(model, ["ETA_KA"])
model = pm.fix_parameters(model, ["Ka"])

# 3. Reconstruct the MANTRA model package (supplying UCUM units for new PharmPy symbols)
rebuilt_pkg, import_cert = from_pharmpy(
    model,
    unit_overrides={
        "POP_QP1": "L/h",
        "POP_VP1": "L",
        "QP1": "L/h",
        "VP1": "L",
        "sigma": "mg/L",
    },
)
assert import_cert["accepted"]
held_request = import_cert["held_parameter_request"]

# 4. Evaluate or fit with MANTRA
with open("transformed.model.json", "w") as f:
    json.dump(rebuilt_pkg, f, indent=2)
with open("transformed.held.json", "w") as f:
    json.dump(held_request, f, indent=2)

subprocess.run(
    [
        "mantra",
        "fit",
        "transformed.model.json",
        "fixtures/one_compartment_oral.events.json",
        "--held-parameters",
        "transformed.held.json",
    ],
    check=True,
)
```

---

## Supported Construct Catalog & Explicit Refusals

1. **Analytical PK Library:**
   - Single-compartment linear (`one_compartment_linear`) and $N$-compartment mammillary linear (`mammillary_linear` with any number of peripheral compartments; past three peripherals MANTRA executes them on the matrix-exponential backend it infers at compile time, issue #92).
   - Administration routes: extravascular first-order absorption, IV bolus, IV infusion (`Infusion.create("AMT", admid=1, rate="RATE")`), and multi-depot bolus absorption.
   - Nonlinear and zero-order elimination: Michaelis-Menten elimination (`one_compartment_michaelis_menten`) and zero-order elimination (`one_compartment_zero_order_elimination`).
   - **Refused on export:** Multi-route sets (`routes`, issue #259), absorption submodels (`dosing.mode = "absorption"` or `"complex"`, issue #171), depot `release` or fractional `dose_fraction`, non-zero `initial_state` baselines (`issue #105`), component `dose_values`, and component `outputs`.
2. **Generic ODE Systems (`generic_ode`):**
   - Arbitrary ODE components mapped to and reconstructed from PharmPy `CompartmentalSystem` equations, with direct bolus dosing on the declared `dose_compartment`.
   - **Refused on export:** `dosing.mode = "transit"` or undeclared `dosing`.
3. **Parameter Domains & Held-Parameter Requests:**
   - All six `ParameterDomain` variants round-trip losslessly: `"real"`, `"positive"`, `"nonnegative"`, `{"greater_than": {"lower": L}}`, `{"less_than": {"upper": U}}` (`issue #109`), and `{"bounded": {"lower": L, "upper": U}}`.
   - Companion `mantra.held-parameter-request/v1alpha1` documents (`issues #199, #209`) round-trip scalar `parameter` holds, `random_effect_group` holds, and `covariance_cell` holds via PharmPy `Parameter(fix=True)`.
   - **Refused on export/import:** `correlation_cell` holds (`issue #325`, because PharmPy parameterizes $\Omega$ by covariance cells rather than decoupled correlations), partial variance-joining fixed-covariance patterns that no MANTRA held target expresses, and undeclared target IDs.
4. **Random Effects ($\Omega$ and $\Pi$):**
   - Dense and block-diagonal (`structure.kind = "block_diagonal"`, `issue #34`) subject-level IIV blocks and occasion-level IOV blocks (`RandomEffectLevel::Occasion(OccasionRule)`, `issue #52`, `issue #172`), including factor-declared covariances (`covariance_cholesky`, `issue #278`) whose smallest pivot share is at least `1e-8` of its row variance.
   - Bidirectional translation with `pharmpy.modeling.add_iov` (`disjoint`, `joint`, `explicit`, `same-as-iiv`) and `pharmpy.modeling.remove_iov`, emitting a machine-readable `occasion_binding` contract in the translation certificate (`mantra.data-binding/v1alpha2` `series_columns` fragment and `mantra.events/v1alpha5` `series` declaration).
   - Occasion rules without a dataset column (`dose` triggers: every dose, `every_nth`, `administration_change`, `tag_change`; `series_occurrence`; `before_first_boundary` in `{"own_occasion", "join_first"}`; `missing_value = "as_level"`; or revisited `independent` series values) are rejected by default (`class: "unsupported"`), and lowered to a synthesized `OCC = 1..K_max` column (`class: "lossy"`, `lossy_approved: True`) only when the caller explicitly opts in (`allow_lossy_iov=True` / `--allow-lossy-iov`) with `events`.
   - **Refused on export/import:** `Period`-level and `Group`-level random-effect blocks (`issue #81`), non-`SAME` per-occasion PharmPy IOV variances, `same` subject-level random-effect replicas, and nearly singular Cholesky factors whose pivots would be lost in covariance-cell form (`issue #278`).
5. **Residual Error Models & Multi-Endpoint DVIDs:**
   - `additive_normal`, `proportional_normal`, `combined_normal`, and `log_normal` likelihoods on `"central_concentration"`, `"central_amount"`, or `{"compartment": {"id": ...}}` predictions, including multi-endpoint models mapped to `Y`, `Y_2`, ... with `DVID` (`issue #46`).
   - Variance-parameterized PharmPy RUV distributions (such as those emitted by `pharmpy.modeling.set_additive_error_model`) are converted to MANTRA's residual standard deviation scale ($\sigma = \sqrt{\sigma^2}$) with an `equivalent_rewrite` certificate entry.
   - **Refused on export:** `power_normal`, `combined_sd_normal`, `transform_both_sides`, `sample_size_scaled` (`issue #188`), `distribution`, `mixed_likelihood`, `observed_lag_likelihood`, `hidden_markov_likelihood` (`issue #82`), `aggregate_likelihood`, `mbma_truncated_summary`, `mbma_order_statistic_summary` (`issue #206`), and `{"output": {"id": ...}}` endpoint predictions.
6. **Expressions & Units:**
   - Algebraic, transcendental, `omega` (`variance` and `sd`/correlation forms, `issue #97`), `sigma` (`scale` and `variance` forms, `issue #97`), and dataset `TIME` / ODE `t` (`issue #303`, when the dataset time column declares a valid unit) expressions.
   - All UCUM units and embedded `unit_definitions` (`issue #240`) are certified through `mantra units` (`issue #71`).

---

## Architecture

The adapter is designed with an intermediate domain layer that decouples model semantics from transient JSON wire schemas:

```
                          ┌────────────────────────┐
                          │   MANTRA Wire JSON     │
                          │ (v1alpha5, future...)  │
                          └───────────┬────────────┘
                                      │ load_mantra_ir()
                                      ▼
                          ┌────────────────────────┐
                          │     MantraModelIR      │
                          │ (Intermediate Domain)  │
                          └─────┬────────────▲─────┘
             to_pharmpy()       │            │  from_pharmpy()
                                ▼            │
                          ┌────────────────────────┐
                          │  pharmpy.model.Model   │
                          │   (Parameters, RVs,    │
                          │    Statements, ODEs)   │
                          └────────────────────────┘
```

- **`ir.py` (`MantraModelIR`):** Dataclass representations of Parameters, RandomEffects, IndividualParameters, Components, Endpoints, and Likelihoods, plus `mantra.held-parameter-request/v1alpha1` application and extraction.
- **`expr.py`:** Lossless bidirectional translation between MANTRA's JSON expression AST and SymPy expressions.
- **`to_pharmpy.py` (`to_pharmpy`):** Translates `MantraModelIR` into real `pharmpy.model.Model` instances. Produces structured translation certificates (`exact`, `equivalent_rewrite`, `unsupported`) and component source maps.
- **`from_pharmpy.py` (`from_pharmpy`):** Reconstructs `MantraModelIR` directly from a `pharmpy.model.Model` AST (inspecting `CompartmentalSystem` flows/equations and `IPRED`/`Y` assignments), preserving units, capability requirements, and exact semantic hashes.
- **`fingerprint.py`:** Cross-runtime prediction evaluation and SHA-256 fingerprint generation.
- **`adapter.py`:** High-level package export/import functions producing atomic commutability envelopes (`mantra.pharmpy-envelope/v1alpha1`).
- **`cli.py`:** Command-line interface for model export, import, envelope transport, and cross-runtime fingerprint generation.

---

## Command-Line Usage

The adapter exposes a dedicated CLI via `mantra-pharmpy` (supporting both positional output paths and `-o` / `--output` flags):

```bash
# Export a MANTRA JSON model to a serialized PharmPy model file
uv run --project adapters/pharmpy mantra-pharmpy export-model model.json -o model.mod \
  [--held-request held.json] [--events events.json] [--data-binding binding.json] \
  [--occasion-levels 1,2,3] [--allow-lossy-iov] [--certificate export-cert.json]

# Import a PharmPy model file into a MANTRA JSON model package
uv run --project adapters/pharmpy mantra-pharmpy import-model model.mod -o model.json \
  [--units units.json] [--held-request-output model.held-request.json] [--certificate import-cert.json]

# Export a self-contained commutability envelope with real model object evidence
uv run --project adapters/pharmpy mantra-pharmpy export-envelope model.json -o envelope.json \
  [--held-request held.json] [--events events.json] [--data-binding binding.json] \
  [--occasion-levels 1,2,3] [--allow-lossy-iov]

# Extract and validate MANTRA package from an envelope
uv run --project adapters/pharmpy mantra-pharmpy import-envelope envelope.json -o model.json \
  --certificate cert.json

# Generate a cross-runtime deterministic SHA-256 prediction fingerprint
uv run --project adapters/pharmpy mantra-pharmpy fingerprint model.json \
  --dose 100.0 --times 0.5,1.0,2.0,4.0,8.0
```

---

## Verification & Testing

Run the test suite:
```bash
just adapter-check
# or: just check-pharmpy
# or: uv run --project adapters/pharmpy pytest -v
```

Run the full cross-runtime commutability verification suite across all checked-in G0 fixtures:
```bash
just adapter-commutability
```

Commutability reports and benchmarks are published in [`validation/commutability/`](../../validation/commutability/).
