# mantra-pharmpy

**MANTRA is still under development. Installation is not recommended.**

This adapter is for a pharmacometrician who already has a model in
[PharmPy](https://pharmpy.github.io/) or NONMEM and wants to evaluate it with
[MANTRA](https://github.com/mantra-opnca/mantra), or who has a MANTRA package
(`mantra.model-package/v1alpha5`) and wants to edit it with `pharmpy.modeling`. It translates the
model in either direction and runs `mantra` on the result.

Each translation either equals its source or is refused with an error that names the construct. An
import is `accepted` only after every part of the source has a target, the package's equations match
the source's at several points, and `mantra inspect-model` compiles it.

| You want to | How it works |
| :--- | :--- |
| [Edit a MANTRA model in Python](#edit-a-mantra-model-in-python) | `to_pharmpy`, edit with `pharmpy.modeling`, `from_pharmpy`. You supply units for new parameters. |
| [Bring in a PharmPy or NONMEM model](#bring-in-a-pharmpy-or-nonmem-model) | Supported PK models import. Data is bound in its own step. Estimation steps, tables and simulation settings do not transfer; the certificate lists them. |
| Read an nlmixr2 or R model | Not possible: PharmPy has no reader for them. [Writing](#write-nonmem-nlmixr2-or-rxode2-text) them works. |
| [Run PharmPy's tools on MANTRA](#pharmpys-tools) | Not possible: PharmPy has no `esttool="mantra"`. MANTRA has its own commands for many of the same questions. |

[docs/support-matrix.md](docs/support-matrix.md) lists what is exact, rewritten, refused and untested,
with the tests behind each entry.

## Setup

The adapter needs Python 3.12 or 3.13, PharmPy 2.2.0 to 2.4.x (the lock file has 2.4.0) and a
`mantra` program built from [the MANTRA repository](https://github.com/mantra-opnca/mantra). Without
the program nothing is verified, so nothing is accepted.

In a MANTRA checkout the adapter is the submodule `adapters/pharmpy`:

```sh
git clone https://github.com/mantra-opnca/mantra
cd mantra
git submodule update --init adapters/pharmpy
cargo build --release --locked -p mantra-cli
uv run --project adapters/pharmpy mantra-pharmpy --help
```

The program is looked for in this order: `MANTRA_BIN`, then `target/release` and `target/debug` of
the checkout named by `MANTRA_ROOT` or containing the adapter, then `PATH`.

## A round trip from the command line

From the root of the MANTRA checkout, with the adapter's environment active
(`source adapters/pharmpy/.venv/bin/activate`), export a one-compartment oral model to PharmPy and
import it again:

```sh
mantra-pharmpy export-model fixtures/one_compartment_oral.model.json --output model.pharmpy.json --certificate export.json
mantra-pharmpy import-model model.pharmpy.json --output edited.model.json --certificate import.json
python -c 'import json; c = json.load(open("import.json")); print(c["status"], c["accepted"])'
```

The last command prints `verified True`. The certificate, `import.json`, lists what each part of the
source became and what did not transfer.

## Edit a MANTRA model in Python

Run this from the root of a MANTRA checkout. It edits a model, evaluates the marginal likelihood at
the initial values and fits 12 simulated subjects:

```python
import json
from pathlib import Path

import pharmpy.modeling as pm
from mantra_pharmpy import Mantra, from_pharmpy, to_modelfit_results, to_pharmpy

data = Path("validation/basic/fixtures")
package = json.loads((data / "simple_initial.model.json").read_text())
events = json.loads((data / "simple_population.events.json").read_text())

# MANTRA to PharmPy, then edit
model, _ = to_pharmpy(package)
model = pm.set_additive_error_model(model)
model = pm.fix_parameters(model, ["Ka"])

# Back to MANTRA: PharmPy's new parameter needs a unit
edited, certificate = from_pharmpy(model, unit_overrides={"sigma": "mg/L"})
assert certificate["accepted"]

# The objective, the optimizer and what is held are always yours to state
mantra = Mantra()
held = certificate["held_parameter_request"]
evaluation = mantra.evaluate(edited, events, objective="marginal-integral", held=held).require()
print(evaluation["objective_name"], evaluation["objective"])

run = mantra.fit(
    edited, events, objective="marginal-integral", optimizer="rtr", held=held
)
converted = to_modelfit_results(run.require(), model, certificate)
print(converted.results.parameter_estimates)
print(converted.availability["ofv"]["note"])
```

The first line printed is `LaplaceContinuous -11.90718485936525`, followed by the estimates and a
note that the objective is not a NONMEM OFV.

- **Units** are never guessed. A missing one leaves the certificate `incomplete`. A residual
  parameter's unit is that of its standard deviation, even where PharmPy holds a variance.
- **Fixed parameters** become a separate request, `held_parameter_request`. Pass it to every run.
- **`Mantra`** also has `inspect`, `simulate` and `diagnostics`, and `run(command, ...)` for any other
  command. It takes the option names from `mantra commands` and rejects one the program does not have.
- **`to_modelfit_results`** returns estimates in the source's names and scale. Standard errors are
  set only when MANTRA qualifies them. `ofv` is always unset, because MANTRA's objective is not
  NONMEM's; `converted.objective` has its name and value. `converted.availability` explains every field.

## Bring in a PharmPy or NONMEM model

```python
import pharmpy.modeling as pm
from mantra_pharmpy import Mantra, bind, from_pharmpy, propose_binding

model = pm.load_example_model("pheno")
package, certificate = from_pharmpy(
    model,
    unit_overrides={
        "POP_CL": "L/h/kg", "POP_VC": "L/kg", "COVAPGR": "1", "SIGMA": "1",
        "TVCL": "L/h", "TVV": "L", "CL": "L/h", "VC": "L", "V": "L", "S1": "L",
        "endpoints.DV": "mg/L",
    },
    covariates={
        "WGT": {"kind": "time_invariant", "unit": "kg"},
        "APGR": {"kind": "time_invariant", "unit": "1"},
    },
)

proposal = propose_binding(
    model, certificate, {"units": {"time": "h", "amount": "mg", "concentration": "mg/L"}}
)
print(proposal.ledger["unresolved"])  # what you still have to decide
events, report = bind(proposal)
print(Mantra().evaluate(package, events, objective="marginal-integral", held=None).require()["objective"])
```

The ledger has one entry per source row: kept, filtered or changed. `bind` refuses until you have
decided everything it lists as unresolved. It also refuses, by line, each row MANTRA cannot
represent, such as a steady-state dose.

## Write NONMEM, nlmixr2 or rxode2 text

`export_code(package, target)` uses PharmPy's writers and removes the estimation call they add.
NONMEM text is read back and its equations compared with the package, but NONMEM has not been run on
it. The command does not run nlmixr2 or rxode2 text; the tests do, for the models in the matrix.
Parameters are renamed (`CL` becomes `POP_CL`), and the report lists the names.

## PharmPy's tools

PharmPy's `run_*` tools fit with NONMEM, nlmixr2 or its own estimator, and cannot call MANTRA.
`expand_search_space(model, mfl)` translates every structural candidate of a PharmPy search expression.
It returns the packages and a manifest with a reason for each candidate that has none. It does not fit
or rank them.

MANTRA has its own commands for related questions. They use different methods, so their results are
not interchangeable with PharmPy's:

| Question | PharmPy | MANTRA |
| :--- | :--- | :--- |
| Which structural model? | `run_modelsearch` | `mantra screen-models` |
| Which covariates? | `run_covsearch` | `mantra screen-covariates` |
| Covariates as random effects | `run_frem` | `mantra frem` |
| Predictive check | `run_vpc` | `mantra vpc` |

`pharmpy.tools.run_scm` is not on this list: it is a wrapper for PsN's `scm`.

## Command line

Each command has `--help`. Commands that read a PharmPy model take PharmPy's JSON or a NONMEM control
stream. `export-model` writes PharmPy's JSON, not a control stream.

```sh
# MANTRA to PharmPy and back
mantra-pharmpy export-model model.json --output model.pharmpy.json --certificate export.json
mantra-pharmpy import-model model.pharmpy.json --output edited.model.json --units units.json --certificate import.json

# A NONMEM control stream and its data
mantra-pharmpy import-model run1.mod --output run1.model.json --units units.json --covariates covariates.json --certificate import.json
mantra-pharmpy propose-binding run1.mod --certificate import.json --decisions decisions.json --ledger-output ledger.json --profile-output binding.json --csv-output data.csv --events-output events.json

# Model text and search spaces
mantra-pharmpy export-code model.json --target nonmem --output model.mod --report report.json
mantra-pharmpy expand-search run1.mod --mfl "PERIPHERALS(0..2)" --units units.json --output-directory candidates

# A model with its certificate and PharmPy form in one file
mantra-pharmpy export-envelope model.json --output envelope.json
mantra-pharmpy import-envelope envelope.json --output model.json --certificate certificate.json

# A hash of PharmPy's predictions, to compare across machines
mantra-pharmpy fingerprint model.json --dose 100 --times 0.5,1,2,4,8
```

`import-model` exits with 1 and writes no package unless it is verified. It writes the certificate
either way. `--draft-output` also keeps an incomplete package. Held parameters go to
`<output>.held-request.json`, or to `--held-request-output`; pass that file to `mantra fit
--held-request`.

Models with inter-occasion variability need the occasion levels to export: give `--events`,
`--data-binding` or `--occasion-levels`. Occasions that doses define have no PharmPy equivalent, and
export only with `--allow-lossy-iov`.

## Practical limits

- A translation is checked by comparing equations and predictions at chosen points. It is not a
  proof that two programs will give the same estimates, since the objectives and optimizers differ.
- NONMEM has not been run on the NONMEM text the adapter writes. The text is read back by PharmPy.
- Blank cells of the [support matrix](docs/support-matrix.md) are untested, and nothing is claimed
  for them.
- Transit compartments, lag times, bioavailability and zero-order inputs are compared less
  completely than the linear and Michaelis-Menten models. The matrix shows which columns are tested.
- PharmPy releases outside 2.2.0 to 2.4.x are not supported.

The search-space translation (`expand-search`) does not fit or rank anything. MANTRA itself is under
development, and package schemas and results may change between versions.

## Checking for a newer release

```sh
mantra-pharmpy update-check
```

This prints the installed version, the version of the latest release of this repository and a link.
`--json` prints the same as one JSON document. No other command reaches the network. When there is
no answer (offline, no release, a rate limit) the command says why and exits 0.
`MANTRA_PHARMPY_UPDATE_URL` replaces the address asked.

## Tests

From the root of a MANTRA checkout:

```sh
uv run --project adapters/pharmpy --extra test pytest -n 4 adapters/pharmpy/tests
python3 adapters/pharmpy/scripts/test_versions.py
```

The first uses the locked PharmPy. The second runs PharmPy 2.4.0 and 2.2.0 side by side and checks
the support matrix against the results, which needs R with `rxode2` and `nlmixr2est`. Without them
the tests that execute R text are skipped and the matrix check fails. Set `MANTRA_ROOT` and
`MANTRA_BIN` if the adapter is somewhere else. After editing `docs/support-matrix.json`, run
`scripts/support_matrix.py`.

| When | What runs on GitHub |
| :--- | :--- |
| Pull request, push to `main` | Tests on Linux, macOS and Windows with PharmPy 2.4.0, and on Linux with 2.2.0. R execution tests are skipped. |
| Tag `vX.Y.Z` | The above, the full support matrix with R, wheel and source archive, an install test of each, the release, and a comparison of the published files with the tag. |
| Release workflow run by hand | The same, leaving a draft release named `rehearsal-vX.Y.Z`. |

Nothing is scheduled and no model service is called.

## License

[Apache-2.0](LICENSE).
