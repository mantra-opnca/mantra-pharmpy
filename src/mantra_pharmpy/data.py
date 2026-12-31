"""A PharmPy dataset as a proposed MANTRA data binding, with a ledger of every source row.

`propose_binding` writes no event. It gives a `mantra.data-binding/v1alpha2` profile, the normalized
CSV that profile reads, and a ledger that says what became of each line of the source file and which
decisions are still the caller's. While one is open, or a row is refused, there is no profile.
`bind` runs `mantra bind-data` on a complete proposal.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pharmpy.model import Model

from . import units
from .version import ADAPTER, ADAPTER_VERSION

LEDGER_SCHEMA = "mantra-pharmpy.data-ledger/v1"
DECISIONS = {"units", "missing_as_read", "compartments", "endpoints", "evid_2", "occasion_boundary"}
MISSING_CELLS = {"", ".", "NA", "NaN", "nan", "-99", "-99.0"}


@dataclass
class Proposal:
    profile: dict[str, Any] | None
    csv: str
    ledger: dict[str, Any]

    @property
    def complete(self) -> bool:
        return self.profile is not None


class BindingRefused(ValueError):
    def __init__(self, message: str, ledger: dict[str, Any]) -> None:
        super().__init__(message)
        self.ledger = ledger


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text(value: Any) -> str:
    """A cell as the shortest decimal that reads back to it; blank for a missing one."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    number = float(value)
    if math.isnan(number):
        return ""
    return str(int(number)) if number.is_integer() and abs(number) < 1e15 else repr(number)


# --- the source file ------------------------------------------------------------------------------


@dataclass
class _Source:
    path: str | None
    digest: str | None
    lines: list[dict[str, Any]]  # one per physical line
    # effective row -> (source line number, the cells as the file has them)
    rows: dict[int, tuple[int, dict[str, str]]]
    frame: Any  # the dataset the file gives before any edit


def _read_source(model: Model, problems: list[dict[str, str]], undone: int = 0) -> _Source | None:
    """The `$DATA` file line by line, through PharmPy's own reader and all but the last `undone` filters."""
    stream = getattr(getattr(model, "internals", None), "control_stream", None)
    if stream is None:
        return None
    # An edited dataset loses its path; the control stream's own datainfo still has it.
    info = model.internals.old_datainfo
    path = info.path or model.datainfo.path
    if path is None:
        return None
    if not Path(path).exists():
        problems.append({"decision": "source_file", "why": f"the source data file {path} is not there"})
        return None
    from pharmpy.model.external.nonmem.parsing import parse_column_info, replace_synonym_in_filters
    from pharmpy.model.external.nonmem.dataset import (
        filter_and_convert_nonmem_dataset_in_place,
        read_nonmem_dataset,
    )

    raw_bytes = Path(path).read_bytes()
    record = stream.get_records("DATA")[0]
    mark = record.ignore_character or "#"
    columns = [c.name for c in info]
    drop = [bool(c.drop) for c in info]
    text = raw_bytes.decode("latin-1").splitlines()
    lines, kept = [], []
    for number, line in enumerate(text, start=1):
        first = line.lstrip()[:1]
        ignored = (first.isalpha() or first in "@#") if mark == "@" else line[:1] == mark
        if not line.strip():
            lines.append({"line": number, "state": "blank"})
        elif ignored or first == "#":
            lines.append({"line": number, "state": "ignored", "by": f"IGNORE={mark}"})
        else:
            lines.append({"line": number, "state": "read"})
            kept.append(number)
    raw = read_nonmem_dataset(path, raw=True, ignore_character=mark, colnames=columns)
    if len(raw) != len(kept):
        problems.append(
            {
                "decision": "row_lineage",
                "why": f"PharmPy reads {len(raw)} data lines of {path} and the ledger counts {len(kept)}; "
                "no row can be traced to its line",
            }
        )
        return None
    raw = raw.copy()
    raw.index = kept
    label = "__LINE__"
    marked = raw.copy()
    marked[label] = [str(n) for n in kept]
    synonyms = parse_column_info(stream)[2]
    texts = {
        name: replace_synonym_in_filters(getattr(record, name) or [], synonyms) for name in ("ignore", "accept")
    }
    count = len(texts["ignore"] or texts["accept"])
    if undone > count:
        return None
    texts = {name: value[: count - undone] for name, value in texts.items()}
    filters = {name: value or None for name, value in texts.items()}
    filtered = filter_and_convert_nonmem_dataset_in_place(
        marked, raw=True, null_value=record.null_value, drop=[*drop, False], **filters
    )
    survived = [int(n) for n in filtered[label]]
    states = {row["line"]: row for row in lines}
    gone = "IGNORE" if record.ignore else "ACCEPT"
    for number in set(kept) - set(survived):
        states[number].update(state="filtered", by=f"{gone}=({','.join(texts[gone.lower()])})")
    frame = read_nonmem_dataset(
        path, ignore_character=mark, colnames=columns, drop=drop, null_value=record.null_value,
        dtype=info.get_dtype_dict(), missing_data_token=info.missing_data_token, **filters,
    )
    rows = {
        i: (number, {c: str(raw.at[number, c]) for c in columns}) for i, number in enumerate(survived, start=1)
    }
    return _Source(str(path), _digest(raw_bytes), lines, rows, frame)


def _source_of(
    model: Model, data: Any, keys: list[str], problems: list[dict[str, str]]
) -> tuple[_Source | None, dict[int, int]]:
    """The source file, and which of its rows each dataset row is.

    PharmPy writes a deletion back as one more `$DATA` filter and keeps the old row labels, and that
    filter need not even select the rows its dataset holds (an M1 `DV.LE.1` also covers dose rows).
    So the last filters are undone one by one until the labels, or the positions, name rows with the
    same ID and TIME throughout.
    """
    undone = 0
    while data.index.is_unique and (source := _read_source(model, problems, undone)) is not None:
        known = source.rows
        for pairs in (
            dict(zip(data.index, known)) if len(known) == len(data) else None,
            {i: i for i in data.index} if all(i in known for i in data.index) else None,
        ):
            if pairs is not None and all(
                _same(source.frame.at[there, key], data.at[here, key]) for here, there in pairs.items() for key in keys
            ):
                return source, pairs
        undone += 1
    if undone or not data.index.is_unique:
        problems.append(
            {
                "decision": "row_lineage",
                "why": "the dataset's rows cannot be matched to its source file by ID and TIME; use a model whose "
                "rows were not reordered, added or renumbered",
            }
        )
    return None, {}


def _same(a: Any, b: Any) -> bool:
    return _text(a) == _text(b)


# --- the proposal ---------------------------------------------------------------------------------


def propose_binding(
    model: Model, certificate: dict[str, Any], decisions: dict[str, Any] | None = None
) -> Proposal:
    """`certificate` is the model's own verified import certificate. `decisions` may hold:

    - `units`: `{"time": ..., "amount": ..., "concentration": ...}` (UCUM), where the dataset has none;
    - `missing_as_read`: covariate columns whose blank cells are to be used as PharmPy read them (0);
    - `compartments`: `{"<CMT value>": "<compartment>"}`, where the control stream does not number them;
    - `endpoints`: `{"column": <DVID column>}`, where the dataset does not say which column it is;
    - `evid_2`: `"missing_observation"`, to keep an EVID 2 row as a record with no value;
    - `occasion_boundary`: `"at_record"`, to accept that an occasion begins at its first record.
    """
    decisions = dict(decisions or {})
    unknown = sorted(set(decisions) - DECISIONS)
    if unknown:
        raise ValueError(f"unknown decisions {unknown}; known: {sorted(DECISIONS)}")
    if certificate.get("status") != "verified":
        raise ValueError("propose_binding needs the certificate of a verified import")
    unresolved: list[dict[str, str]] = []
    data = model.dataset
    if data is None:
        raise ValueError("the model has no dataset")
    info = model.datainfo

    def column(kind: str, *names: str) -> str | None:
        found = [c.name for c in info if c.type == kind and not c.drop]
        if not found:
            found = [c.name for c in info if c.name in names and c.name in data.columns and not c.drop]
        return found[0] if found else None

    c_id, c_time, c_amt, c_dv = column("id", "ID"), column("idv", "TIME"), column("dose", "AMT"), column("dv", "DV")
    c_evid, c_mdv = column("event", "EVID"), column("mdv", "MDV")
    c_rate, c_addl, c_ii, c_ss = column("rate", "RATE"), column("additional", "ADDL"), column("ii", "II"), column("ss", "SS")
    c_cmt = column("compartment", "CMT") or next((c for c in ("CMT",) if c in data.columns), None)
    c_admid = column("admid", "ADMID")
    c_dvid = (decisions.get("endpoints") or {}).get("column") or column("dvid", "DVID")
    for name, found in (("ID", c_id), ("TIME", c_time), ("DV", c_dv)):
        if found is None:
            raise ValueError(f"the dataset has no {name} column")
    for name in ("DATE", "DAT1", "DAT2", "DAT3"):
        if name in data.columns:
            unresolved.append({"decision": "calendar", "why": f"{name} is a calendar column; no elapsed time is assumed"})
    if data[c_time].dtype == object or not all(_is_number(v) for v in data[c_time]):
        unresolved.append({"decision": "time", "why": f"{c_time} holds clock times, not elapsed numbers"})

    # Units
    declared = dict(decisions.get("units") or {})
    for name, col in (("time", c_time), ("amount", c_amt), ("concentration", c_dv)):
        if name not in declared and col is not None:
            unit = info[col].variable.properties.get("unit")
            if unit is not None and str(unit) != "1":
                declared[name] = str(unit)
        if name not in declared:
            unresolved.append({"decision": f"units.{name}", "why": f"the dataset declares no unit for {col or name}"})

    # Which compartment, and so which administration, a dose row reaches
    administration = certificate["administration_binding"]
    by_name = {a["compartment"]: a for a in administration}
    by_admid = {str(a["admid"]): a for a in administration}
    system = model.statements.ode_system
    numbers = getattr(getattr(model, "internals", None), "compartment_map", None) or {}
    compartments = {str(number): name for name, number in numbers.items() if name in system.compartment_names}
    compartments |= decisions.get("compartments") or {}

    endpoints = certificate["endpoint_binding"]
    by_dvid = {str(e["dvid"]): e["endpoint"] for e in endpoints}
    if len(endpoints) > 1 and c_dvid is None:
        unresolved.append(
            {"decision": "endpoints", "why": "the model has several endpoints and no column says which a record observes"}
        )

    source, aligned = _source_of(model, data, [c_id, c_time], unresolved)

    covariates = certificate.get("covariates") or {}
    occasion = (certificate.get("occasion_binding") or {}).get("column")
    for name in covariates:
        if name not in data.columns:
            unresolved.append({"decision": f"covariates.{name}", "why": f"the dataset has no column {name}"})
    if occasion is not None and occasion not in data.columns:
        unresolved.append({"decision": "occasion", "why": f"the dataset has no column {occasion}"})

    refused: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    out: list[dict[str, str]] = []
    order: dict[tuple[str, float], int] = {}
    missing_as_read = set(decisions.get("missing_as_read") or ())
    missing_covariates: dict[str, list[int]] = {}
    changes = 0
    previous_id, closed = None, set()
    for index, row in data.iterrows():
        origin = source.rows[aligned[index]] if source else None
        entry: dict[str, Any] = {"row": int(index), "line": origin[0] if origin else None, "state": "kept"}

        def refuse(why: str) -> None:
            entry["state"] = "refused"
            entry["why"] = why
            refused.append({"row": entry["row"], "line": entry["line"], "why": why})

        if source is not None:
            before = source.frame.loc[aligned[index]]
            changed = {
                c: {"source": _text(before[c]), "effective": _text(row[c])}
                for c in data.columns
                if c in before.index and not _same(before[c], row[c])
            }
            if changed:
                entry["changed"] = changed
                changes += 1
        if origin is not None:
            for name in [*covariates, *([occasion] if occasion else [])]:
                if origin[1].get(name, "").strip() in MISSING_CELLS and name not in missing_as_read:
                    missing_covariates.setdefault(name, []).append(origin[0])

        subject, time = _text(row[c_id]), _text(row[c_time])
        if subject != previous_id:
            if subject in closed:
                refuse(f"subject {subject} appears in two separate blocks of rows")
            closed.add(previous_id)
            previous_id = subject
        amount = float(row[c_amt]) if c_amt is not None else 0.0
        rate = float(row[c_rate]) if c_rate is not None else 0.0
        mdv = float(row[c_mdv]) if c_mdv is not None else 0.0
        evid = int(float(row[c_evid])) if c_evid is not None else (1 if amount or rate else (2 if mdv else 0))
        out_row = dict.fromkeys(_COLUMNS, "")
        out_row.update(ID=subject, TIME=time, EVID=str(evid))
        if evid == 2 and decisions.get("evid_2") == "missing_observation":
            out_row.update(EVID="0", MDV="1")
        elif evid in (2, 3, 4):
            what = {2: "an other-type event", 3: "a reset", 4: "a reset with a dose"}[evid]
            refuse(f"EVID {evid}, {what}, has no class in a MANTRA data binding" + (
                "; `evid_2: missing_observation` keeps it as a record with no value" if evid == 2 else ""))
        elif evid not in (0, 1):
            refuse(f"EVID {evid} is not known")
        if c_ss is not None and float(row[c_ss]) != 0:
            refuse(f"SS {_text(row[c_ss])}: a steady-state dose is not bound")
        if evid == 1:
            _dose_row(row, out_row, refuse, amount, rate, by_name, by_admid, compartments, administration, system,
                      c_cmt, c_admid, unresolved)
            if c_addl is not None and float(row[c_addl]) != 0:
                out_row.update(ADDL=_text(row[c_addl]), II=_text(row[c_ii]) if c_ii else "")
        elif evid == 0:
            if c_mdv is not None and mdv != 0:
                out_row["MDV"] = "1"
            else:
                out_row.update(MDV="0", DV=_text(row[c_dv]))
                if out_row["DV"] == "":
                    refuse(f"{c_dv} is blank on an observation that is not marked missing")
        if evid in (0, 2):
            if len(endpoints) == 1:
                out_row["ENDPOINT"] = endpoints[0]["endpoint"]
            elif c_dvid is not None:
                code = _text(row[c_dvid])
                if code not in by_dvid:
                    refuse(f"{c_dvid} {code} is no dependent variable of the model ({', '.join(by_dvid)})")
                out_row["ENDPOINT"] = by_dvid.get(code, "")
        for name in covariates:
            if name in data.columns:
                out_row[f"COV_{name}"] = _text(row[name])
        if occasion is not None and occasion in data.columns:
            out_row["OCCASION"] = _text(row[occasion])
        # Records at one time keep the order the dataset lists them in.
        key = (subject, float(row[c_time]) if _is_number(row[c_time]) else math.nan)
        out_row["ORDER"] = str(order.get(key, 0))
        order[key] = order.get(key, 0) + 1
        if entry["state"] == "kept":
            entry["normalized_row"] = len(out)
            out.append(out_row)
        ledger_rows.append(entry)

    for name, where in missing_covariates.items():
        unresolved.append(
            {
                "decision": f"missing_as_read.{name}",
                "why": f"{name} is blank or a missing code on source lines {_some(where)} and PharmPy reads it as a "
                "number; name the column in `missing_as_read` to use that number",
            }
        )
    removed = []
    if source is not None:
        used, observed = set(aligned.values()), set(data[c_id].map(_text))
        for index, (number, _) in source.rows.items():
            if index not in used:
                removed.append(number)
                why = (
                    "not in the model's dataset" if _text(source.frame.at[index, c_id]) in observed
                    else "its subject is not in the model's dataset (PharmPy drops a subject with no observation)"
                )
                ledger_rows.append({"row": index, "line": number, "state": "removed", "why": why})
    if occasion is not None and decisions.get("occasion_boundary") != "at_record":
        gaps = [
            b["ID"] for a, b in zip(out, out[1:])
            if a["ID"] == b["ID"] and a.get("OCCASION") != b.get("OCCASION") and a["TIME"] != b["TIME"]
        ]
        if gaps:
            unresolved.append(
                {
                    "decision": "occasion_boundary",
                    "why": f"{occasion} changes between two record times in {len(set(gaps))} subjects. NONMEM advances "
                    "that interval with the new occasion's parameters and MANTRA with the old one's; "
                    "`occasion_boundary: at_record` accepts MANTRA's reading",
                }
            )
    profile, restored = _profile(model, certificate, declared, out, unresolved)
    normalized = _write_csv(out, covariates, occasion)
    effective = data.to_csv(index=False).encode()
    notes = []
    if changes or removed:
        notes.append(
            f"the model's dataset differs from its source file: {changes} rows changed and {len(removed)} removed. "
            "These are data changes. No value below a limit was made a censored record"
        )
    ledger = {
        "schema_version": LEDGER_SCHEMA,
        "adapter": ADAPTER,
        "adapter_version": ADAPTER_VERSION,
        "source": {"path": source.path, "sha256": source.digest} if source else {"path": None, "sha256": None},
        "effective_dataset_sha256": _digest(effective),
        "normalized_sha256": _digest(normalized.encode()),
        "unfiltered_lines": [r for r in (source.lines if source else []) if r["state"] != "read"],
        "rows": sorted(ledger_rows, key=lambda r: (r["line"] is None, r["line"], r["row"])),
        "dropped_columns": [c.name for c in info if c.drop],
        "unused_columns": [
            c for c in data.columns
            if c not in {c_id, c_time, c_amt, c_dv, c_evid, c_mdv, c_rate, c_addl, c_ii, c_ss, c_cmt, c_admid, c_dvid,
                         occasion, *covariates} and not info[c].drop
        ],
        "notes": notes,
        "unresolved": unresolved,
        "refused": refused,
        "restored_series_values": restored,
    }
    if unresolved or refused:
        profile = None
    return Proposal(profile, normalized, ledger)


_COLUMNS = ["ID", "TIME", "ORDER", "EVID", "AMT", "RATE", "ROUTE", "ADDL", "II", "MDV", "DV", "ENDPOINT"]


def _is_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _some(numbers: list[int]) -> str:
    return ", ".join(map(str, numbers[:5])) + (f" and {len(numbers) - 5} more" if len(numbers) > 5 else "")


def _dose_row(row, out_row, refuse, amount, rate, by_name, by_admid, compartments, administration, system,
              c_cmt, c_admid, unresolved) -> None:
    target = None
    if c_admid is not None:
        target = by_admid.get(_text(row[c_admid]))
        if target is None:
            return refuse(f"{c_admid} {_text(row[c_admid])} is no administration of the model")
    elif c_cmt is not None and _text(row[c_cmt]) in compartments:
        target = by_name.get(compartments[_text(row[c_cmt])])
        if target is None:
            return refuse(f"{c_cmt} {_text(row[c_cmt])} is {compartments[_text(row[c_cmt])]}, which the model does not dose")
    elif len(by_name) == 1 and (c_cmt is None or _text(row[c_cmt]) in ("", "0")):
        target = administration[0]
    else:
        why = (
            f"dose rows have {c_cmt} {_text(row[c_cmt])}; say which compartment that is" if c_cmt is not None
            else f"the model doses {sorted(by_name)} and no column says which a dose row reaches"
        )
        if not any(u["why"] == why for u in unresolved):
            unresolved.append({"decision": "compartments", "why": why})
        return None
    doses = system.find_compartment(target["compartment"]).doses
    names = {str(getattr(d, s, None)) for d in doses for s in ("rate", "duration")} - {"None"}
    modelled = names - {"RATE", "DUR", "DURATION"}
    if amount <= 0:
        return refuse(f"a dose of {amount:g}")
    if rate < 0:
        kind = {-1.0: "rate", -2.0: "duration"}.get(rate)
        if kind is None or not any(str(getattr(d, kind, None)) in modelled for d in doses):
            return refuse(f"RATE {rate:g} asks for a modelled {kind or 'quantity'}, which the model does not have")
    elif modelled and any(type(d).__name__ == "Infusion" for d in doses) and rate > 0:
        return refuse(f"RATE {rate:g} is given, and the model computes the infusion's rate or duration itself")
    elif rate > 0:
        out_row["RATE"] = _text(rate)
    out_row["AMT"] = _text(amount)
    extravascular = target["administration"] == "extravascular"
    out_row["ROUTE"] = ("extravascular" if extravascular else "iv") + ("_infusion" if rate > 0 else "")
    return None


def _write_csv(rows: list[dict[str, str]], covariates: dict[str, Any], occasion: str | None) -> str:
    buffer = io.StringIO()
    # An unused ADDL/II pair is left out: `bind-data` refuses the columns where no profile binds them.
    repeats = any(row["ADDL"] for row in rows)
    columns = [c for c in _COLUMNS if repeats or c not in ("ADDL", "II")] + [f"COV_{name}" for name in covariates] + (["OCCASION"] if occasion else [])
    writer = csv.DictWriter(buffer, columns, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _profile(
    model: Model, certificate: dict[str, Any], unit: dict[str, str], rows: list[dict[str, str]],
    unresolved: list[dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    def same_unit(symbol: str) -> dict[str, Any]:
        return {"source_unit": symbol, "canonical_unit": symbol, "factor": 1.0}

    def declaration(name: str, value: dict[str, Any]) -> dict[str, Any]:
        return {"id": name, "value": value, "missingness": {"policy": "forbidden"}}

    time, amount = unit.get("time", ""), unit.get("amount", "")
    subjects: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        subjects.setdefault(row["ID"], []).append(row)
    covariate_columns, series_columns, restored = [], [], []
    for name, spec in (certificate.get("covariates") or {}).items():
        column = f"COV_{name}"
        entry = {
            "column": column,
            "declaration": declaration(name, {"type": "numeric", "unit": spec["unit"], "lower": None, "upper": None}),
            "unit_conversion": same_unit(spec["unit"]),
        }
        if spec["kind"] == "time_invariant":
            varies = [s for s, block in subjects.items() if len({r.get(column) for r in block}) > 1]
            if varies:
                unresolved.append(
                    {
                        "decision": f"covariates.{name}",
                        "why": f"{name} is declared time-invariant and changes within {len(varies)} subjects ({', '.join(varies[:5])})",
                    }
                )
            covariate_columns.append(entry)
            continue
        series_columns.append(entry)
        # `bind-data` writes a series value where it changes. NONMEM holds a row's value from the
        # row before it, so under `step_backward` a repeated value is information; `bind` puts it back.
        if spec["imputation"] != "step_forward":
            for block in subjects.values():
                for before, row in zip(block, block[1:]):
                    if before.get(column) == row.get(column):
                        restored.append({"series": name, "normalized_row": rows.index(row), "value": float(row[column])})
    binding = certificate.get("occasion_binding")
    if binding:
        levels = [_text(c) for c in binding["categories"]]
        series_columns.append(
            {
                "column": "OCCASION",
                "declaration": declaration(binding["series_id"], {"type": "categorical", "levels": levels}),
                "level_codes": {level: level for level in levels},
            }
        )
        other = sorted({r.get("OCCASION", "") for r in rows} - set(levels))
        if other:
            unresolved.append({"decision": "occasion", "why": f"{binding['column']} has the values {other}, which the model has no occasion for"})
    profile: dict[str, Any] = {
        "schema_version": "mantra.data-binding/v1alpha2",
        "id": f"{model.name or 'model'}-data",
        "columns": {
            "id": "ID", "time": "TIME", "order": "ORDER", "evid": "EVID", "amt": "AMT", "rate": "RATE",
            "route": "ROUTE", "mdv": "MDV", "dv": "DV",
        },
        "event_codes": {"0": "observation", "1": "dose"},
        "route_mappings": {
            "iv": "bolus", "iv_infusion": "infusion", "extravascular": "extravascular",
            "extravascular_infusion": "extravascular_infusion",
        },
        "mdv_mapping": {"true_values": ["1"], "false_values": ["0"], "blank_is_false": True},
        "units": {
            "time": same_unit(time), "amount": same_unit(amount),
            "concentration": same_unit(unit.get("concentration", "")),
            "rate": same_unit(f"{amount}/{time}"),
        },
    }
    if any(r["ADDL"] for r in rows):
        profile["columns"] |= {"addl": "ADDL", "ii": "II"}
    if len(certificate["endpoint_binding"]) > 1:
        profile["columns"]["endpoint"] = "ENDPOINT"
        profile["endpoint_mappings"] = {e["endpoint"]: e["endpoint"] for e in certificate["endpoint_binding"]}
    if covariate_columns:
        profile["covariate_columns"] = covariate_columns
    if series_columns:
        profile["series_columns"] = series_columns
    if any(block and _is_number(block[0]["TIME"]) and float(block[0]["TIME"]) != 0 for block in subjects.values()):
        # NONMEM starts a subject's system at its first record.
        profile["state_start"] = {"rule": "earliest_record"}
    return profile, restored


# --- binding --------------------------------------------------------------------------------------


def bind(proposal: Proposal) -> tuple[dict[str, Any], dict[str, Any]]:
    """`mantra bind-data` on a complete proposal: the event document and MANTRA's own report."""
    if proposal.profile is None:
        open_items = [f"{u['decision']}: {u['why']}" for u in proposal.ledger["unresolved"]]
        open_items += [f"line {r['line']} (row {r['row']}): {r['why']}" for r in proposal.ledger["refused"][:10]]
        raise BindingRefused("the data binding is not complete: " + "; ".join(open_items), proposal.ledger)
    command = units._command()
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        (folder / "source.csv").write_bytes(proposal.csv.encode())
        (folder / "profile.json").write_bytes(json.dumps(proposal.profile).encode())
        done = subprocess.run(
            [*command, "bind-data", str(folder / "source.csv"), "--binding", str(folder / "profile.json"),
             "--output", str(folder / "events.json"), "--report-output", str(folder / "report.json")],
            capture_output=True, text=True, encoding="utf-8",
        )
        if done.returncode != 0:
            raise BindingRefused(f"mantra bind-data refuses the binding: {done.stderr.strip()}", proposal.ledger)
        events = json.loads((folder / "events.json").read_text(encoding="utf-8"))
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        restored = proposal.ledger["restored_series_values"]
        if restored:
            _restore_series_values(events, restored)
            (folder / "events.json").write_bytes(json.dumps(events).encode())
            done = subprocess.run(
                [*command, "validate-data", str(folder / "events.json")], capture_output=True, text=True, encoding="utf-8"
            )
            if done.returncode != 0:
                raise BindingRefused(f"mantra validate-data refuses the events: {done.stderr.strip()}", proposal.ledger)
    return events, report


def _restore_series_values(events: dict[str, Any], restored: list[dict[str, Any]]) -> None:
    wanted: dict[int, list[dict[str, Any]]] = {}
    for item in restored:
        wanted.setdefault(item["normalized_row"], []).append(item)
    records = []
    for record in events["records"]:
        for item in wanted.pop(record["source_row"], ()):
            records.append(
                {
                    "subject": record["subject"], "time": record["time"], "order": record["order"],
                    "source_row": record["source_row"], "kind": "series_event", "series": item["series"],
                    "value": item["value"],
                }
            )
        records.append(record)
    if wanted:
        raise ValueError(f"rows {sorted(wanted)} of the normalized table have no record")
    events["records"] = records
