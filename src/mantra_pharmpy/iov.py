"""Bidirectional translation between PharmPy inter-occasion variability (IOV) and MANTRA
occasion-level random-effect blocks (`RandomEffectLevel::Occasion(OccasionRule)`, issue #172).

PharmPy represents IOV by:
1. Declaring $K \\ge 2$ identically structured random-variable distributions in
   `model.random_variables.iov` (one per occasion category $c_1, \\dots, c_K$), where all $K$
   slices reference the exact same variance/covariance `Parameter` symbol(s) (NONMEM's `SAME`
   invariant).
2. Selecting the active slice per effect $j \\in \\{1, \\dots, r\\}$ in `model.statements.before_odes`
   via a dataset column `occ` (`Piecewise((eta_{j,1}, Eq(OCC, c_1)), ..., (eta_{j,K}, Eq(OCC, c_K)))`).

MANTRA represents IOV by:
1. Declaring an occasion-level `RandomEffectBlock` (`level: {"occasion": OccasionRule}`) whose
   effects $\\kappa = (\\kappa_1, \\dots, \\kappa_r)$ have $r \\times r$ prior covariance $\\Pi$,
   referenced directly as `{"op": "random_effect", "id": "KAPPA_j"}` in `individual_parameters`.
2. Resolving each subject's occasion schedule (`SubjectOccasionSchedule`) at execution time from
   the event stream (`mantra.events/v1alpha5`), keeping `ScientificModel` free of dataset-bound
   category lists.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any
import sympy

from pharmpy.model import (
    Assignment,
    JointNormalDistribution,
    Model,
    NormalDistribution,
    Parameter,
)

from .parameters import make_parameter
from .ir import (
    RandomEffectBlockIR,
    covariance_from_lower,
    same_covariance,
    smallest_pivot_share,
)

PIVOT_SHARE_FLOOR = 1e-8

ALLOWED_RULE_KEYS = {"trigger", "sharing", "before_first_boundary", "missing_value"}
ALLOWED_PRE_BOUNDARY = {"reject", "own_occasion", "join_first"}
ALLOWED_MISSING_VALUE = {"reject", "as_level"}


def canonical_category_str(val: Any) -> str:
    """Canonical string spelling of an occasion category level (`1.0 -> "1"`)."""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if val.is_integer():
            return str(int(val))
        return str(val)
    if hasattr(val, "is_Integer") and val.is_Integer:
        return str(int(val))
    if hasattr(val, "is_Float") and val.is_Float:
        fval = float(val)
        return str(int(fval)) if fval.is_integer() else str(fval)
    text = str(val).strip()
    try:
        fval = float(text)
        if fval.is_integer() and "." in text:
            return str(int(fval))
    except ValueError:
        pass
    return text


def category_sympy_literal(cat_str: str) -> sympy.Expr:
    """Convert a category string to a SymPy Integer, Float, or Symbol for `Eq(OCC, cat)`."""
    try:
        return sympy.Integer(int(cat_str))
    except ValueError:
        try:
            fval = float(cat_str)
            if fval.is_integer():
                return sympy.Integer(int(fval))
            return sympy.Float(fval)
        except ValueError:
            return sympy.Symbol(cat_str)


def validate_occasion_rule(rule: Any, block_id: str) -> None:
    """Validate a MANTRA `OccasionRule` dict against `OccasionRule::validate` invariants."""
    if not isinstance(rule, dict):
        raise ValueError(f"occasion rule on block {block_id!r} must be a mapping, got {rule!r}")
    unknown = sorted(set(rule) - ALLOWED_RULE_KEYS)
    if unknown:
        raise ValueError(
            f"occasion rule on block {block_id!r} has unknown field(s): {', '.join(unknown)}"
        )
    trigger = rule.get("trigger")
    if not isinstance(trigger, dict) or "kind" not in trigger:
        raise ValueError(f"occasion rule on block {block_id!r} is missing a valid 'trigger'")
    tkind = trigger["kind"]
    trigger_series: str | None = None
    if tkind in ("series_occurrence", "series_change"):
        extra = sorted(set(trigger) - {"kind", "series"})
        if extra:
            raise ValueError(
                f"occasion trigger {tkind!r} on block {block_id!r} has unknown field(s): "
                f"{', '.join(extra)}"
            )
        series = trigger.get("series")
        if not isinstance(series, str) or not series.strip():
            raise ValueError(f"occasion trigger series id on block {block_id!r} cannot be empty")
        trigger_series = series
    elif tkind == "dose":
        extra = sorted(set(trigger) - {"kind", "every_nth", "administration_change", "tag_change"})
        if extra:
            raise ValueError(
                f"dose occasion trigger on block {block_id!r} has unknown field(s): "
                f"{', '.join(extra)}"
            )
        every_nth = trigger.get("every_nth")
        admin_change = bool(trigger.get("administration_change", False))
        tag_change = trigger.get("tag_change")
        qualifiers = (
            int(every_nth is not None) + int(admin_change) + int(tag_change is not None)
        )
        if qualifiers > 1:
            raise ValueError(
                f"dose occasion trigger on block {block_id!r} accepts at most one of "
                "every_nth, administration_change, and tag_change"
            )
        if every_nth is not None and (not isinstance(every_nth, int) or every_nth < 2):
            raise ValueError(
                f"dose occasion trigger every_nth on block {block_id!r} must be >= 2"
            )
        if tag_change is not None and (not isinstance(tag_change, str) or not tag_change.strip()):
            raise ValueError(
                f"dose occasion trigger tag_change on block {block_id!r} cannot be empty"
            )
    else:
        raise ValueError(f"unsupported occasion trigger kind {tkind!r} on block {block_id!r}")

    sharing = rule.get("sharing")
    if not isinstance(sharing, dict) or sharing.get("mode") not in ("independent", "pooled_by_key"):
        raise ValueError(
            f"occasion rule on block {block_id!r} requires sharing mode 'independent' or 'pooled_by_key'"
        )
    smode = sharing["mode"]
    if smode == "independent":
        extra = sorted(set(sharing) - {"mode"})
        if extra:
            raise ValueError(
                f"independent occasion sharing on block {block_id!r} has unknown field(s): "
                f"{', '.join(extra)}"
            )
    else:
        extra = sorted(set(sharing) - {"mode", "key"})
        if extra:
            raise ValueError(
                f"pooled_by_key occasion sharing on block {block_id!r} has unknown field(s): "
                f"{', '.join(extra)}"
            )
        key = sharing.get("key")
        if not isinstance(key, dict) or key.get("source") not in (
            "series_value",
            "dose_tag",
            "administration",
        ):
            raise ValueError(
                f"pooled_by_key occasion sharing on block {block_id!r} has invalid key: {key!r}"
            )
        ksource = key["source"]
        consistent = False
        if ksource == "series_value":
            consistent = (
                set(key) == {"source", "series"}
                and trigger_series is not None
                and key.get("series") == trigger_series
            )
        elif ksource == "dose_tag":
            consistent = (
                set(key) == {"source", "tag"}
                and tkind == "dose"
                and trigger.get("tag_change") == key.get("tag")
            )
        elif ksource == "administration":
            consistent = (
                set(key) == {"source"}
                and tkind == "dose"
                and bool(trigger.get("administration_change", False))
            )
        if not consistent:
            raise ValueError(
                f"pooled occasion key on block {block_id!r} must be read from the trigger's own source"
            )

    pre = rule.get("before_first_boundary")
    if pre not in ALLOWED_PRE_BOUNDARY:
        raise ValueError(
            f"occasion rule on block {block_id!r} has invalid before_first_boundary: {pre!r}"
        )

    missing_val = rule.get("missing_value")
    if missing_val is not None:
        if missing_val not in ALLOWED_MISSING_VALUE:
            raise ValueError(
                f"occasion rule on block {block_id!r} has invalid missing_value: {missing_val!r}"
            )
        reads_missing_capable = (
            tkind == "series_change"
            or (tkind == "dose" and trigger.get("tag_change") is not None)
            or (
                smode == "pooled_by_key"
                and sharing["key"]["source"] in ("series_value", "dose_tag")
            )
        )
        if not reads_missing_capable:
            raise ValueError(
                f"occasion missing_value on block {block_id!r} applies only to rules that read a "
                "series value or dose tag"
            )


def _series_key_from_record(
    rec: dict[str, Any], rule: dict[str, Any], source_row: int
) -> str:
    missing = rec.get("missing")
    value = rec.get("value")
    if missing is not None:
        if rule.get("missing_value") == "as_level":
            return f"missing:{missing}"
        raise ValueError(
            f"source row {source_row}: occasion rule reads declared missing state {missing!r} "
            "under missing_value: reject"
        )
    if value is None:
        return "marker"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        import struct

        bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
        return f"number:{bits:016x}"
    return f"level:{value}"


def _display_key(key: str) -> str:
    if key.startswith("level:"):
        return key[len("level:") :]
    if key.startswith("missing:"):
        return f"missing({key[len('missing:'):]})"
    return key


def resolve_subject_occasion_schedule(
    rule: dict[str, Any],
    records: list[dict[str, Any]],
    subject_id: str = "subject-1",
) -> dict[str, Any]:
    """Resolve one subject's occasion schedule from `records`, matching
    `mantra_engine::occasions::build_subject_schedule`.
    """
    trigger_cfg = rule["trigger"]
    tkind = trigger_cfg["kind"]
    sharing_cfg = rule["sharing"]
    pooled = sharing_cfg["mode"] == "pooled_by_key"
    pre_policy = rule["before_first_boundary"]

    triggers: list[tuple[int, str | None]] = []
    in_force: str | None = None
    dose_ordinal = 0
    previous_dose_key: str | None = None
    seen_series_keys: set[str] = set()
    revisited_series_key = False

    for index, rec in enumerate(records):
        rkind = rec.get("kind")
        source_row = int(rec.get("source_row", index))
        if tkind == "series_occurrence" and rkind == "series_event":
            if rec.get("series") == trigger_cfg["series"]:
                key = _series_key_from_record(rec, rule, source_row) if pooled else None
                triggers.append((index, key))
        elif tkind == "series_change" and rkind == "series_event":
            if rec.get("series") == trigger_cfg["series"]:
                key = _series_key_from_record(rec, rule, source_row)
                if in_force != key:
                    if key in seen_series_keys:
                        revisited_series_key = True
                    seen_series_keys.add(key)
                    in_force = key
                    triggers.append((index, key))
        elif tkind == "dose" and rkind == "dose":
            ordinal = dose_ordinal
            dose_ordinal += 1
            every_nth = trigger_cfg.get("every_nth")
            admin_change = bool(trigger_cfg.get("administration_change", False))
            tag_change = trigger_cfg.get("tag_change")
            if every_nth is not None:
                if ordinal % int(every_nth) == 0:
                    triggers.append((index, None))
            elif admin_change:
                admin = rec.get("administration", "iv")
                key = f"administration:{admin}"
                if previous_dose_key != key:
                    previous_dose_key = key
                    triggers.append((index, key))
            elif tag_change is not None:
                tags = rec.get("tags") or {}
                if tag_change not in tags:
                    raise ValueError(
                        f"source row {source_row}: dose lacks tag {tag_change!r} read by the occasion rule"
                    )
                tval = tags[tag_change]
                if isinstance(tval, dict) and "missing" in tval:
                    key = _series_key_from_record(
                        {"missing": tval["missing"], "value": None}, rule, source_row
                    )
                else:
                    key = f"level:{tval}"
                if previous_dose_key != key:
                    previous_dose_key = key
                    triggers.append((index, key))
            else:
                triggers.append((index, None))

    first_trigger = triggers[0][0] if triggers else None
    non_action_kinds = {"series_event", "covariate_value", "state_start"}
    pre_boundary_rows = [
        int(rec.get("source_row", idx))
        for idx, rec in enumerate(records[: (first_trigger if first_trigger is not None else len(records))])
        if rec.get("kind") not in non_action_kinds
    ]
    has_pre_boundary = len(pre_boundary_rows) > 0
    if first_trigger is None and not has_pre_boundary and len(records) > 0:
        raise ValueError(f"subject {subject_id} has only series events, so no occasion can be formed")

    own_pre_boundary = False
    if has_pre_boundary:
        if pre_policy == "reject":
            rows_str = ", ".join(str(r) for r in pre_boundary_rows)
            raise ValueError(
                f"subject {subject_id} has records before its first occasion boundary "
                f"(source rows {rows_str}) under before_first_boundary: reject"
            )
        if pre_policy == "join_first":
            if first_trigger is None:
                raise ValueError(
                    f"subject {subject_id} has no occasion boundary to join under "
                    "before_first_boundary: join_first"
                )
            own_pre_boundary = False
        elif pre_policy == "own_occasion":
            own_pre_boundary = True

    occasions: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    group_by_key: dict[str, int] = {}

    def _new_group(key: str | None, label: str) -> int:
        g_idx = len(groups)
        groups.append({"index": g_idx, "key": key, "label": label, "occasions": []})
        return g_idx

    if own_pre_boundary:
        g_idx = _new_group(None, "before_first_boundary")
        occasions.append(
            {
                "ordinal": 0,
                "group": g_idx,
                "label": "before_first_boundary",
                "trigger_source_row": None,
                "start_time": float(records[0]["time"]),
            }
        )

    for trig_idx, key in triggers:
        rec = records[trig_idx]
        ordinal = len(occasions)
        label = _display_key(key) if key is not None else f"occasion {ordinal + 1}"
        if pooled:
            assert key is not None
            if key in group_by_key:
                g_idx = group_by_key[key]
            else:
                g_idx = _new_group(key, label)
                group_by_key[key] = g_idx
        else:
            g_idx = _new_group(None, label)
        occasions.append(
            {
                "ordinal": ordinal,
                "group": g_idx,
                "label": label,
                "trigger_source_row": rec.get("source_row", trig_idx),
                "start_time": float(rec["time"]),
            }
        )

    record_occasion: list[int] = []
    next_trigger = 0
    current: int | None = 0 if own_pre_boundary else None
    trigger_offset = 1 if own_pre_boundary else 0
    for idx in range(len(records)):
        if next_trigger < len(triggers) and triggers[next_trigger][0] == idx:
            current = next_trigger + trigger_offset
            next_trigger += 1
        record_occasion.append(current if current is not None else trigger_offset)

    record_group = [occasions[occ]["group"] for occ in record_occasion]
    for occ_idx, occ_entry in enumerate(occasions):
        groups[occ_entry["group"]]["occasions"].append(occ_idx)

    return {
        "subject": subject_id,
        "occasions": occasions,
        "groups": groups,
        "record_occasion": record_occasion,
        "record_group": record_group,
        "revisited_series_key": revisited_series_key,
    }


def resolve_population_occasion_schedule(
    rule: dict[str, Any],
    events: dict[str, Any],
    synthesized_series_id: str = "occ",
) -> dict[str, Any]:
    """Resolve `SubjectOccasionSchedule` across all subjects in a `mantra.events/v1alpha5`
    document, returning per-subject schedules, `k_max`, whether any subject revisited a series
    value under `series_change`, and a lowered event document with synthesized `OCC = 1..K_max`
    `series_event` records.
    """
    records = events.get("records", [])
    by_subject: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for global_idx, rec in enumerate(records):
        subj = str(rec.get("subject", "subject-1"))
        by_subject.setdefault(subj, []).append((global_idx, rec))

    subject_schedules: dict[str, dict[str, Any]] = {}
    k_max = 0
    any_revisited = False
    observed_series_levels: list[str] = []

    trigger_series = (
        rule["trigger"].get("series")
        if rule["trigger"]["kind"] in ("series_change", "series_occurrence")
        else None
    )
    if trigger_series is not None:
        for s_decl in events.get("series", []):
            if s_decl.get("id") == trigger_series:
                levels = s_decl.get("value", {}).get("levels", [])
                for lv in levels:
                    clv = canonical_category_str(lv)
                    if clv not in observed_series_levels:
                        observed_series_levels.append(clv)

    for subj, indexed_recs in by_subject.items():
        subj_recs = [r for _, r in indexed_recs]
        sched = resolve_subject_occasion_schedule(rule, subj_recs, subject_id=subj)
        subject_schedules[subj] = sched
        k_max = max(k_max, len(sched["groups"]))
        if sched["revisited_series_key"]:
            any_revisited = True
        if trigger_series is not None:
            for r in subj_recs:
                if r.get("kind") == "series_event" and r.get("series") == trigger_series:
                    if r.get("value") is not None:
                        clv = canonical_category_str(r["value"])
                        if clv not in observed_series_levels:
                            observed_series_levels.append(clv)

    levels_1_to_k = [str(k) for k in range(1, max(k_max, 1) + 1)]
    lowered_events = copy.deepcopy(events)
    lowered_events["series"] = [
        {
            "id": synthesized_series_id,
            "value": {
                "type": "categorical",
                "levels": levels_1_to_k,
            },
            "missingness": {"policy": "forbidden"},
        }
    ]

    new_records: list[dict[str, Any]] = []
    for subj, indexed_recs in by_subject.items():
        sched = subject_schedules[subj]
        rec_groups = sched["record_group"]
        # First pass: collect non-series records with their assigned occasion group
        kept_with_group: list[tuple[int, dict[str, Any]]] = []
        for local_idx, (_, rec) in enumerate(indexed_recs):
            if rec.get("kind") == "series_event":
                continue
            r_copy = copy.deepcopy(rec)
            if r_copy.get("source_row") is None:
                r_copy["source_row"] = local_idx
            kept_with_group.append((rec_groups[local_idx], r_copy))

        # Determine which timestamps will receive a synthesized series_event
        series_times: set[float] = set()
        last_group: int | None = None
        for grp, r_copy in kept_with_group:
            if last_group != grp:
                last_group = grp
                series_times.add(float(r_copy["time"]))

        # Ensure every action/observation at a timestamp with a series_event has an explicit order
        next_order_at_time: dict[float, int] = {}
        for _, r_copy in kept_with_group:
            t_val = float(r_copy["time"])
            if t_val in series_times and r_copy.get("order") is not None:
                next_order_at_time[t_val] = max(
                    next_order_at_time.get(t_val, 0), int(r_copy["order"])
                )
        for _, r_copy in kept_with_group:
            t_val = float(r_copy["time"])
            if t_val in series_times and r_copy.get("order") is None:
                nxt = next_order_at_time.get(t_val, 0) + 1
                next_order_at_time[t_val] = nxt
                r_copy["order"] = nxt

        # Emit synthesized series_event immediately before the first record of each group,
        # sharing its (order, source_row) per `docs/data-binding.md`
        last_group = None
        for grp, r_copy in kept_with_group:
            if last_group != grp:
                last_group = grp
                new_records.append(
                    {
                        "subject": subj,
                        "time": r_copy["time"],
                        "order": r_copy.get("order"),
                        "source_row": r_copy["source_row"],
                        "kind": "series_event",
                        "series": synthesized_series_id,
                        "value": str(grp + 1),
                    }
                )
            new_records.append(r_copy)
    lowered_events["records"] = new_records

    return {
        "subjects": subject_schedules,
        "k_max": k_max,
        "any_revisited": any_revisited,
        "observed_series_levels": observed_series_levels,
        "synthesized_categories": levels_1_to_k,
        "lowered_events": lowered_events,
    }


def build_occasion_binding_contract(
    column: str,
    series_id: str,
    categories: list[str],
    rule: dict[str, Any],
    synthesized_occ: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the machine-readable `occasion_binding` certificate contract (RQ2)."""
    series_decl = {
        "id": series_id,
        "value": {
            "type": "categorical",
            "levels": [str(c) for c in categories],
        },
        "missingness": {
            "policy": "forbidden",
        },
    }
    contract: dict[str, Any] = {
        "column": column,
        "series_id": series_id,
        "categories": [str(c) for c in categories],
        "rule": copy.deepcopy(rule),
        "data_binding_series_column": {
            "column": column,
            "declaration": copy.deepcopy(series_decl),
        },
        "events_series_declaration": series_decl,
    }
    if synthesized_occ is not None:
        contract["synthesized_occ"] = synthesized_occ
    return contract


def _extract_series_categories_and_column(
    series_id: str,
    events: dict[str, Any] | None,
    data_binding: dict[str, Any] | None,
    occasion_levels: list[str | int] | None,
    mantra_meta_iov: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    """Determine `(occ_column_name, category_levels)` for a `series_change` rule."""
    column = series_id.upper()
    categories: list[str] = []

    if data_binding is not None:
        for sc in data_binding.get("series_columns", []):
            decl = sc.get("declaration", {})
            if decl.get("id") == series_id:
                if sc.get("column"):
                    column = str(sc["column"])
                for lv in decl.get("value", {}).get("levels", []):
                    clv = canonical_category_str(lv)
                    if clv not in categories:
                        categories.append(clv)

    if events is not None:
        for s_decl in events.get("series", []):
            if s_decl.get("id") == series_id:
                for lv in s_decl.get("value", {}).get("levels", []):
                    clv = canonical_category_str(lv)
                    if clv not in categories:
                        categories.append(clv)
        for rec in events.get("records", []):
            if rec.get("kind") == "series_event" and rec.get("series") == series_id:
                if rec.get("value") is not None:
                    clv = canonical_category_str(rec["value"])
                    if clv not in categories:
                        categories.append(clv)

    if occasion_levels is not None:
        categories = [canonical_category_str(c) for c in occasion_levels]

    if not categories and mantra_meta_iov is not None:
        if mantra_meta_iov.get("series_id") == series_id:
            if mantra_meta_iov.get("column"):
                column = str(mantra_meta_iov["column"])
            categories = [canonical_category_str(c) for c in mantra_meta_iov.get("categories", [])]
    elif mantra_meta_iov is not None and mantra_meta_iov.get("series_id") == series_id:
        if mantra_meta_iov.get("column") and data_binding is None:
            column = str(mantra_meta_iov["column"])

    return column, categories


def export_iov_block(
    re_block: RandomEffectBlockIR,
    individual_parameters: list[Any],
    events: dict[str, Any] | None,
    data_binding: dict[str, Any] | None,
    occasion_levels: list[str | int] | None,
    allow_lossy_iov: bool,
    mantra_meta_iov: dict[str, Any] | None,
    certificate_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Translate a MANTRA `RandomEffectLevel::Occasion(OccasionRule)` block to PharmPy IOV
    constructs (`Parameter`s, `NormalDistribution`/`JointNormalDistribution` slices across
    categories $c_1, \\dots, c_K$, before-ODE `Piecewise` selector assignments, and a symbol
    substitution map for `KAPPA_j`).

    Raises `ValueError` (after recording an `unsupported` entry in `certificate_entries`) if the
    block is `Period`/`Group`-level, lacks category levels, or requires lossy occasion lowering
    without `allow_lossy_iov=True`.
    """
    level = re_block.level
    if isinstance(level, dict) and ("period" in level or "group" in level):
        tier_name = "period" if "period" in level else "group"
        certificate_entries.append(
            {
                "construct": f"random_effects.{re_block.id}.level.{tier_name}",
                "class": "unsupported",
                "explanation": (
                    f"{tier_name}-level random-effect block {re_block.id!r} (issue #81) has no "
                    "PharmPy representation; PharmPy random variables only support 'iiv' and 'iov'"
                ),
            }
        )
        raise ValueError(
            f"unsupported random-effect level for block {re_block.id}: {tier_name}-level "
            "random effects have no PharmPy representation"
        )
    if not isinstance(level, dict) or set(level.keys()) != {"occasion"}:
        certificate_entries.append(
            {
                "construct": f"random_effects.{re_block.id}.level",
                "class": "unsupported",
                "explanation": f"unsupported random-effect level on block {re_block.id!r}: {level!r}",
            }
        )
        raise ValueError(f"unsupported random-effect level for block {re_block.id}: {level!r}")

    rule = level["occasion"]
    validate_occasion_rule(rule, re_block.id)

    if re_block.covariance_cholesky is not None:
        share = smallest_pivot_share(re_block.covariance_cholesky)
        if share < PIVOT_SHARE_FLOOR:
            certificate_entries.append(
                {
                    "construct": f"random_effects.{re_block.id}.covariance_cholesky",
                    "class": "unsupported",
                    "explanation": (
                        "the IOV covariance is declared by a Cholesky factor with a pivot that is "
                        f"{share:.3g} of its variance; PharmPy holds a covariance by its cells, "
                        f"which cannot represent that pivot (below {PIVOT_SHARE_FLOOR:g} of its variance)"
                    ),
                }
            )
            raise ValueError(
                f"unsupported covariance factor for IOV block {re_block.id}: a pivot is "
                f"{share:.3g} of its variance"
            )
        certificate_entries.append(
            {
                "construct": f"random_effects.{re_block.id}.covariance_cholesky",
                "class": "equivalent_rewrite",
                "explanation": (
                    "IOV covariance declared by its Cholesky factor exported as the cells of its "
                    f"product (smallest pivot {share:.3g} of its variance)"
                ),
            }
        )

    tkind = rule["trigger"]["kind"]
    smode = rule["sharing"]["mode"]
    pre_policy = rule["before_first_boundary"]
    missing_val = rule.get("missing_value")

    # Classify whether this rule maps directly to a dataset column (`series_change` with
    # `before_first_boundary == "reject"` and `missing_value in (None, "reject")`) or requires
    # lossy synthesized-OCC lowering.
    needs_lossy = False
    lossy_reason = ""
    translation_class = "exact"
    translation_explanation = ""
    column = "OCC"
    series_id = "occ"
    categories: list[str] = []
    synthesized_occ: dict[str, Any] | None = None

    if (
        tkind == "series_change"
        and pre_policy == "reject"
        and missing_val in (None, "reject")
    ):
        series_id = rule["trigger"]["series"]
        column, categories = _extract_series_categories_and_column(
            series_id, events, data_binding, occasion_levels, mantra_meta_iov
        )
        if smode == "pooled_by_key":
            if len(categories) < 2:
                certificate_entries.append(
                    {
                        "construct": f"random_effects.{re_block.id}.level.occasion",
                        "class": "unsupported",
                        "explanation": (
                            f"occasion-level block {re_block.id!r} triggers on series {series_id!r}, "
                            "which requires at least 2 declared occasion category levels via "
                            "`events`, `data_binding`, or `occasion_levels` to construct PharmPy's "
                            "Piecewise IOV AST"
                        ),
                    }
                )
                raise ValueError(
                    f"occasion-level block {re_block.id!r} on series {series_id!r} requires at least "
                    "2 occasion category levels via events, data_binding, or occasion_levels"
                )
            if events is not None:
                # Verify the schedule on the provided event stream as well
                resolve_population_occasion_schedule(rule, events)
            translation_class = "exact"
            translation_explanation = (
                f"occasion-level block {re_block.id!r} (series_change on {series_id!r}, "
                f"pooled_by_key, before_first_boundary: reject) mapped to PharmPy IOV over "
                f"column {column!r} with categories {categories}"
            )
        else:
            # smode == "independent" on series_change
            if events is None:
                certificate_entries.append(
                    {
                        "construct": f"random_effects.{re_block.id}.level.occasion",
                        "class": "unsupported",
                        "explanation": (
                            f"occasion-level block {re_block.id!r} declares `sharing: independent` "
                            f"on series_change ({series_id!r}); PharmPy's `Piecewise((eta_k, Eq({column}, c_k)))` "
                            "pools whenever a subject revisits a category, so `events` is required "
                            "to verify that no subject revisits a series value"
                        ),
                    }
                )
                raise ValueError(
                    f"occasion-level block {re_block.id!r} with independent sharing on "
                    f"series_change ({series_id!r}) requires `events` to verify non-revisitation"
                )
            sched_summary = resolve_population_occasion_schedule(rule, events)
            if not categories:
                categories = sched_summary["observed_series_levels"]
            if sched_summary["any_revisited"]:
                needs_lossy = True
                lossy_reason = (
                    f"at least one subject in `events` revisits an earlier value of series "
                    f"{series_id!r} under `sharing: independent`, which PharmPy's value-keyed "
                    f"`Eq({column}, c_k)` would pool unless lowered to a synthesized ordinal "
                    "occasion column"
                )
            else:
                if len(categories) < 2:
                    certificate_entries.append(
                        {
                            "construct": f"random_effects.{re_block.id}.level.occasion",
                            "class": "unsupported",
                            "explanation": (
                                f"occasion-level block {re_block.id!r} on series {series_id!r} "
                                f"has fewer than 2 categories ({categories})"
                            ),
                        }
                    )
                    raise ValueError(
                        f"occasion-level block {re_block.id!r} requires at least 2 occasion categories"
                    )
                translation_class = "equivalent_rewrite"
                translation_explanation = (
                    f"occasion-level block {re_block.id!r} (`series_change` on {series_id!r} with "
                    "`sharing: independent`) verified against `events` to have no revisited series "
                    f"values per subject; rewritten to value-keyed PharmPy IOV on column {column!r} "
                    f"over categories {categories}"
                )
    else:
        needs_lossy = True
        reasons: list[str] = []
        if tkind != "series_change":
            reasons.append(f"trigger is {tkind!r} rather than 'series_change'")
        if pre_policy != "reject":
            reasons.append(f"before_first_boundary is {pre_policy!r} rather than 'reject'")
        if missing_val == "as_level":
            reasons.append("missing_value is 'as_level'")
        lossy_reason = (
            f"occasion-level block {re_block.id!r} ({'; '.join(reasons)}) has no direct PharmPy "
            "dataset-column representation without lowering the event stream's resolved occasion "
            "schedule to a synthesized OCC column"
        )

    if needs_lossy:
        if not allow_lossy_iov:
            certificate_entries.append(
                {
                    "construct": f"random_effects.{re_block.id}.level.occasion",
                    "class": "unsupported",
                    "explanation": (
                        f"{lossy_reason}; pass allow_lossy_iov=True (or --allow-lossy-iov) with "
                        "`events` to opt into lossy synthesized-OCC lowering"
                    ),
                }
            )
            raise ValueError(
                f"unsupported occasion rule on block {re_block.id}: {lossy_reason} "
                "(pass allow_lossy_iov=True with events to opt in)"
            )
        if events is None:
            certificate_entries.append(
                {
                    "construct": f"random_effects.{re_block.id}.level.occasion",
                    "class": "unsupported",
                    "explanation": (
                        f"allow_lossy_iov=True on block {re_block.id!r} requires `events` "
                        "(`mantra.events/v1alpha5`) to resolve each subject's occasion schedule "
                        "and synthesize OCC = 1..K_max"
                    ),
                }
            )
            raise ValueError(
                f"allow_lossy_iov=True on block {re_block.id} requires `events` to resolve the "
                "occasion schedule"
            )
        column = "OCC"
        series_id = "occ"
        sched_summary = resolve_population_occasion_schedule(
            rule, events, synthesized_series_id=series_id
        )
        k_max = sched_summary["k_max"]
        if k_max < 2:
            certificate_entries.append(
                {
                    "construct": f"random_effects.{re_block.id}.level.occasion",
                    "class": "unsupported",
                    "explanation": (
                        f"resolved occasion schedule for block {re_block.id!r} has K_max = {k_max} < 2 "
                        "occasion groups across all subjects; PharmPy IOV requires at least 2 occasions"
                    ),
                }
            )
            raise ValueError(
                f"resolved occasion schedule for block {re_block.id} has K_max = {k_max} < 2"
            )
        categories = sched_summary["synthesized_categories"]
        synthesized_occ = {
            "column": column,
            "series_id": series_id,
            "k_max": k_max,
            "categories": categories,
            "original_rule": copy.deepcopy(rule),
            "subject_group_counts": {
                subj: len(s["groups"]) for subj, s in sched_summary["subjects"].items()
            },
            "lowered_events": sched_summary["lowered_events"],
        }
        translation_class = "lossy"
        translation_explanation = (
            f"{lossy_reason}; lowered with caller opt-in (allow_lossy_iov=True) against `events` "
            f"to synthesized column {column!r} with K_max = {k_max} categories {categories}"
        )

    certificate_entries.append(
        {
            "construct": f"random_effects.{re_block.id}.level.occasion",
            "class": translation_class,
            "explanation": translation_explanation,
        }
    )

    # Build covariance parameters and K slices of NormalDistribution / JointNormalDistribution
    effects = re_block.effects
    cov = re_block.covariance
    n_effects = len(effects)
    if re_block.structure is not None:
        certificate_entries.append(
            {
                "construct": f"random_effects.{re_block.id}.structure",
                "class": "unsupported",
                "explanation": (
                    f"random-effect block {re_block.id!r} declares a covariance structure, which is "
                    "supported on the subject-level block only (issue #34); hold off-diagonal Pi "
                    "cells via held_parameter_request covariance_cell targets (issue #325)"
                ),
            }
        )
        raise ValueError(
            f"random-effect block {re_block.id} declares a covariance structure, which is "
            "supported on the subject-level block only (issue #34)"
        )
    groups = [effects]
    if n_effects > 1:
        certificate_entries.append(
            {
                "construct": f"random_effects.{re_block.id}.dense",
                "class": "equivalent_rewrite",
                "explanation": (
                    "IOV block mapped to JointNormalDistribution(level='iov') "
                    "with a shared covariance parameter for every cell across all occasion slices"
                ),
            }
        )
    else:
        certificate_entries.append(
            {
                "construct": f"random_effects.{re_block.id}.diagonal",
                "class": "exact",
                "explanation": (
                    "single IOV effect mapped to NormalDistribution(level='iov') slices sharing "
                    "one variance parameter across occasions"
                ),
            }
        )

    position = {eff: i for i, eff in enumerate(effects)}
    fixed = {frozenset(pair) for pair in re_block.fixed_covariances}
    if fixed:
        certificate_entries.append(
            {
                "construct": f"random_effects.{re_block.id}.fix",
                "class": "exact",
                "explanation": (
                    "held IOV covariance cells (issues #199, #209) mapped to PharmPy "
                    "Parameter(fix=True) on each cell's shared covariance parameter"
                ),
            }
        )

    param_objects: list[Parameter] = []
    rv_distributions: list[Any] = []
    omega_names: dict[tuple[str, str, str], str | None] = {}
    group_of = {eff: g for g, grp in enumerate(groups) for eff in grp}
    for eff in effects:
        for other in effects:
            if group_of[eff] != group_of[other]:
                omega_names[(re_block.id, eff, other)] = None

    # Create the shared Pi covariance parameters once
    group_var_matrices: list[tuple[list[str], sympy.Expr | sympy.Matrix]] = []
    for grp in groups:
        if len(grp) == 1:
            eff = grp[0]
            omega_name = f"OMEGA_IOV_{eff}"
            omega_names[(re_block.id, eff, eff)] = omega_name
            param_objects.append(
                make_parameter(
                    name=omega_name,
                    init=cov[position[eff]][position[eff]],
                    lower=0.0,
                    fix=frozenset((eff,)) in fixed,
                )
            )
            group_var_matrices.append((grp, sympy.Symbol(omega_name)))
        else:
            var_matrix_rows = []
            for i, first in enumerate(grp):
                row_symbs = []
                for j, second in enumerate(grp):
                    a, b = position[first], position[second]
                    if i == j:
                        p_name = f"OMEGA_IOV_{first}"
                        param_objects.append(
                            make_parameter(
                                name=p_name,
                                init=cov[a][a],
                                lower=0.0,
                                fix=frozenset((first,)) in fixed,
                            )
                        )
                    elif i < j:
                        p_name = f"OMEGA_IOV_{first}_{second}"
                        param_objects.append(
                            make_parameter(
                                name=p_name,
                                init=cov[a][b],
                                fix=frozenset((first, second)) in fixed,
                            )
                        )
                    else:
                        p_name = f"OMEGA_IOV_{second}_{first}"
                    omega_names[(re_block.id, first, second)] = p_name
                    row_symbs.append(sympy.Symbol(p_name))
                var_matrix_rows.append(row_symbs)
            group_var_matrices.append((grp, sympy.Matrix(var_matrix_rows)))

    # Emit K slices (one per occasion category k = 1..K) in `rv_distributions`
    eta_slice_names: dict[str, list[str]] = {eff: [] for eff in effects}
    for k_idx in range(1, len(categories) + 1):
        for grp, var_spec in group_var_matrices:
            slice_names = [f"ETA_IOV_{eff}_{k_idx}" for eff in grp]
            for eff, s_name in zip(grp, slice_names):
                eta_slice_names[eff].append(s_name)
            if len(grp) == 1:
                rv_distributions.append(
                    NormalDistribution.create(slice_names[0], "iov", 0, var_spec)
                )
            else:
                rv_distributions.append(
                    JointNormalDistribution.create(
                        slice_names, "iov", [0] * len(grp), var_spec
                    )
                )

    # Build Piecewise before_odes statements following PharmPy's add_iov convention
    occ_sym = sympy.Symbol(column)
    before_ode_statements: list[Assignment] = []
    effect_helper_symbols: dict[str, str] = {}
    for eff_idx, eff in enumerate(effects, start=1):
        helper_name = f"IOV_{eff}"
        helper_sym = sympy.Symbol(helper_name)
        effect_helper_symbols[eff] = helper_name
        before_ode_statements.append(Assignment.create(helper_sym, sympy.Integer(0)))
        branches = [
            (
                sympy.Symbol(eta_slice_names[eff][k_idx]),
                sympy.Eq(category_sympy_literal(cat_str), occ_sym),
            )
            for k_idx, cat_str in enumerate(categories)
        ]
        before_ode_statements.append(
            Assignment.create(helper_sym, sympy.Piecewise(*branches))
        )

    effective_rule = (
        {
            "trigger": {"kind": "series_change", "series": series_id},
            "sharing": {
                "mode": "pooled_by_key",
                "key": {"source": "series_value", "series": series_id},
            },
            "before_first_boundary": "reject",
        }
        if needs_lossy
        else rule
    )
    occasion_binding = build_occasion_binding_contract(
        column=column,
        series_id=series_id,
        categories=categories,
        rule=effective_rule,
        synthesized_occ=synthesized_occ,
    )

    meta_iov = {
        "block_id": re_block.id,
        "effects": list(effects),
        "column": column,
        "series_id": series_id,
        "categories": list(categories),
        "rule": copy.deepcopy(effective_rule),
        "covariance_cholesky": re_block.covariance_cholesky,
        "covariance_declared": re_block.covariance_declared,
    }

    return {
        "parameters": param_objects,
        "rv_distributions": rv_distributions,
        "before_ode_statements": before_ode_statements,
        "effect_helper_symbols": effect_helper_symbols,
        "omega_names": omega_names,
        "column": column,
        "categories": categories,
        "occasion_binding": occasion_binding,
        "meta_iov": meta_iov,
        "lossy_approved": bool(needs_lossy and allow_lossy_iov),
    }


def _extract_eq_column_and_category(
    cond: Any,
) -> tuple[str, str] | None:
    """Extract `(column_name, category_str)` from `Eq(OCC, cat)` or `Eq(cat, OCC)`."""
    if not isinstance(cond, sympy.Eq):
        return None
    lhs, rhs = cond.lhs, cond.rhs
    if lhs.is_Symbol and (rhs.is_Number or rhs.is_Symbol):
        # If one side is a number, the other is the column symbol
        if rhs.is_Number and not lhs.is_Number:
            return str(lhs), canonical_category_str(rhs)
        if lhs.is_Number and not rhs.is_Number:
            return str(rhs), canonical_category_str(lhs)
        # Both are symbols: by PharmPy convention Eq(cat, Symbol(occ)) or Eq(Symbol(occ), cat)
        return str(rhs), canonical_category_str(lhs)
    if rhs.is_Symbol and lhs.is_Number:
        return str(rhs), canonical_category_str(lhs)
    return None


def strip_zeroed_iov_piecewise(
    before_ode_statements: list[Any],
) -> tuple[list[Any], dict[sympy.Symbol, sympy.Expr]]:
    """Collapse residual `IOV_i = Piecewise((0, Eq(OCC, c_1)), ...)` statements left behind by
    `pharmpy.modeling.remove_iov(model)` so that `ETAI_i = ETA_X + IOV_i` folds cleanly back to
    `ETA_X`.
    """
    zero_helpers: set[sympy.Symbol] = set()
    for stmt in before_ode_statements:
        if not (hasattr(stmt, "symbol") and hasattr(stmt, "expression")):
            continue
        sym = stmt.symbol._sympy_() if hasattr(stmt.symbol, "_sympy_") else stmt.symbol
        expr = stmt.expression._sympy_() if hasattr(stmt.expression, "_sympy_") else stmt.expression
        if isinstance(expr, sympy.Piecewise) and all(val == 0 for val, _ in expr.args):
            zero_helpers.add(sym)

    if not zero_helpers:
        return before_ode_statements, {}

    kept_after_zero: list[Any] = []
    for stmt in before_ode_statements:
        if not (hasattr(stmt, "symbol") and hasattr(stmt, "expression")):
            kept_after_zero.append(stmt)
            continue
        sym = stmt.symbol._sympy_() if hasattr(stmt.symbol, "_sympy_") else stmt.symbol
        if sym in zero_helpers:
            continue
        kept_after_zero.append(stmt)

    zero_subs = {h: sympy.Integer(0) for h in zero_helpers}
    alias_subs: dict[sympy.Symbol, sympy.Expr] = {}
    cleaned: list[Any] = []
    for stmt in kept_after_zero:
        if not (hasattr(stmt, "symbol") and hasattr(stmt, "expression")):
            cleaned.append(stmt)
            continue
        sym = stmt.symbol._sympy_() if hasattr(stmt.symbol, "_sympy_") else stmt.symbol
        expr = stmt.expression._sympy_() if hasattr(stmt.expression, "_sympy_") else stmt.expression
        subbed = sympy.simplify(expr.subs(zero_subs).subs(alias_subs))
        # PharmPy's `ETAI1 = ETA_1 + IOV_1` becomes `ETAI1 = ETA_1` after `IOV_1 -> 0`
        if sym.name.startswith("ETAI") and subbed.is_Symbol:
            alias_subs[sym] = subbed
            continue
        cleaned.append(Assignment.create(sym, subbed))

    return cleaned, {**zero_subs, **alias_subs}


def fold_occasion_indicators(statements: list[Any], iov_etas: set[str]) -> list[Any]:
    """`KPCL = ETA4*VIS3 + ETA5*VIS8`, with `VIS3` one where `VISI` is 3 and zero elsewhere (the
    usual NONMEM coding), rewritten as the selector `Piecewise((ETA4, Eq(VISI, 3)), (ETA5, Eq(VISI, 8)))`
    that `reconstruct_iov_from_pharmpy` reads. Any other shape is left as it is.

    The two differ only at a level no indicator names, where the source's effect is zero and MANTRA's
    data binding refuses the unlisted level.
    """
    from .accounting import single_assignments, to_sympy

    pairs = [(to_sympy(s.symbol), to_sympy(s.expression)) for s in statements]
    folded = single_assignments(pairs)
    indicators: dict[sympy.Expr, sympy.Expr] = {}
    for symbol, expression in folded:
        if (
            isinstance(expression, sympy.Piecewise)
            and len(expression.args) == 2
            and expression.args[0][0] == 1
            and expression.args[1] == (0, True)
            and isinstance(expression.args[0][1], sympy.Eq)
        ):
            indicators[symbol] = expression.args[0][1]
    if not indicators:
        return statements
    changed = False
    result = []
    for symbol, expression in folded:
        reads = {s for s in expression.free_symbols if s.name in iov_etas}
        if reads and isinstance(expression, sympy.Add):
            branches = []
            for term in expression.args:
                eta = [f for f in term.args if f in reads] if isinstance(term, sympy.Mul) else []
                flag = [f for f in term.args if f in indicators] if isinstance(term, sympy.Mul) else []
                if len(eta) == len(flag) == 1 and len(term.args) == 2:
                    branches.append((eta[0], indicators[flag[0]]))
            if len(branches) == len(expression.args):
                branches.sort(key=lambda b: sympy.default_sort_key(b[1]))
                expression = sympy.Piecewise(*branches, evaluate=False)
                changed = True
        result.append((symbol, expression))
    if not changed:
        return statements
    still_read = set().union(*(e.free_symbols for _, e in result))
    return [Assignment.create(s, e) for s, e in result if s not in indicators or s in still_read]


def reconstruct_iov_from_pharmpy(
    model: Model,
    before_ode_statements: list[Any],
    mantra_meta: dict[str, Any],
    certificate_entries: list[dict[str, Any]],
    source_map: dict[str, Any],
) -> dict[str, Any] | None:
    """Reconstruct a MANTRA occasion-level `RandomEffectBlockIR` and `occasion_binding` contract
    from `model.random_variables.iov` and the `Piecewise` selector statements in
    `before_ode_statements` (RQ1, RQ2, RQ4).

    Returns `None` when `model.random_variables.iov` is empty.
    """
    if not hasattr(model, "random_variables") or not model.random_variables.iov:
        return None

    iov_rvs = model.random_variables.iov

    def _unsupported(explanation: str) -> ValueError:
        certificate_entries.append(
            {
                "construct": "random_variables.iov",
                "class": "unsupported",
                "explanation": explanation,
            }
        )
        return ValueError(f"unsupported inter-occasion variability: {explanation}")

    # 1. Group distributions in `iov_rvs` by their symbolic variance/covariance signature.
    # In PharmPy (`add_iov` modes disjoint, joint, explicit, same-as-iiv), each subgroup g has
    # K >= 2 identically parameterized distributions (one per occasion slice k = 1..K).
    sig_groups: list[tuple[Any, list[Any]]] = []
    sig_index: dict[Any, int] = {}
    for dist in iov_rvs:
        if isinstance(dist, NormalDistribution):
            var_sym = dist.variance._sympy_() if hasattr(dist.variance, "_sympy_") else dist.variance
            sig = ("normal", str(var_sym))
        elif isinstance(dist, JointNormalDistribution):
            n_e = len(dist.names)
            cells = tuple(
                str(
                    dist.variance[r, c]._sympy_()
                    if hasattr(dist.variance[r, c], "_sympy_")
                    else dist.variance[r, c]
                )
                for r in range(n_e)
                for c in range(n_e)
            )
            sig = ("joint", n_e, cells)
        else:
            raise _unsupported(f"unsupported IOV distribution type: {type(dist).__name__}")

        if sig in sig_index:
            sig_groups[sig_index[sig]][1].append(dist)
        else:
            sig_index[sig] = len(sig_groups)
            sig_groups.append((sig, [dist]))

    slice_counts = {len(dists) for _, dists in sig_groups}
    if len(slice_counts) != 1:
        raise _unsupported(
            "IOV distributions do not share a uniform occasion slice count K across groups "
            f"(found slice counts {sorted(slice_counts)}); non-SAME per-occasion variances "
            "are not an occasion-level block"
        )
    k_slices = next(iter(slice_counts))
    if k_slices < 2:
        raise _unsupported(
            f"IOV random variables declare only {k_slices} occasion slice; at least 2 occasion "
            "slices sharing a SAME variance/covariance parameter are required"
        )

    # 2. Inspect `before_ode_statements` to locate Piecewise assignments over `iov_rvs.names`.
    iov_eta_set = set(iov_rvs.names)
    # Track `lhs_sym -> Piecewise` for statements whose branches select IOV etas
    piecewise_by_lhs: dict[sympy.Symbol, sympy.Piecewise] = {}
    init_zero_lhs: set[sympy.Symbol] = set()
    non_iov_statements: list[Any] = []

    for stmt in before_ode_statements:
        if not (hasattr(stmt, "symbol") and hasattr(stmt, "expression")):
            non_iov_statements.append(stmt)
            continue
        lhs = stmt.symbol._sympy_() if hasattr(stmt.symbol, "_sympy_") else stmt.symbol
        rhs = stmt.expression._sympy_() if hasattr(stmt.expression, "_sympy_") else stmt.expression
        if rhs == 0 and lhs.name.startswith("IOV_"):
            init_zero_lhs.add(lhs)
            continue
        if isinstance(rhs, sympy.Piecewise):
            branch_syms = {
                str(val) for val, _ in rhs.args if isinstance(val, sympy.Symbol)
            }
            if branch_syms & iov_eta_set:
                piecewise_by_lhs[lhs] = rhs
                continue
        non_iov_statements.append(stmt)

    if not piecewise_by_lhs:
        raise _unsupported(
            "model declares `random_variables.iov` but has no `Piecewise` occasion selector "
            "assignments in `before_odes`"
        )

    # Validate that every Piecewise selector uses the same occasion column and the same K categories
    occ_column: str | None = None
    categories: list[str] | None = None
    eta_tuple_to_lhs: dict[tuple[str, ...], sympy.Symbol] = {}

    for lhs, pw in piecewise_by_lhs.items():
        if len(pw.args) != k_slices:
            raise _unsupported(
                f"Piecewise selector for {lhs} has {len(pw.args)} branches, but `random_variables.iov` "
                f"has {k_slices} occasion slices"
            )
        pw_cats: list[str] = []
        pw_etas: list[str] = []
        for val, cond in pw.args:
            if not isinstance(val, sympy.Symbol) or str(val) not in iov_eta_set:
                raise _unsupported(
                    f"Piecewise branch on {lhs} selects {val!r}, which is not a declared IOV random variable"
                )
            parsed = _extract_eq_column_and_category(cond)
            if parsed is None:
                raise _unsupported(
                    f"Piecewise branch on {lhs} has unsupported condition {cond!r}; expected Eq(OCC, level)"
                )
            col_name, cat_str = parsed
            if occ_column is None:
                occ_column = col_name
            elif occ_column != col_name:
                raise _unsupported(
                    f"Piecewise IOV selectors read multiple occasion columns ({occ_column!r} and {col_name!r})"
                )
            pw_cats.append(cat_str)
            pw_etas.append(str(val))
        if categories is None:
            categories = pw_cats
        elif categories != pw_cats:
            raise _unsupported(
                f"Piecewise IOV selectors have mismatched category sequences ({categories} vs {pw_cats})"
            )
        eta_tuple_to_lhs[tuple(pw_etas)] = lhs

    assert occ_column is not None and categories is not None

    # 3. Match the K slices of each distribution group against the Piecewise branch etas
    meta_iov = mantra_meta.get("iov") or {}
    meta_effects: list[str] = meta_iov.get("effects", [])
    block_id = meta_iov.get("block_id", "IOV")
    total_arity = sum(len(dists[0].names) for _, dists in sig_groups)
    use_meta_effects = len(meta_effects) == total_arity

    # Map `IOV_i -> paired ETA_X` from `ETAIi = ETA_X + IOV_i` statements when present
    paired_eta_by_lhs: dict[sympy.Symbol, str] = {}
    for stmt in non_iov_statements:
        if not (hasattr(stmt, "symbol") and hasattr(stmt, "expression")):
            continue
        sym = stmt.symbol._sympy_() if hasattr(stmt.symbol, "_sympy_") else stmt.symbol
        expr = stmt.expression._sympy_() if hasattr(stmt.expression, "_sympy_") else stmt.expression
        if sym.name.startswith("ETAI") and isinstance(expr, sympy.Add) and len(expr.args) == 2:
            a0, a1 = expr.args
            if a0 in piecewise_by_lhs and a1.is_Symbol:
                paired_eta_by_lhs[a0] = str(a1)
            elif a1 in piecewise_by_lhs and a0.is_Symbol:
                paired_eta_by_lhs[a1] = str(a0)

    effect_names: list[str] = []
    structure_groups: list[list[str]] = []
    cov_blocks: list[list[list[float]]] = []
    fixed_covariances: list[tuple[str, str]] = []
    iov_param_names: set[str] = set()
    omega_names: dict[tuple[str, str, str], str | None] = {}
    symbol_types: dict[str, Any] = {}
    lhs_to_effect_sym: dict[sympy.Symbol, sympy.Symbol] = {}

    effect_counter = 0
    for sig, dists in sig_groups:
        first_dist = dists[0]
        arity = len(first_dist.names)
        grp_effects: list[str] = []
        for pos in range(arity):
            slice_tuple = tuple(dists[k].names[pos] for k in range(k_slices))
            if slice_tuple not in eta_tuple_to_lhs:
                raise _unsupported(
                    f"IOV random-variable slice sequence {list(slice_tuple)} is not matched by any "
                    "Piecewise selector in `before_odes`"
                )
            lhs_sym = eta_tuple_to_lhs[slice_tuple]
            if use_meta_effects:
                eff_name = meta_effects[effect_counter]
            elif lhs_sym.name.startswith("IOV_") and len(lhs_sym.name) > 4 and not lhs_sym.name[4:].isdigit():
                eff_name = lhs_sym.name[4:]
            elif lhs_sym in paired_eta_by_lhs:
                paired_name = paired_eta_by_lhs[lhs_sym]
                if paired_name.startswith("ETA_"):
                    eff_name = f"KAPPA_{paired_name[4:]}"
                else:
                    eff_name = f"KAPPA_{paired_name}"
            else:
                eff_name = f"KAPPA_{lhs_sym.name}"
            effect_counter += 1
            grp_effects.append(eff_name)
            effect_names.append(eff_name)
            symbol_types[eff_name] = "random_effect"
            source_map["random_effects"][eff_name] = eff_name
            lhs_to_effect_sym[lhs_sym] = sympy.Symbol(eff_name)

        structure_groups.append(grp_effects)
        if isinstance(first_dist, NormalDistribution):
            eff_name = grp_effects[0]
            var_expr = (
                first_dist.variance._sympy_()
                if hasattr(first_dist.variance, "_sympy_")
                else first_dist.variance
            )
            cov_val = 0.0
            if hasattr(var_expr, "name") and var_expr.name in model.parameters:
                p_obj = model.parameters[var_expr.name]
                cov_val = float(p_obj.init)
                iov_param_names.add(var_expr.name)
                if p_obj.fix:
                    fixed_covariances.append((eff_name, eff_name))
                symbol_types[var_expr.name] = {
                    "op": "omega",
                    "block": block_id,
                    "row": eff_name,
                    "col": eff_name,
                    "form": "variance",
                }
                omega_names[(block_id, eff_name, eff_name)] = var_expr.name
            elif isinstance(var_expr, (int, float)) or getattr(var_expr, "is_Number", False):
                cov_val = float(var_expr)
            cov_blocks.append([[cov_val]])
        else:
            mat: list[list[float]] = []
            for r in range(arity):
                row_vals: list[float] = []
                for c in range(arity):
                    elem = first_dist.variance[r, c]
                    elem_sym = elem._sympy_() if hasattr(elem, "_sympy_") else elem
                    val = 0.0
                    if hasattr(elem_sym, "name") and elem_sym.name in model.parameters:
                        p_obj = model.parameters[elem_sym.name]
                        val = float(p_obj.init)
                        iov_param_names.add(elem_sym.name)
                        if p_obj.fix and r <= c:
                            fixed_covariances.append((grp_effects[r], grp_effects[c]))
                        symbol_types.setdefault(
                            elem_sym.name,
                            {
                                "op": "omega",
                                "block": block_id,
                                "row": grp_effects[r],
                                "col": grp_effects[c],
                                "form": "variance",
                            },
                        )
                        omega_names[(block_id, grp_effects[r], grp_effects[c])] = elem_sym.name
                    elif isinstance(elem_sym, (int, float)) or getattr(elem_sym, "is_Number", False):
                        val = float(elem_sym)
                    row_vals.append(val)
                mat.append(row_vals)
            cov_blocks.append(mat)

    if len(eta_tuple_to_lhs) != len(effect_names):
        raise _unsupported(
            "not all Piecewise IOV selector statements match a declared IOV distribution slice"
        )

    # Assemble full r x r covariance matrix
    n_total = len(effect_names)
    full_cov = [[0.0] * n_total for _ in range(n_total)]
    offset = 0
    for grp, mat in zip(structure_groups, cov_blocks):
        size = len(grp)
        for r in range(size):
            for c in range(size):
                full_cov[offset + r][offset + c] = mat[r][c]
        offset += size

    for eff_a in effect_names:
        for eff_b in effect_names:
            omega_names.setdefault((block_id, eff_a, eff_b), None)

    # In MANTRA (`issue #34`), `RandomEffectBlock.structure` is supported on the subject-level
    # block only; on an occasion-level block (`Pi`), zero cross-group covariances from disjoint
    # PharmPy IOV distributions are represented in `full_cov` as `0.0` and held via companion
    # `held_parameter_request` `covariance_cell` targets (`issue #325`).
    if len(structure_groups) > 1:
        fixed_var_effects = {a for a, b in fixed_covariances if a == b}
        for g1_idx, grp_a in enumerate(structure_groups):
            for grp_b in structure_groups[g1_idx + 1 :]:
                for eff_a in grp_a:
                    for eff_b in grp_b:
                        if eff_a not in fixed_var_effects and eff_b not in fixed_var_effects:
                            fixed_covariances.append((eff_a, eff_b))
        certificate_entries.append(
            {
                "construct": f"random_effects.{block_id}.disjoint_groups",
                "class": "equivalent_rewrite",
                "explanation": (
                    f"disjoint PharmPy IOV distribution groups {structure_groups} merged into "
                    f"occasion-level block {block_id!r} with zero cross-group covariances held "
                    "via companion held_parameter_request covariance_cell targets (issues #34, #325)"
                ),
            }
        )

    structure: list[list[str]] | None = None

    # Fold `IOV_i` and `ETAI_i = ETA_X + IOV_i` helper statements into subsequent individual
    # parameter expressions so reconstructed individual parameters read `ETA_X + KAPPA_i` directly
    helper_subs: dict[sympy.Symbol, sympy.Expr] = dict(lhs_to_effect_sym)
    remaining_before_odes: list[Any] = []
    for stmt in non_iov_statements:
        if not (hasattr(stmt, "symbol") and hasattr(stmt, "expression")):
            remaining_before_odes.append(stmt)
            continue
        sym = stmt.symbol._sympy_() if hasattr(stmt.symbol, "_sympy_") else stmt.symbol
        expr = stmt.expression._sympy_() if hasattr(stmt.expression, "_sympy_") else stmt.expression
        subbed = expr.subs(helper_subs)
        # PharmPy's `add_iov` emits `ETAI1 = ETA_1 + IOV_1`; inline `ETAI1` into downstream
        # individual parameter expressions unless `ETAI1` was itself an authored individual parameter
        authored_indivs = set((mantra_meta.get("indiv_units") or {}).keys())
        if sym.name.startswith("ETAI") and sym.name not in authored_indivs:
            helper_subs[sym] = subbed
            continue
        remaining_before_odes.append(Assignment.create(sym, subbed))

    # Build OccasionRule and occasion_binding contract
    series_id = meta_iov.get("series_id") or occ_column.lower()
    rule: dict[str, Any] = meta_iov.get("rule") or {
        "trigger": {
            "kind": "series_change",
            "series": series_id,
        },
        "sharing": {
            "mode": "pooled_by_key",
            "key": {
                "source": "series_value",
                "series": series_id,
            },
        },
        "before_first_boundary": "reject",
    }

    factor = meta_iov.get("covariance_cholesky")
    cov_declared = True
    if factor is not None and structure is None and len(factor) == n_total:
        prod = covariance_from_lower(factor)
        if same_covariance(prod, full_cov):
            cov_declared = bool(meta_iov.get("covariance_declared", False))
        else:
            factor = None

    iov_block = RandomEffectBlockIR(
        id=block_id,
        effects=effect_names,
        covariance=full_cov,
        level={"occasion": rule},
        covariance_cholesky=factor,
        covariance_declared=cov_declared,
        structure=structure,
        fixed_covariances=fixed_covariances,
    )

    occasion_binding = build_occasion_binding_contract(
        column=occ_column,
        series_id=series_id,
        categories=categories,
        rule=rule,
    )

    certificate_entries.append(
        {
            "construct": f"random_effects.{block_id}.level.occasion",
            "class": "exact",
            "explanation": (
                f"reconstructed occasion-level random-effect block {block_id!r} with effects "
                f"{effect_names} and K = {k_slices} occasion slices on column {occ_column!r} "
                f"(categories {categories}) into series_change rule on {series_id!r}"
            ),
        }
    )

    return {
        "block": iov_block,
        "iov_param_names": iov_param_names,
        "omega_names": omega_names,
        "symbol_types": symbol_types,
        "before_ode_statements": remaining_before_odes,
        "occasion_binding": occasion_binding,
        # Which source random variables each effect stands for, one per occasion level.
        "slices": {str(lhs_to_effect_sym[lhs]): list(etas) for etas, lhs in eta_tuple_to_lhs.items()},
    }
