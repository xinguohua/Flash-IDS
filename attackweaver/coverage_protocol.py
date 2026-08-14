"""Evidence-bound validation for structured coverage decisions."""

from __future__ import annotations

from typing import Mapping, Sequence

from .reasoning import CoverageDecision


class CoverageProtocolError(ValueError):
    """Raised when a coverage response is not bound to declared evidence."""


def _unique_text(values: object, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or not all(
        isinstance(value, str) and value for value in values
    ):
        raise CoverageProtocolError(f"{field_name} must be a string array")
    result = tuple(values)
    if len(result) != len(set(result)):
        raise CoverageProtocolError(f"{field_name} must not contain duplicates")
    return result


def validate_evidence_bound_coverage(
    payload: Mapping[str, object],
    *,
    report_step_ids: Sequence[str],
    support_edge_ids_by_step: Mapping[str, Sequence[str]],
    allowed_edge_ids: Sequence[str],
) -> CoverageDecision:
    """Validate an exact report-step partition and every evidence citation.

    ``support_edge_ids_by_step`` is the trusted binding constructed from the
    supplied grounded paths.  A model response cannot introduce a report step
    or turn an unsupported step into a covered one.
    """

    if not isinstance(payload, Mapping) or set(payload) != {
        "covered",
        "covered_steps",
        "missing_steps",
    }:
        raise CoverageProtocolError("coverage response has an invalid schema")
    covered = payload["covered"]
    if not isinstance(covered, bool):
        raise CoverageProtocolError("covered must be a JSON boolean")

    steps = _unique_text(report_step_ids, field_name="report_step_ids")
    if not steps:
        raise CoverageProtocolError("report_step_ids must not be empty")
    allowed = set(_unique_text(allowed_edge_ids, field_name="allowed_edge_ids"))
    if not isinstance(support_edge_ids_by_step, Mapping):
        raise CoverageProtocolError("support_edge_ids_by_step must be an object")
    unknown_support_steps = set(support_edge_ids_by_step).difference(steps)
    if unknown_support_steps:
        raise CoverageProtocolError(
            "support contains unknown report steps: "
            + ", ".join(sorted(unknown_support_steps))
        )
    for step, edge_ids in support_edge_ids_by_step.items():
        support = _unique_text(
            edge_ids,
            field_name=f"support_edge_ids_by_step[{step!r}]",
        )
        if not support:
            raise CoverageProtocolError(
                f"covered report step {step!r} must cite at least one edge"
            )
        unknown_edges = set(support).difference(allowed)
        if unknown_edges:
            raise CoverageProtocolError(
                f"report step {step!r} cites non-path edge IDs: "
                + ", ".join(sorted(unknown_edges))
            )

    covered_steps = _unique_text(
        payload["covered_steps"], field_name="covered_steps"
    )
    missing_steps = _unique_text(
        payload["missing_steps"], field_name="missing_steps"
    )
    if set(covered_steps).intersection(missing_steps):
        raise CoverageProtocolError("covered and missing steps must be disjoint")
    if set(covered_steps).union(missing_steps) != set(steps):
        raise CoverageProtocolError(
            "covered and missing steps must exactly partition report_step_ids"
        )
    expected_covered = tuple(step for step in steps if step in support_edge_ids_by_step)
    expected_missing = tuple(step for step in steps if step not in support_edge_ids_by_step)
    if covered_steps != expected_covered or missing_steps != expected_missing:
        raise CoverageProtocolError(
            "coverage response disagrees with the grounded step/evidence binding"
        )
    if covered != (not expected_missing):
        raise CoverageProtocolError(
            "covered must be true exactly when no report steps are missing"
        )
    return CoverageDecision(covered, covered_steps, missing_steps)


__all__ = ["CoverageProtocolError", "validate_evidence_bound_coverage"]
