from __future__ import annotations

import pytest

from attackweaver.coverage_protocol import (
    CoverageProtocolError,
    validate_evidence_bound_coverage,
)


def test_coverage_validator_requires_exact_grounded_step_partition():
    result = validate_evidence_bound_coverage(
        {
            "covered": False,
            "covered_steps": ["download"],
            "missing_steps": ["execute"],
        },
        report_step_ids=("download", "execute"),
        support_edge_ids_by_step={"download": ("edge-1",)},
        allowed_edge_ids=("edge-1", "edge-2"),
    )
    assert result.covered is False
    assert result.covered_steps == ("download",)
    assert result.missing_steps == ("execute",)


@pytest.mark.parametrize(
    "payload,support,match",
    [
        (
            {
                "covered": True,
                "covered_steps": ["fabricated"],
                "missing_steps": [],
            },
            {"download": ("edge-1",)},
            "exactly partition",
        ),
        (
            {
                "covered": True,
                "covered_steps": ["download", "execute"],
                "missing_steps": [],
            },
            {"download": ("edge-1",)},
            "disagrees",
        ),
        (
            {
                "covered": True,
                "covered_steps": ["download", "execute"],
                "missing_steps": [],
            },
            {"download": ("edge-1",), "execute": ("invented",)},
            "non-path edge",
        ),
    ],
)
def test_coverage_validator_rejects_fabricated_or_unsupported_claims(
    payload, support, match
):
    with pytest.raises(CoverageProtocolError, match=match):
        validate_evidence_bound_coverage(
            payload,
            report_step_ids=("download", "execute"),
            support_edge_ids_by_step=support,
            allowed_edge_ids=("edge-1", "edge-2"),
        )
