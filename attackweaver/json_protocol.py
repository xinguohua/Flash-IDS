"""Shared strict-JSON parsing for model-facing protocol boundaries."""

from __future__ import annotations

import json
from typing import Mapping, Sequence


class StrictJSONObjectError(ValueError):
    """Raised when text is not exactly one duplicate-free JSON object."""


def parse_strict_json_object(text: str) -> Mapping[str, object]:
    """Parse one JSON object while rejecting duplicate member names.

    The standard :func:`json.loads` silently keeps the last value for a
    duplicate key.  That is unsafe at a model-output boundary because a payload
    can then have two different apparent meanings depending on the parser.
    """

    if not isinstance(text, str):
        raise StrictJSONObjectError("response must be text")

    def reject_duplicates(
        pairs: Sequence[tuple[str, object]],
    ) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise StrictJSONObjectError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise StrictJSONObjectError(f"non-finite JSON number: {value}")

    try:
        payload = json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except StrictJSONObjectError:
        raise
    except json.JSONDecodeError as exc:
        raise StrictJSONObjectError("response is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise StrictJSONObjectError("response must be a JSON object")
    return payload


__all__ = ["StrictJSONObjectError", "parse_strict_json_object"]
