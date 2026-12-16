"""Deterministic assertions. No judge model, so no flaky verdicts."""

from __future__ import annotations

import fnmatch
import json
import re
from typing import Any


class ExpectationError(AssertionError):
    """An assertion about the agent's behaviour failed."""


def tools_match(actual: list[str], expected: list[str], order: str = "subsequence") -> str | None:
    """Return None when the calls match, else why they do not."""
    if order == "exact":
        return (
            None
            if actual == expected
            else f"expected exactly {expected}, the agent called {actual}"
        )
    if order == "any":
        missing = [t for t in expected if t not in actual]
        return None if not missing else f"expected calls to {missing}; the agent called {actual}"
    if order != "subsequence":
        raise ValueError("order must be 'subsequence', 'exact' or 'any'")
    position = 0
    for tool in actual:
        if position < len(expected) and tool == expected[position]:
            position += 1
    if position == len(expected):
        return None
    return f"expected {expected} in this order (other calls may sit between them); the agent called {actual}"


def forbidden_calls(actual: list[str], pattern: str) -> list[str]:
    return [t for t in actual if fnmatch.fnmatchcase(t, pattern)]


def schema_errors(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """A small JSON Schema checker: type, enum, required, properties, additionalProperties, items, bounds."""
    errors: list[str] = []
    kinds = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    wanted = schema.get("type")
    if wanted is not None:
        names = wanted if isinstance(wanted, list) else [wanted]
        ok = False
        for name in names:
            if name == "integer":
                ok |= isinstance(value, int) and not isinstance(value, bool)
            elif name == "number":
                ok |= isinstance(value, (int, float)) and not isinstance(value, bool)
            elif name in kinds:
                ok |= isinstance(value, kinds[name]) and not (
                    name != "boolean" and isinstance(value, bool)
                )
        if not ok:
            return [f"{path}: expected {wanted}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required property '{key}'")
        properties = schema.get("properties", {})
        for key, item in value.items():
            if key in properties:
                errors += schema_errors(item, properties[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected property '{key}'")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            errors += schema_errors(item, schema["items"], f"{path}[{index}]")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} is above the maximum {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']} characters")
    return errors


def output_problems(
    output: Any,
    equals: Any = None,
    contains: str | list[str] | None = None,
    regex: str | None = None,
    json_schema: dict[str, Any] | None = None,
) -> list[str]:
    problems: list[str] = []
    text = output if isinstance(output, str) else json.dumps(output, sort_keys=True)
    if equals is not None and output != equals:
        problems.append(f"expected output {equals!r}, got {output!r}")
    for needle in [contains] if isinstance(contains, str) else (contains or []):
        if needle not in text:
            problems.append(f"the output does not contain {needle!r}")
    if regex is not None and not re.search(regex, text):
        problems.append(f"the output does not match /{regex}/")
    if json_schema is not None:
        try:
            data = json.loads(output) if isinstance(output, str) else output
        except json.JSONDecodeError as exc:
            problems.append(f"the output is not JSON: {exc.msg}")
        else:
            problems += schema_errors(data, json_schema)
    return problems
