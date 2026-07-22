"""Define recursive JSON type aliases for Aion IO boundaries.

The module exports scalar, value, and object aliases that describe JSON data
without widening internal payloads to arbitrary Python objects.
"""

from __future__ import annotations

__all__ = ["JsonObject", "JsonPrimitive", "JsonValue"]

type JsonPrimitive = None | bool | int | float | str
type JsonValue = JsonPrimitive | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]
