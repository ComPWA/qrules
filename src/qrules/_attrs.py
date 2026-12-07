from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING, SupportsFloat, TypeVar

from attrs.converters import optional

if TYPE_CHECKING:
    from collections.abc import Callable

    from qrules.quantum_numbers import UNKNOWN, Parity

_Input = TypeVar("_Input")
_Output = TypeVar("_Output")


def optional_converter(
    converter: Callable[[_Input], _Output], /
) -> Callable[[_Input | None], _Output | None]:
    """Preserve the input and output types of an optional attrs converter.

    This wraps :func:`attrs.converters.optional`, whose stubs type the returned
    converter as taking `~typing.Any`. Type checkers then fall back to the attribute
    type for the generated ``__init__`` parameter, so calls like ``Particle(...,
    parity=-1)`` are flagged even though the converter accepts them. The generic
    signature here carries the input type of the wrapped converter through to
    ``__init__``.
    """
    return optional(converter)


def to_fraction(value: SupportsFloat, /) -> Fraction:
    float_value = float(value)
    if float_value == -0.0:  # ruff: ignore[float-equality-comparison]
        float_value = 0.0
    return Fraction(float_value)


def to_parity(value: Parity | int | UNKNOWN, /) -> Parity | UNKNOWN:
    from qrules.quantum_numbers import UNKNOWN, Parity  # ruff: ignore[import-outside-top-level]  # circular import

    if value is UNKNOWN:
        return UNKNOWN
    return Parity(value)
