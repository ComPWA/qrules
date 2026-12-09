"""Definitions used internally for type hints and signatures.

`qrules` is strictly typed. This module bundles structures and definitions that don't
serve as data containers but only as type hints. `.EdgeQuantumNumbers` and
`.NodeQuantumNumbers` are the main structures and serve as a bridge between the
:mod:`.particle` and the :mod:`.conservation_rules` module.
"""

from __future__ import annotations

from fractions import Fraction
from functools import total_ordering
from typing import TYPE_CHECKING, Any, Literal, NewType, Protocol, TypedDict, TypeVar

from attrs import field, frozen
from typing_extensions import Sentinel

from qrules._attrs import optional_converter
from qrules._implementers import implement_pretty_repr

if TYPE_CHECKING:
    from collections.abc import Generator


UNKNOWN = Sentinel("UNKNOWN")
"""Value of a parity that exists but whose value is not known.

This is different from `None`, which expresses that a parity (like :math:`C`-parity or
:math:`G`-parity) is not defined for a particle at all.

A :PEP:`661` sentinel, through its `typing_extensions <typing_extensions.sentinel>`
backport, so that type checkers can narrow on it. Once Python 3.15 is the minimal
supported version, the import can switch to the builtin `sentinel`.
"""


def _to_parity_int(value: int | Parity, /) -> Literal[-1, 1]:
    if isinstance(value, Parity):
        return value.value
    if not isinstance(value, int):
        msg = f"Parity must be an integer, not {type(value)}"
        raise TypeError(msg)
    if value == -1:
        return -1
    if value == +1:
        return 1
    msg = f"Parity can only be +1 or -1, not {value}"
    raise ValueError(msg)


@total_ordering
@frozen(eq=False, hash=True, init=False, order=False, repr=False)
class Parity:  # ruff: ignore[eq-without-hash]
    value: Literal[-1, 1]

    def __init__(self, value: int | Parity, /) -> None:
        object.__setattr__(self, "value", _to_parity_int(value))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Parity):
            return self.value == other.value
        return self.value == other

    def __gt__(self, other: Any) -> bool:
        if other is None:
            return True
        return self.value > int(other)

    def __int__(self) -> Literal[-1, 1]:
        return self.value

    def __neg__(self) -> Parity:
        return Parity(-self.value)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({_float_as_signed_str(self.value)})"


def _float_as_signed_str(value: float, /) -> str:
    if value > 0:
        return f"+{value}"
    return str(value)


@frozen(init=False)
class EdgeQuantumNumbers:
    """Definition of quantum numbers for edges.

    This class defines the types that are used in the :mod:`.conservation_rules`, for
    instance in `.additive_quantum_number_rule`. You can also create data classes (see
    :func:`attrs.define`) with data members that are typed as the data members of
    `.EdgeQuantumNumbers` (see for example `.HelicityParityEdgeInput`) and use them in
    conservation rules that satisfy the appropriate rule protocol (see
    `.ConservationRule`, `.EdgeQNConservationRule`).
    """

    pid = NewType("pid", int)
    mass = NewType("mass", float)
    width = NewType("width", float)
    spin_magnitude = NewType("spin_magnitude", Fraction)
    spin_projection = NewType("spin_projection", Fraction)
    charge = NewType("charge", int)
    isospin_magnitude = NewType("isospin_magnitude", Fraction)
    isospin_projection = NewType("isospin_projection", Fraction)
    strangeness = NewType("strangeness", int)
    charmness = NewType("charmness", int)
    bottomness = NewType("bottomness", int)
    topness = NewType("topness", int)
    baryon_number = NewType("baryon_number", int)
    electron_lepton_number = NewType("electron_lepton_number", int)
    muon_lepton_number = NewType("muon_lepton_number", int)
    tau_lepton_number = NewType("tau_lepton_number", int)
    parity = NewType("parity", Parity)
    c_parity = NewType("c_parity", Parity)
    g_parity = NewType("g_parity", Parity)


for edge_qn_name, edge_qn_type in EdgeQuantumNumbers.__dict__.items():
    if not edge_qn_name.startswith("__"):
        edge_qn_type.__qualname__ = f"EdgeQuantumNumbers.{edge_qn_name}"
        edge_qn_type.__module__ = __name__


EdgeQuantumNumber = (
    EdgeQuantumNumbers.pid
    | EdgeQuantumNumbers.mass
    | EdgeQuantumNumbers.width
    | EdgeQuantumNumbers.spin_magnitude
    | EdgeQuantumNumbers.spin_projection
    | EdgeQuantumNumbers.charge
    | EdgeQuantumNumbers.isospin_magnitude
    | EdgeQuantumNumbers.isospin_projection
    | EdgeQuantumNumbers.strangeness
    | EdgeQuantumNumbers.charmness
    | EdgeQuantumNumbers.bottomness
    | EdgeQuantumNumbers.topness
    | EdgeQuantumNumbers.baryon_number
    | EdgeQuantumNumbers.electron_lepton_number
    | EdgeQuantumNumbers.muon_lepton_number
    | EdgeQuantumNumbers.tau_lepton_number
    | EdgeQuantumNumbers.parity
    | EdgeQuantumNumbers.c_parity
    | EdgeQuantumNumbers.g_parity
)
"""Type hint for quantum numbers of edges"""

_QuantumNumber_co = TypeVar("_QuantumNumber_co", covariant=True)


class QuantumNumberType(Protocol[_QuantumNumber_co]):
    """Runtime factory object created by `typing.NewType`."""

    __name__: str

    def __call__(self, value: Any, /) -> _QuantumNumber_co: ...


EdgeQuantumNumberTypes = QuantumNumberType[EdgeQuantumNumber]
"""Type-Union for accessing the keys of the dicts in `.EdgeSettings`"""


@frozen(init=False)
class NodeQuantumNumbers:
    """Definition of quantum numbers for interaction nodes."""

    l_magnitude = NewType("l_magnitude", Fraction)
    l_projection = NewType("l_projection", Fraction)
    s_magnitude = NewType("s_magnitude", Fraction)
    s_projection = NewType("s_projection", Fraction)
    parity_prefactor = NewType("parity_prefactor", float)


for node_qn_name, node_qn_type in NodeQuantumNumbers.__dict__.items():
    if not node_qn_name.startswith("__"):
        node_qn_type.__qualname__ = f"NodeQuantumNumbers.{node_qn_name}"
        node_qn_type.__module__ = __name__


# for static typing
NodeQuantumNumber = (
    NodeQuantumNumbers.l_magnitude
    | NodeQuantumNumbers.l_projection
    | NodeQuantumNumbers.s_magnitude
    | NodeQuantumNumbers.s_projection
    | NodeQuantumNumbers.parity_prefactor
)
"""Type hint for quantum numbers of interaction nodes."""

# for accessing the keys of the dicts in NodeSettings
NodeQuantumNumberTypes = QuantumNumberType[NodeQuantumNumber]
"""Type-Union for accessing the keys of the dicts in `.NodeSettings`"""


class EdgeFacts(TypedDict, total=False):
    """Quantum numbers that can be known about a state (edge), keyed by name.

    Conservation rules declare the facts they need as a required-key subset of this
    `~typing.TypedDict` (see e.g. `.ChargeFacts`), so that static type checkers verify
    calls to a rule, while the :mod:`.solving` module derives the run conditions of the
    rule from :attr:`~typing.TypedDict.__required_keys__`.
    """

    pid: int
    mass: float
    width: float
    spin_magnitude: Fraction
    spin_projection: Fraction
    charge: int
    isospin_magnitude: Fraction
    isospin_projection: Fraction
    strangeness: int
    charmness: int
    bottomness: int
    topness: int
    baryon_number: int
    electron_lepton_number: int
    muon_lepton_number: int
    tau_lepton_number: int
    parity: Parity | UNKNOWN
    c_parity: Parity | UNKNOWN | None
    g_parity: Parity | UNKNOWN | None


class NodeFacts(TypedDict, total=False):
    """Quantum numbers that can be known about an interaction (node), keyed by name.

    The node-level counterpart of `EdgeFacts`.
    """

    l_magnitude: Fraction
    l_projection: Fraction
    s_magnitude: Fraction
    s_projection: Fraction
    parity_prefactor: float


def _none_first(value: float | None, /) -> tuple[bool, float]:
    """Sort key that orders `None` before any number.

    >>> sorted([1.0, None, -1.0], key=_none_first)
    [None, -1.0, 1.0]
    """
    if value is None:
        return False, 0.0
    return True, value


@implement_pretty_repr
@frozen(order=True)
class InteractionProperties:
    """Immutable data structure containing interaction properties.

    Interactions are represented by a node on a `.MutableTransition`. This class
    represents the properties that are carried collectively by the edges that this node
    connects.

    Interaction properties are in particular important in the canonical basis of the
    helicity formalism. There, the *coupled spin* and angular momentum of each
    interaction are used for the Clebsch–Gordan coefficients for each term in a
    sequential amplitude.

    .. note::

        As opposed to `NodeQuantumNumbers`, the `InteractionProperties` class serves as
        an interface to the user.
    """

    l_magnitude: int | None = field(  # L cannot be half integer
        default=None, converter=optional_converter(int)
    )
    l_projection: int | None = field(default=None, converter=optional_converter(int))
    s_magnitude: Fraction | None = field(
        default=None, converter=optional_converter(Fraction)
    )
    s_projection: Fraction | None = field(
        default=None, converter=optional_converter(Fraction)
    )
    parity_prefactor: float | None = field(
        default=None,
        converter=optional_converter(float),
        order=_none_first,
    )


def arange(
    x_1: Fraction, x_2: Fraction, delta: Fraction = Fraction(1)
) -> Generator[Fraction, None, None]:
    current = Fraction(x_1)
    delta = Fraction(delta)
    while current < x_2:
        yield current
        current += delta
