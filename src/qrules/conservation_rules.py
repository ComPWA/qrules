"""Collection of quantum number conservation rules for particle reactions.

This module is the place where the 'expert' defines the rules that verify quantum
numbers of the reaction.

A rule is a function that takes quantum numbers as input and outputs a boolean. There
are three different types of rules:

1. `GraphElementRule` that work on individual graph edges or nodes.
2. `EdgeQNConservationRule` that work on the interaction level, which use ingoing edges,
   outgoing edges as arguments. E.g.: `.ChargeConservation`.
3. `ConservationRule` that work on the interaction level, which use ingoing edges,
   outgoing edges and a interaction node as arguments. E.g: `.parity_conservation`.

The arguments can be any type of quantum number. However a rule argument resembling
edges only accepts `~.quantum_numbers.EdgeQuantumNumbers`. Similarly arguments that
resemble a node only accept `~.quantum_numbers.NodeQuantumNumbers`. The argument types
do not have to be limited to a single quantum number, but can be a composite (see
`.CParityEdgeInput`).

.. warning::

    Besides the rule logic itself, a rule also has the responsibility of stating its run
    conditions. These run conditions **must** be stated by the type annotations of its
    ``__call__`` method. The type annotations therefore are not just there for *static*
    type checking: they also carry more information about the rule that is extracted
    *dynamically* by the :mod:`.solving` module.

Generally, the conditions can be separated into two categories:

- variable conditions
- toplogical conditions

Currently, only variable conditions are being used. Topological conditions could be
created in the form of `~typing.Tuple` instead of `~typing.List`.

For additive quantum numbers, the decorator `additive_quantum_number_rule` can be used
to automatically generate the appropriate behavior.

The module is therefore strongly typed (both for the reader of the code and for type
checking). An example is `.HelicityParityEdgeInput`, which has been defined to provide
type checks on `.parity_conservation_helicity`.

.. seealso::

    :doc:`/usage/conservation`
"""

import math
import operator
from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from fractions import Fraction
from functools import reduce
from textwrap import dedent
from types import GenericAlias
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, TypeVar

from attrs import define, field, frozen

from qrules._attrs import optional_converter, to_fraction, to_parity
from qrules.quantum_numbers import UNKNOWN, Parity, QuantumNumberType, arange
from qrules.quantum_numbers import EdgeQuantumNumbers as EdgeQN
from qrules.quantum_numbers import NodeQuantumNumbers as NodeQN

_RuleClass = TypeVar("_RuleClass", bound=type[object])

if TYPE_CHECKING:
    EdgeParity = Parity
    EdgeSpinMagnitude = Fraction
    EdgeSpinProjection = Fraction
    EdgePid = int
    EdgeCParity = Parity
    EdgeGParity = Parity
    EdgeIsospinMagnitude = Fraction
    EdgeIsospinProjection = Fraction
    NodeLMagnitude = Fraction
    NodeLProjection = Fraction
    NodeSMagnitude = Fraction
    NodeSProjection = Fraction
else:
    EdgeParity = EdgeQN.parity
    EdgeSpinMagnitude = EdgeQN.spin_magnitude
    EdgeSpinProjection = EdgeQN.spin_projection
    EdgePid = EdgeQN.pid
    EdgeCParity = EdgeQN.c_parity
    EdgeGParity = EdgeQN.g_parity
    EdgeIsospinMagnitude = EdgeQN.isospin_magnitude
    EdgeIsospinProjection = EdgeQN.isospin_projection
    NodeLMagnitude = NodeQN.l_magnitude
    NodeLProjection = NodeQN.l_projection
    NodeSMagnitude = NodeQN.s_magnitude
    NodeSProjection = NodeQN.s_projection


def _is_boson(spin_magnitude: Fraction) -> bool:
    return abs(spin_magnitude % 1) < 0.01


def _is_particle_antiparticle_pair(pid1: int | None, pid2: int | None) -> bool:
    # we just check if the pid is opposite in sign
    # this is a requirement of the pid numbers of course
    if pid1 is None or pid2 is None:
        return False
    return pid1 == -pid2


class GraphElementRule(Protocol):
    def __call__(self, qns: Any, /) -> bool: ...


class EdgeQNConservationRule(Protocol):
    def __call__(
        self, ingoing_edge_qns: list[Any], outgoing_edge_qns: list[Any], /
    ) -> bool: ...


class ConservationRule(Protocol):
    def __call__(
        self,
        ingoing_edge_qns: list[Any],
        outgoing_edge_qns: list[Any],
        node_qns: Any,
        /,
    ) -> bool: ...


# Note a generic would be more fitting here. However the type annotations of
# __call__ method in a concrete version of the generic are still containing the
# TypeVar types. See https://github.com/python/typing/issues/762
def additive_quantum_number_rule(
    quantum_number: QuantumNumberType[int],
) -> Callable[[_RuleClass], _RuleClass]:
    r"""Class decorator for creating an additive conservation rule.

    Use this decorator to create a `EdgeQNConservationRule` for a quantum number to
    which an additive conservation rule applies:

    .. math::

        \sum q_{in} = \sum q_{out}

    Args:
        quantum_number: Quantum number to which you want to apply the additive
            conservation check. An example would be `.EdgeQuantumNumbers.charge`.
    """

    def decorator(rule_class: _RuleClass) -> _RuleClass:
        def new_call(
            self: object,  # ruff: ignore[unused-function-argument]
            ingoing_edge_qns: list[int],
            outgoing_edge_qns: list[int],
        ) -> bool:
            return sum(ingoing_edge_qns) == sum(outgoing_edge_qns)

        # GenericAlias(list, x) is the runtime equivalent of list[x], which cannot
        # be written here, because quantum_number is a value, not a type
        new_call.__annotations__ = {
            "ingoing_edge_qns": GenericAlias(list, quantum_number),
            "outgoing_edge_qns": GenericAlias(list, quantum_number),
            "return": bool,
        }
        rule_class.__call__ = new_call  # ty: ignore[invalid-assignment]
        rule_class.__doc__ = dedent(
            f"""
            Decorated via `{additive_quantum_number_rule.__name__}`.

            Check for `~.EdgeQuantumNumbers.{quantum_number.__name__}` conservation.
            """
        )
        return rule_class

    return decorator


class ChargeFacts(TypedDict):
    """Facts required by `ChargeConservation`; a subset of `.EdgeFacts`."""

    charge: int


class ChargeConservation(EdgeQNConservationRule):
    r"""Check for `~.EdgeQuantumNumbers.charge` conservation.

    Implements :math:`\sum q_{in} = \sum q_{out}`.
    """

    def __call__(
        self,
        ingoing_edge_qns: list[ChargeFacts],
        outgoing_edge_qns: list[ChargeFacts],
    ) -> bool:
        return sum(x["charge"] for x in ingoing_edge_qns) == sum(
            x["charge"] for x in outgoing_edge_qns
        )


@additive_quantum_number_rule(EdgeQN.baryon_number)
class BaryonNumberConservation(EdgeQNConservationRule):
    pass


@additive_quantum_number_rule(EdgeQN.electron_lepton_number)
class ElectronLNConservation(EdgeQNConservationRule):
    pass


@additive_quantum_number_rule(EdgeQN.muon_lepton_number)
class MuonLNConservation(EdgeQNConservationRule):
    pass


@additive_quantum_number_rule(EdgeQN.tau_lepton_number)
class TauLNConservation(EdgeQNConservationRule):
    pass


@additive_quantum_number_rule(EdgeQN.strangeness)
class StrangenessConservation(EdgeQNConservationRule):
    pass


@additive_quantum_number_rule(EdgeQN.charmness)
class CharmConservation(EdgeQNConservationRule):
    pass


@additive_quantum_number_rule(EdgeQN.bottomness)
class BottomnessConservation(EdgeQNConservationRule):
    pass


def parity_conservation(
    ingoing_edge_qns: list[EdgeQN.parity],
    outgoing_edge_qns: list[EdgeQN.parity],
    l_magnitude: NodeQN.l_magnitude,
) -> bool:
    r"""Implement :math:`P_{in} = P_{out} \cdot (-1)^L`.

    The :math:`(-1)^L` factor originates from the two-body side of the interaction node,
    so the same equation applies to both decay (:math:`1 \to 2\,3`) and production
    (:math:`1\,2 \to 3`) nodes. The rule cannot be checked if any of the parities is
    unknown and then passes.
    """
    if not _all_parities_known([*ingoing_edge_qns, *outgoing_edge_qns]):
        return True
    if (len(ingoing_edge_qns), len(outgoing_edge_qns)) in {(1, 2), (2, 1)}:
        parity_in = reduce(lambda x, y: x * int(y), ingoing_edge_qns, 1)
        parity_out = reduce(lambda x, y: x * int(y), outgoing_edge_qns, 1)
        return parity_in == (parity_out * (-1) ** l_magnitude)
    return True


def _all_parities_known(parities: Iterable[Parity | UNKNOWN | None], /) -> bool:
    return all(isinstance(p, Parity) for p in parities)


@frozen
class HelicityParityEdgeInput:
    parity: EdgeParity | UNKNOWN = field(converter=to_parity)
    spin_magnitude: EdgeSpinMagnitude = field(converter=to_fraction)
    spin_projection: EdgeSpinProjection = field(converter=to_fraction)


def parity_conservation_helicity(
    ingoing_edge_qns: list[HelicityParityEdgeInput],
    outgoing_edge_qns: list[HelicityParityEdgeInput],
    parity_prefactor: NodeQN.parity_prefactor,
) -> bool:
    r"""Implements parity conservation for helicity formalism.

    Check the following:

    .. math::

        A_{-\lambda_1-\lambda_2} = P_1 P_2 P_3 (-1)^{S_2+S_3-S_1}
        A_{\lambda_1\lambda_2}

    .. math::

        \mathrm{parity\,prefactor} = P_1 P_2 P_3 (-1)^{S_2+S_3-S_1}

    .. note::

        Only the special case :math:`\lambda_1=\lambda_2=0` may return `False`
        independent on the parity prefactor.

    For a production node :math:`1\,2 \to 3`, the same check applies with the roles of
    the single state and the two-body pair mirrored. The rule cannot be checked if any
    of the parities is unknown and then passes.
    """
    arity = (len(ingoing_edge_qns), len(outgoing_edge_qns))
    if arity == (1, 2):
        single_state = ingoing_edge_qns[0]
        two_body_states = outgoing_edge_qns
    elif arity == (2, 1):
        single_state = outgoing_edge_qns[0]
        two_body_states = ingoing_edge_qns
    else:
        return True
    parities = [x.parity for x in ingoing_edge_qns + outgoing_edge_qns]
    known_parities = [int(p) for p in parities if isinstance(p, Parity)]
    if len(known_parities) != len(parities):
        return True
    two_body_spins = [x.spin_magnitude for x in two_body_states]
    parity_product = math.prod(known_parities)

    prefactor = parity_product * (-1.0) ** (
        sum(two_body_spins) - single_state.spin_magnitude
    )

    if all(x.spin_projection == 0.0 for x in two_body_states) and prefactor == -1:  # ruff: ignore[float-equality-comparison]
        return False

    return prefactor == parity_prefactor


@frozen
class CParityEdgeInput:
    spin_magnitude: EdgeSpinMagnitude = field(converter=to_fraction)
    pid: EdgePid | None = field(converter=optional_converter(int), default=None)
    c_parity: EdgeCParity | UNKNOWN | None = field(
        converter=optional_converter(to_parity), default=None
    )


@frozen
class CParityNodeInput:
    # optional, so that the rule remains executable for problem sets without LS
    # couplings; the particle-antiparticle branch is then undetermined and is covered
    # by the LS-free existence rules instead
    l_magnitude: NodeLMagnitude | None = field(
        converter=optional_converter(to_fraction), default=None
    )
    s_magnitude: NodeSMagnitude | None = field(
        converter=optional_converter(to_fraction), default=None
    )


def c_parity_conservation(
    ingoing_edge_qns: list[CParityEdgeInput],
    outgoing_edge_qns: list[CParityEdgeInput],
    interaction_node_qns: CParityNodeInput,
) -> bool:
    """Check for :math:`C`-parity conservation.

    Implements :math:`C_{in} = C_{out}`. An unknown :math:`C`-parity is treated like an
    undefined one: the rule passes if the :math:`C`-parity of a side cannot be
    determined.
    """

    def _get_c_parity_multiparticle(
        part_qns: list[CParityEdgeInput], interaction_qns: CParityNodeInput
    ) -> int | None:
        c_parities_part = [_known_parity_value(x.c_parity) for x in part_qns]
        if all(c is not None for c in c_parities_part):
            return reduce(operator.mul, c_parities_part, 1)

        # two particle case
        if len(part_qns) == 2:  # ruff: ignore[collapsible-if]
            if _is_particle_antiparticle_pair(part_qns[0].pid, part_qns[1].pid):
                ang_mom = interaction_qns.l_magnitude
                if ang_mom is None:
                    return None
                # if boson
                if _is_boson(part_qns[0].spin_magnitude):
                    return (-1) ** int(ang_mom)
                coupled_spin = interaction_qns.s_magnitude
                if coupled_spin is not None and coupled_spin.denominator == 1:
                    return (-1) ** int(ang_mom + coupled_spin)
        return None

    c_parity_in = _get_c_parity_multiparticle(ingoing_edge_qns, interaction_node_qns)
    if c_parity_in is None:
        return True

    c_parity_out = _get_c_parity_multiparticle(outgoing_edge_qns, interaction_node_qns)
    if c_parity_out is None:
        return True

    return c_parity_in == c_parity_out


def _known_parity_value(parity: Parity | UNKNOWN | None, /) -> int | None:
    if isinstance(parity, Parity):
        return int(parity)
    return None


@frozen
class GParityEdgeInput:
    isospin_magnitude: EdgeIsospinMagnitude = field(converter=to_fraction)
    spin_magnitude: EdgeSpinMagnitude = field(converter=to_fraction)
    pid: EdgePid | None = field(converter=optional_converter(int), default=None)
    g_parity: EdgeGParity | UNKNOWN | None = field(
        converter=optional_converter(to_parity), default=None
    )


@frozen
class GParityNodeInput:
    # optional, so that the rule remains executable for problem sets without LS
    # couplings; the particle-antiparticle branch is then undetermined and is covered
    # by the LS-free existence rules instead
    l_magnitude: NodeLMagnitude | None = field(
        converter=optional_converter(to_fraction), default=None
    )
    s_magnitude: NodeSMagnitude | None = field(
        converter=optional_converter(to_fraction), default=None
    )


@frozen
class GParityValidityInput:
    isospin_magnitude: EdgeIsospinMagnitude = field(converter=to_fraction)
    charge: EdgeQN.charge = field(converter=EdgeQN.charge)
    c_parity: EdgeCParity | UNKNOWN | None = field(
        converter=optional_converter(to_parity), default=None
    )
    g_parity: EdgeGParity | UNKNOWN | None = field(
        converter=optional_converter(to_parity), default=None
    )


def g_parity_validity(state: GParityValidityInput) -> bool:
    r"""Check that the :math:`G`-parity is consistent with isospin and :math:`C`-parity.

    :math:`G`-parity is only defined for states with integer isospin and satisfies
    :math:`G = C \cdot (-1)^I`, with :math:`C` the :math:`C`-parity of the neutral
    member of the isospin multiplet. A neutral state that carries a :math:`G`-parity is
    such a neutral member, so its :math:`C`-parity must be defined and satisfy this
    relation. For charged states, the relation cannot be checked, since their
    :math:`C`-parity is undefined. Neither can it if one of the parities is unknown.

    >>> from fractions import Fraction
    >>> from qrules.quantum_numbers import Parity
    >>> rho_meson = GParityValidityInput(
    ...     isospin_magnitude=Fraction(1),
    ...     charge=0,
    ...     c_parity=Parity(-1),
    ...     g_parity=Parity(+1),
    ... )
    >>> g_parity_validity(rho_meson)
    True
    >>> undefined_c_parity = GParityValidityInput(
    ...     isospin_magnitude=Fraction(1),
    ...     charge=0,
    ...     g_parity=Parity(-1),
    ... )
    >>> g_parity_validity(undefined_c_parity)
    False
    >>> charged_rho_meson = GParityValidityInput(
    ...     isospin_magnitude=Fraction(1),
    ...     charge=+1,
    ...     g_parity=Parity(+1),
    ... )
    >>> g_parity_validity(charged_rho_meson)
    True
    >>> unknown_c_parity = GParityValidityInput(
    ...     isospin_magnitude=Fraction(1),
    ...     charge=0,
    ...     c_parity=UNKNOWN,
    ...     g_parity=Parity(-1),
    ... )
    >>> g_parity_validity(unknown_c_parity)
    True
    """
    if state.g_parity is None or state.g_parity is UNKNOWN:
        return True
    if state.isospin_magnitude.denominator != 1:
        return False
    if state.charge != 0:
        return True
    if state.c_parity is None:
        return False
    if state.c_parity is UNKNOWN:
        return True
    return state.g_parity.value == state.c_parity.value * (-1) ** int(
        state.isospin_magnitude
    )


def g_parity_conservation(  # ruff: ignore[complex-structure]
    ingoing_edge_qns: list[GParityEdgeInput],
    outgoing_edge_qns: list[GParityEdgeInput],
    interaction_qns: GParityNodeInput,
) -> bool:
    """Check for :math:`G`-parity conservation.

    Implements for :math:`G_{in} = G_{out}`. An unknown :math:`G`-parity is treated like
    an undefined one: the rule passes if the :math:`G`-parity of a side cannot be
    determined.
    """

    def check_multistate_g_parity(
        isospin: Fraction,
        double_state_qns: tuple[GParityEdgeInput, GParityEdgeInput],
    ) -> int | None:
        if _is_particle_antiparticle_pair(
            double_state_qns[0].pid, double_state_qns[1].pid
        ):
            ang_mom = interaction_qns.l_magnitude
            if ang_mom is None:
                return None
            if isinstance(isospin, int) or isospin.denominator == 1:
                # if boson
                if _is_boson(double_state_qns[0].spin_magnitude):
                    return (-1) ** int(ang_mom + isospin)
                coupled_spin = interaction_qns.s_magnitude
                if coupled_spin is not None and coupled_spin.denominator == 1:
                    return (-1) ** int(ang_mom + coupled_spin + isospin)
        return None

    def check_g_parity_isobar(
        single_state: GParityEdgeInput,
        couple_state: tuple[GParityEdgeInput, GParityEdgeInput],
    ) -> bool:
        couple_state_g_parity = check_multistate_g_parity(
            single_state.isospin_magnitude,
            (couple_state[0], couple_state[1]),
        )
        single_state_g_parity = _known_parity_value(single_state.g_parity)

        if not couple_state_g_parity or not single_state_g_parity:
            return True
        return couple_state_g_parity == single_state_g_parity

    in_g_parities = [_known_parity_value(x.g_parity) for x in ingoing_edge_qns]
    out_g_parities = [_known_parity_value(x.g_parity) for x in outgoing_edge_qns]
    if all(g is not None for g in in_g_parities + out_g_parities):
        in_g_parity = reduce(operator.mul, in_g_parities, 1)
        out_g_parity = reduce(operator.mul, out_g_parities, 1)
        return in_g_parity == out_g_parity

    # two particle case
    particle_counts = (len(ingoing_edge_qns), len(outgoing_edge_qns))
    if particle_counts == (1, 2):
        return check_g_parity_isobar(
            ingoing_edge_qns[0],
            (outgoing_edge_qns[0], outgoing_edge_qns[1]),
        )

    if particle_counts == (2, 1):
        return check_g_parity_isobar(
            outgoing_edge_qns[0],
            (ingoing_edge_qns[0], ingoing_edge_qns[1]),
        )
    return True


@frozen
class IdenticalParticleSymmetryOutEdgeInput:
    spin_magnitude: EdgeSpinMagnitude = field(converter=to_fraction)
    spin_projection: EdgeSpinProjection = field(converter=to_fraction)
    pid: EdgePid = field(converter=int)


def identical_particle_symmetrization(
    ingoing_parities: list[EdgeQN.parity],
    outgoing_edge_qns: list[IdenticalParticleSymmetryOutEdgeInput],
) -> bool:
    """Verifies multi particle state symmetrization for identical particles.

    In case of a multi particle state with identical particles, their exchange symmetry
    has to follow the spin statistic theorem.

    For bosonic systems the total exchange symmetry (parity) has to be even (+1). For
    fermionic systems the total exchange symmetry (parity) has to be odd (-1).

    In case of a particle decaying into N identical particles (N>1), the decaying
    particle has to have the same parity as required by the spin statistic theorem of
    the multi body state.
    """

    def _check_particles_identical(
        particles: list[IdenticalParticleSymmetryOutEdgeInput],
    ) -> bool:
        """Check if pids and spins match."""
        if len(particles) == 1:
            return False

        reference_pid = particles[0].pid
        reference_spin_proj = particles[0].spin_projection
        for particle in particles[1:]:
            if particle.pid != reference_pid:
                return False
            if particle.spin_projection != reference_spin_proj:
                return False
        return True

    if len(ingoing_parities) == 1 and _check_particles_identical(outgoing_edge_qns):
        if _is_boson(outgoing_edge_qns[0].spin_magnitude):
            # we have a boson, check if parity of mother is even
            parity = ingoing_parities[0]
            if parity == -1:
                # if its odd then return False
                return False
        else:
            # its fermion
            parity = ingoing_parities[0]
            if parity == 1:
                return False

    return True


@frozen
class _Spin:
    magnitude: Fraction | NodeQN.s_magnitude | NodeQN.l_magnitude
    projection: Fraction | NodeQN.s_projection | NodeQN.l_projection


def _is_clebsch_gordan_coefficient_zero(
    spin1: _Spin, spin2: _Spin, spin_coupled: _Spin
) -> bool:
    m_1 = spin1.projection
    j_1 = spin1.magnitude
    m_2 = spin2.projection
    j_2 = spin2.magnitude
    proj = spin_coupled.projection
    mag = spin_coupled.magnitude
    if ((j_1 == j_2 and m_1 == m_2) or (m_1 == 0.0 and m_2 == 0.0)) and abs(  # ruff: ignore[float-equality-comparison]
        mag - j_1 - j_2
    ) % 2 == 1:
        return True
    if j_1 == mag and m_1 == -proj and abs(j_2 - j_1 - mag) % 2 == 1:
        return True
    return j_2 == mag and m_2 == -proj and abs(j_1 - j_2 - mag) % 2 == 1


@frozen
class SpinNodeInput:
    l_magnitude: NodeLMagnitude = field(converter=to_fraction)
    l_projection: NodeLProjection = field(converter=to_fraction)
    s_magnitude: NodeSMagnitude = field(converter=to_fraction)
    s_projection: NodeSProjection = field(converter=to_fraction)


class SpinMagnitudeFacts(TypedDict):
    """Facts required by `spin_magnitude_conservation`; a subset of `.EdgeFacts`."""

    spin_magnitude: Fraction


class HelicityFacts(TypedDict):
    """Facts required by `helicity_conservation`; a subset of `.EdgeFacts`."""

    spin_magnitude: Fraction
    spin_projection: Fraction


class SpinMagnitudeNodeFacts(TypedDict):
    """Node facts required by `spin_magnitude_conservation`; a subset of `.NodeFacts`."""

    l_magnitude: Fraction
    s_magnitude: Fraction


class SpinParityFacts(TypedDict):
    """Facts required by `SpinParityCoupling`; a subset of `.EdgeFacts`."""

    spin_magnitude: Fraction
    parity: Parity | UNKNOWN | None


def ls_spin_validity(spin_input: SpinNodeInput) -> bool:
    r"""Check for valid isospin magnitude and projection."""
    return _check_spin_valid(
        spin_input.l_magnitude, spin_input.l_projection
    ) and _check_spin_valid(spin_input.s_magnitude, spin_input.s_projection)


def _check_magnitude(
    in_part: list[Fraction],
    out_part: list[Fraction],
    l_magnitude: Fraction,
    s_magnitude: Fraction,
) -> bool:
    def couple_mags(j_1: Fraction, j_2: Fraction) -> list[Fraction]:
        return [
            Fraction(x, 2)
            for x in range(int(2 * abs(j_1 - j_2)), int(2 * (j_1 + j_2 + 1)), 2)
        ]

    def couple_magnitudes(magnitudes: list[Fraction]) -> set[Fraction]:
        if len(magnitudes) == 1:
            return set(magnitudes)

        coupled_magnitudes = {magnitudes[0]}
        for mag in magnitudes[1:]:
            temp_set = coupled_magnitudes
            coupled_magnitudes = set()
            for ref_mag in temp_set:
                coupled_magnitudes.update(couple_mags(mag, ref_mag))

        if s_magnitude in coupled_magnitudes:
            return set(couple_mags(s_magnitude, l_magnitude))
        return set()  # in case there the spin coupling fails

    in_tot_spins = couple_magnitudes(in_part)
    out_tot_spins = couple_magnitudes(out_part)
    matching_spins = in_tot_spins.intersection(out_tot_spins)

    return len(matching_spins) > 0


def _check_spin_couplings(
    in_part: list[_Spin],
    out_part: list[_Spin],
    interaction_qns: SpinNodeInput | None,
) -> bool:
    in_tot_spins = __calculate_total_spins(in_part, interaction_qns)
    out_tot_spins = __calculate_total_spins(out_part, interaction_qns)
    matching_spins = in_tot_spins & out_tot_spins
    return len(matching_spins) > 0


def __calculate_total_spins(
    spins: list[_Spin],
    interaction_qns: SpinNodeInput | None = None,
) -> set[_Spin]:
    total_spins = set()
    if len(spins) == 1:
        return set(spins)
    total_spins = __create_coupled_spins(spins)
    if interaction_qns:
        coupled_spin = _Spin(interaction_qns.s_magnitude, interaction_qns.s_projection)
        if coupled_spin in total_spins:
            return __spin_couplings(
                coupled_spin,
                _Spin(interaction_qns.l_magnitude, interaction_qns.l_projection),
            )
        total_spins = set()

    return total_spins


def __create_coupled_spins(spins: list[_Spin]) -> set[_Spin]:
    """Creates all combinations of coupled spins."""
    spins_daughters_coupled: set[_Spin] = set()
    spin_list = deepcopy(spins)
    while spin_list:
        if spins_daughters_coupled:
            temp_coupled_spins = set()
            tempspin = spin_list.pop()
            for spin in spins_daughters_coupled:
                coupled_spins = __spin_couplings(spin, tempspin)
                temp_coupled_spins.update(coupled_spins)
            spins_daughters_coupled = temp_coupled_spins
        else:
            spins_daughters_coupled.add(spin_list.pop())

    return spins_daughters_coupled


def __spin_couplings(spin1: _Spin, spin2: _Spin) -> set[_Spin]:
    r"""Implement the coupling of two spins.

    :math:`|S_1 - S_2| \leq S \leq |S_1 + S_2|` and :math:`M_1 + M_2 = M`
    """
    sum_proj = spin1.projection + spin2.projection
    return {
        _Spin(Fraction(x), Fraction(sum_proj))
        for x in arange(
            abs(spin1.magnitude - spin2.magnitude),
            spin1.magnitude + spin2.magnitude + 1,
        )
        if x >= abs(sum_proj)
        and not _is_clebsch_gordan_coefficient_zero(spin1, spin2, _Spin(x, sum_proj))
    }


@define
class IsoSpinEdgeInput:
    isospin_magnitude: EdgeIsospinMagnitude = field(converter=to_fraction)
    isospin_projection: EdgeIsospinProjection = field(converter=to_fraction)


def _check_spin_valid(magnitude: Fraction, projection: Fraction) -> bool:
    if magnitude.denominator not in {1, 2}:
        return False
    if abs(projection) > magnitude:
        return False
    return (projection - magnitude).denominator == 1


def isospin_validity(isospin: IsoSpinEdgeInput) -> bool:
    r"""Check for valid isospin magnitude and projection."""
    return _check_spin_valid(isospin.isospin_magnitude, isospin.isospin_projection)


def isospin_conservation(
    ingoing_isospins: list[IsoSpinEdgeInput],
    outgoing_isospins: list[IsoSpinEdgeInput],
) -> bool:
    r"""Check for isospin conservation.

    Implements

    .. math::

        |I_1 - I_2| \leq I \leq |I_1 + I_2|

    Also checks :math:`I_{1,z} + I_{2,z} = I_z` and if Clebsch–Gordan coefficients are
    all 0.
    """
    if sum(x.isospin_projection for x in ingoing_isospins) != sum(
        x.isospin_projection for x in outgoing_isospins
    ):
        return False
    if not all(isospin_validity(x) for x in ingoing_isospins + outgoing_isospins):
        return False
    return _check_spin_couplings(
        [_Spin(x.isospin_magnitude, x.isospin_projection) for x in ingoing_isospins],
        [_Spin(x.isospin_magnitude, x.isospin_projection) for x in outgoing_isospins],
        None,
    )


@define
class SpinEdgeInput:
    spin_magnitude: EdgeSpinMagnitude = field(converter=to_fraction)
    spin_projection: EdgeSpinProjection = field(converter=to_fraction)


def spin_validity(spin: SpinEdgeInput) -> bool:
    r"""Check for valid spin magnitude and projection."""
    return _check_spin_valid(spin.spin_magnitude, spin.spin_projection)


def spin_conservation(
    ingoing_spins: list[SpinEdgeInput],
    outgoing_spins: list[SpinEdgeInput],
    interaction_qns: SpinNodeInput,
) -> bool:
    r"""Check for spin conservation.

    Implements

    .. math::

        |S_1 - S_2| \leq S \leq |S_1 + S_2|

    and

    .. math::

        |L - S| \leq J \leq |L + S|

    Also checks :math:`M_1 + M_2 = M` and if Clebsch–Gordan coefficients are all 0.

    .. seealso::

        /docs/usage/ls-coupling
    """
    # L and S can only be used if one side is a single state
    # and the other side contains of two states (isobar)
    # So do a full check if this is the case
    if (len(ingoing_spins) == 1 and len(outgoing_spins) == 2) or (
        len(ingoing_spins) == 2 and len(outgoing_spins) == 1
    ):
        return _check_spin_couplings(
            [_Spin(x.spin_magnitude, x.spin_projection) for x in ingoing_spins],
            [_Spin(x.spin_magnitude, x.spin_projection) for x in outgoing_spins],
            interaction_qns,
        )

    # otherwise don't use S and L and just check magnitude
    # are integral or non integral on both sides
    return (
        sum((float(x.spin_magnitude) for x in ingoing_spins), 0.0).is_integer()
        == sum((float(x.spin_magnitude) for x in outgoing_spins), 0.0).is_integer()
    )


def spin_magnitude_conservation(
    ingoing_spin_magnitudes: list[SpinMagnitudeFacts],
    outgoing_spin_magnitudes: list[SpinMagnitudeFacts],
    interaction_qns: SpinMagnitudeNodeFacts,
) -> bool:
    r"""Check for spin conservation.

    Implements

    .. math::

        |S_1 - S_2| \leq S \leq |S_1 + S_2|

    and

    .. math::

        |L - S| \leq J \leq |L + S|
    """
    in_magnitudes = [x["spin_magnitude"] for x in ingoing_spin_magnitudes]
    out_magnitudes = [x["spin_magnitude"] for x in outgoing_spin_magnitudes]
    # L and S can only be used if one side is a single state
    # and the other side contains of two states (isobar)
    # So do a full check if this is the case
    if (len(in_magnitudes) == 1 and len(out_magnitudes) == 2) or (
        len(in_magnitudes) == 2 and len(out_magnitudes) == 1
    ):
        return _check_magnitude(
            [Fraction(x) for x in in_magnitudes],
            [Fraction(x) for x in out_magnitudes],
            l_magnitude=Fraction(interaction_qns["l_magnitude"]),
            s_magnitude=Fraction(interaction_qns["s_magnitude"]),
        )

    # otherwise don't use S and L and just check magnitude
    # are integral or non integral on both sides
    return (
        sum((float(x) for x in in_magnitudes), 0.0).is_integer()
        == sum((float(x) for x in out_magnitudes), 0.0).is_integer()
    )


def _couple_spins(j1: Fraction, j2: Fraction) -> list[Fraction]:
    """List the magnitudes that two spins can couple to.

    >>> _couple_spins(Fraction(1, 2), Fraction(1))
    [Fraction(1, 2), Fraction(3, 2)]
    """
    return [
        Fraction(x, 2) for x in range(int(2 * abs(j1 - j2)), int(2 * (j1 + j2)) + 1, 2)
    ]


def _split_isobar_node(
    ingoing: list, outgoing: list
) -> tuple[Any, list[Any]] | tuple[None, None]:
    """Split node facts into the single-state side and the two-state side."""
    if (len(ingoing), len(outgoing)) == (1, 2):
        return ingoing[0], outgoing
    if (len(ingoing), len(outgoing)) == (2, 1):
        return outgoing[0], ingoing
    return None, None


def _iter_ls_couplings(
    single_spin: Fraction,
    pair_spins: list[Fraction],
    max_angular_momentum: int,
    max_spin_magnitude: float | None = None,
) -> Iterator[tuple[int, Fraction]]:
    for coupled_spin in _couple_spins(*pair_spins):
        if max_spin_magnitude is not None and coupled_spin > max_spin_magnitude:
            continue
        for ang_mom in range(max_angular_momentum + 1):
            # membership in the coupling series, not just the triangle rule: J must
            # differ from both L and S by an integer
            if single_spin in _couple_spins(Fraction(ang_mom), coupled_spin):
                yield ang_mom, coupled_spin


class SpinCoupling(EdgeQNConservationRule):
    r"""Check that some :math:`(L, S)` combination couples the spin magnitudes.

    The :math:`LS`-free counterpart of `spin_magnitude_conservation` for problem sets
    without `~.NodeQuantumNumbers.l_magnitude` and `~.NodeQuantumNumbers.s_magnitude`
    domains: instead of checking specific :math:`(L, S)` values, check whether *any*
    combination with :math:`L \leq L_\mathrm{max}` satisfies :math:`S \in \{|S_1-S_2|,
    \dots, S_1+S_2\}` and :math:`J \in \{|L-S|, \dots, L+S\}`.

    >>> from fractions import Fraction
    >>> rule = SpinCoupling(max_angular_momentum=0)
    >>> vector = {"spin_magnitude": Fraction(1)}
    >>> tensor = {"spin_magnitude": Fraction(2)}
    >>> rule([vector], [vector, tensor])
    True
    >>> scalar = {"spin_magnitude": Fraction(0)}
    >>> rule([scalar], [scalar, vector])
    False
    >>> SpinCoupling(max_angular_momentum=1)([scalar], [scalar, vector])
    True

    A half-integer pair can never couple to an integer spin, no matter the angular
    momentum:

    >>> fermion = {"spin_magnitude": Fraction(1, 2)}
    >>> SpinCoupling(max_angular_momentum=10)([vector], [vector, fermion])
    False
    """

    def __init__(
        self, max_angular_momentum: int, max_spin_magnitude: float | None = None
    ) -> None:
        self.__max_angular_momentum = max_angular_momentum
        self.__max_spin_magnitude = max_spin_magnitude

    def __call__(
        self,
        ingoing_spin_magnitudes: list[SpinMagnitudeFacts],
        outgoing_spin_magnitudes: list[SpinMagnitudeFacts],
    ) -> bool:
        single, pair = _split_isobar_node(
            ingoing_spin_magnitudes, outgoing_spin_magnitudes
        )
        if single is None or pair is None:
            return (
                sum(
                    (float(x["spin_magnitude"]) for x in ingoing_spin_magnitudes), 0.0
                ).is_integer()
                == sum(
                    (float(x["spin_magnitude"]) for x in outgoing_spin_magnitudes), 0.0
                ).is_integer()
            )
        couplings = _iter_ls_couplings(
            single["spin_magnitude"],
            [x["spin_magnitude"] for x in pair],
            self.__max_angular_momentum,
            self.__max_spin_magnitude,
        )
        return any(couplings)


class SpinParityCoupling(EdgeQNConservationRule):
    r"""Check that some :math:`(L, S)` combination couples the spins and parities.

    The :math:`LS`-free counterpart of `spin_magnitude_conservation` plus
    `parity_conservation`: in addition to the couplings of `SpinCoupling`, the angular
    momentum must satisfy :math:`P_{in} = P_{out} \cdot (-1)^L`.

    >>> from fractions import Fraction
    >>> rule = SpinParityCoupling(max_angular_momentum=2)
    >>> jpsi = {"spin_magnitude": Fraction(1), "parity": -1}
    >>> gamma = {"spin_magnitude": Fraction(1), "parity": -1}
    >>> f2 = {"spin_magnitude": Fraction(2), "parity": +1}
    >>> rule([jpsi], [gamma, f2])
    True
    >>> eta = {"spin_magnitude": Fraction(0), "parity": -1}
    >>> pion = {"spin_magnitude": Fraction(0), "parity": -1}
    >>> rule([eta], [pion, pion])
    False
    """

    def __init__(
        self, max_angular_momentum: int, max_spin_magnitude: float | None = None
    ) -> None:
        self.__max_angular_momentum = max_angular_momentum
        self.__max_spin_magnitude = max_spin_magnitude

    def __call__(
        self,
        ingoing_spin_parities: list[SpinParityFacts],
        outgoing_spin_parities: list[SpinParityFacts],
    ) -> bool:
        single, pair = _split_isobar_node(ingoing_spin_parities, outgoing_spin_parities)
        if single is None or pair is None:
            return True
        parities = [single["parity"], *(x["parity"] for x in pair)]
        if any(parity is None for parity in parities):
            return False
        if any(parity is UNKNOWN for parity in parities):
            return True
        single_parity, *pair_parities = (int(p) for p in parities)
        pair_parity = math.prod(pair_parities)
        return any(
            single_parity == pair_parity * (-1) ** ang_mom
            for ang_mom, _ in _iter_ls_couplings(
                single["spin_magnitude"],
                [x["spin_magnitude"] for x in pair],
                self.__max_angular_momentum,
                self.__max_spin_magnitude,
            )
        )


@frozen
class CParityCouplingEdgeInput:
    spin_magnitude: EdgeSpinMagnitude = field(converter=to_fraction)
    parity: EdgeParity | UNKNOWN = field(converter=to_parity)
    pid: EdgePid | None = field(converter=optional_converter(int), default=None)
    c_parity: EdgeCParity | UNKNOWN | None = field(
        converter=optional_converter(to_parity), default=None
    )


@frozen
class GParityCouplingEdgeInput:
    isospin_magnitude: EdgeIsospinMagnitude = field(converter=to_fraction)
    spin_magnitude: EdgeSpinMagnitude = field(converter=to_fraction)
    parity: EdgeParity | UNKNOWN = field(converter=to_parity)
    pid: EdgePid | None = field(converter=optional_converter(int), default=None)
    g_parity: EdgeGParity | UNKNOWN | None = field(
        converter=optional_converter(to_parity), default=None
    )


def _iter_parity_conserving_couplings(
    single: CParityCouplingEdgeInput | GParityCouplingEdgeInput,
    pair: list[CParityCouplingEdgeInput] | list[GParityCouplingEdgeInput],
    max_angular_momentum: int,
    max_spin_magnitude: float | None = None,
) -> Iterator[tuple[int, Fraction]]:
    """Iterate over the :math:`(L, S)` couplings that also conserve parity.

    If one of the parities is unknown, parity conservation cannot be checked, so all
    couplings are yielded.
    """
    single_parity = _known_parity_value(single.parity)
    pair_parities = [_known_parity_value(x.parity) for x in pair]
    known_pair_parities = [p for p in pair_parities if p is not None]
    for ang_mom, coupled_spin in _iter_ls_couplings(
        single.spin_magnitude,
        [x.spin_magnitude for x in pair],
        max_angular_momentum,
        max_spin_magnitude,
    ):
        if (
            single_parity is None
            or len(known_pair_parities) != len(pair_parities)
            or single_parity == math.prod(known_pair_parities) * (-1) ** ang_mom
        ):
            yield ang_mom, coupled_spin


def _get_pair_c_parity(
    pair: list[CParityCouplingEdgeInput] | list[GParityCouplingEdgeInput],
    ang_mom: int,
    coupled_spin: Fraction,
) -> int | None:
    """Composite :math:`C`-parity of a particle-antiparticle pair, if defined."""
    if not _is_particle_antiparticle_pair(pair[0].pid, pair[1].pid):
        return None
    if _is_boson(pair[0].spin_magnitude):
        return (-1) ** ang_mom
    if coupled_spin.denominator == 1:
        return (-1) ** int(ang_mom + coupled_spin)
    return None


class CParityCoupling(EdgeQNConservationRule):
    r"""Check that some :math:`(L, S)` combination conserves :math:`C`-parity.

    The :math:`LS`-free counterpart of `c_parity_conservation`. If all states carry a
    :math:`C`-parity, the rule checks :math:`C_{in} = C_{out}` directly. For a
    particle-antiparticle pair without individual :math:`C`-parities, the composite
    :math:`C = (-1)^L` (bosons) or :math:`C = (-1)^{L+S}` (fermions) depends on the
    coupling, so the rule checks whether *some* :math:`(L, S)` combination with :math:`L
    \leq L_\mathrm{max}` that conserves parity also conserves :math:`C`-parity.

    >>> from fractions import Fraction
    >>> rule = CParityCoupling(max_angular_momentum=1)
    >>> pi_plus = CParityCouplingEdgeInput(spin_magnitude=0, parity=-1, pid=211)
    >>> pi_minus = CParityCouplingEdgeInput(spin_magnitude=0, parity=-1, pid=-211)
    >>> rho = CParityCouplingEdgeInput(
    ...     spin_magnitude=1, parity=-1, pid=113, c_parity=-1
    ... )
    >>> rule([rho], [pi_plus, pi_minus])
    True
    >>> CParityCoupling(max_angular_momentum=0)([rho], [pi_plus, pi_minus])
    False

    Parity conservation requires an odd :math:`L` here, so a :math:`1^{-+}` state cannot
    decay to :math:`\pi^+\pi^-`, even though parity and :math:`C`-parity each allow some
    coupling on their own:

    >>> exotic = CParityCouplingEdgeInput(
    ...     spin_magnitude=1, parity=-1, pid=1, c_parity=+1
    ... )
    >>> CParityCoupling(max_angular_momentum=3)([exotic], [pi_plus, pi_minus])
    False
    """

    def __init__(
        self, max_angular_momentum: int, max_spin_magnitude: float | None = None
    ) -> None:
        self.__max_angular_momentum = max_angular_momentum
        self.__max_spin_magnitude = max_spin_magnitude

    def __call__(
        self,
        ingoing_edge_qns: list[CParityCouplingEdgeInput],
        outgoing_edge_qns: list[CParityCouplingEdgeInput],
    ) -> bool:
        c_parity_in = _multiply_c_parities(ingoing_edge_qns)
        c_parity_out = _multiply_c_parities(outgoing_edge_qns)
        if c_parity_in is not None and c_parity_out is not None:
            return c_parity_in == c_parity_out
        single, pair = _split_isobar_node(ingoing_edge_qns, outgoing_edge_qns)
        if single is None or pair is None:
            return True
        single_c_parity = _known_parity_value(single.c_parity)
        if single_c_parity is None:
            return True
        if not _is_particle_antiparticle_pair(pair[0].pid, pair[1].pid):
            return True
        return any(
            _get_pair_c_parity(pair, ang_mom, coupled_spin) == single_c_parity
            for ang_mom, coupled_spin in _iter_parity_conserving_couplings(
                single, pair, self.__max_angular_momentum, self.__max_spin_magnitude
            )
        )


def _multiply_c_parities(states: list[CParityCouplingEdgeInput]) -> int | None:
    """Product of the :math:`C`-parities, or `None` if one is undefined or unknown."""
    parities = [_known_parity_value(x.c_parity) for x in states]
    known_parities = [p for p in parities if p is not None]
    if len(known_parities) != len(parities):
        return None
    return math.prod(known_parities)


class GParityCoupling(EdgeQNConservationRule):
    r"""Check that some :math:`(L, S)` combination conserves :math:`G`-parity.

    The :math:`LS`-free counterpart of `g_parity_conservation`. If all states carry a
    :math:`G`-parity, the rule checks :math:`G_{in} = G_{out}` directly. For a
    particle-antiparticle pair without individual :math:`G`-parities, the composite
    :math:`G = C \cdot (-1)^I` depends on the coupling through :math:`C`, so the rule
    checks whether *some* :math:`(L, S)` combination with :math:`L \leq L_\mathrm{max}`
    that conserves parity also conserves :math:`G`-parity.

    >>> from fractions import Fraction
    >>> rule = GParityCoupling(max_angular_momentum=1)
    >>> pi_plus = GParityCouplingEdgeInput(
    ...     isospin_magnitude=1, spin_magnitude=0, parity=-1, pid=211
    ... )
    >>> pi_minus = GParityCouplingEdgeInput(
    ...     isospin_magnitude=1, spin_magnitude=0, parity=-1, pid=-211
    ... )
    >>> rho = GParityCouplingEdgeInput(
    ...     isospin_magnitude=1, spin_magnitude=1, parity=-1, pid=113, g_parity=+1
    ... )
    >>> rule([rho], [pi_plus, pi_minus])
    True
    >>> GParityCoupling(max_angular_momentum=0)([rho], [pi_plus, pi_minus])
    False
    >>> f0 = GParityCouplingEdgeInput(
    ...     isospin_magnitude=0, spin_magnitude=0, parity=+1, pid=9010221, g_parity=+1
    ... )
    >>> GParityCoupling(max_angular_momentum=0)([f0], [pi_plus, pi_minus])
    True
    """

    def __init__(
        self, max_angular_momentum: int, max_spin_magnitude: float | None = None
    ) -> None:
        self.__max_angular_momentum = max_angular_momentum
        self.__max_spin_magnitude = max_spin_magnitude

    def __call__(
        self,
        ingoing_edge_qns: list[GParityCouplingEdgeInput],
        outgoing_edge_qns: list[GParityCouplingEdgeInput],
    ) -> bool:
        g_parity_in = _multiply_g_parities(ingoing_edge_qns)
        g_parity_out = _multiply_g_parities(outgoing_edge_qns)
        if g_parity_in is not None and g_parity_out is not None:
            return g_parity_in == g_parity_out
        single, pair = _split_isobar_node(ingoing_edge_qns, outgoing_edge_qns)
        if single is None or pair is None:
            return True
        single_g_parity = _known_parity_value(single.g_parity)
        if single_g_parity is None:
            return True
        if not _is_particle_antiparticle_pair(pair[0].pid, pair[1].pid):
            return True
        isospin = single.isospin_magnitude
        if isospin.denominator != 1:
            return True
        return any(
            _get_pair_g_parity(pair, ang_mom, coupled_spin, isospin) == single_g_parity
            for ang_mom, coupled_spin in _iter_parity_conserving_couplings(
                single, pair, self.__max_angular_momentum, self.__max_spin_magnitude
            )
        )


def _get_pair_g_parity(
    pair: list[GParityCouplingEdgeInput],
    ang_mom: int,
    coupled_spin: Fraction,
    isospin: Fraction,
) -> int | None:
    c_parity = _get_pair_c_parity(pair, ang_mom, coupled_spin)
    if c_parity is None:
        return None
    return c_parity * (-1) ** int(isospin)


def _multiply_g_parities(states: list[GParityCouplingEdgeInput]) -> int | None:
    """Product of the :math:`G`-parities, or `None` if one is undefined or unknown."""
    parities = [_known_parity_value(x.g_parity) for x in states]
    known_parities = [p for p in parities if p is not None]
    if len(known_parities) != len(parities):
        return None
    return math.prod(known_parities)


def clebsch_gordan_helicity_to_canonical(
    ingoing_spins: list[SpinEdgeInput],
    outgoing_spins: list[SpinEdgeInput],
    interaction_qns: SpinNodeInput,
) -> bool:
    r"""Implement Clebsch–Gordan checks.

    For :math:`S_1, S_2` to :math:`S` and the :math:`L,S` to :math:`J` coupling based on
    the conversion of helicity to canonical amplitude sums.

    .. note::

        This rule does not check that the spin magnitudes couple correctly to :math:`L`
        and :math:`S`, as this is already performed by `.spin_magnitude_conservation`.

    For a production node :math:`1\,2 \to 3`, the same couplings are checked with the
    roles of the single state and the two-body pair mirrored.
    """
    if len(ingoing_spins) == 1 and len(outgoing_spins) == 2:
        return __check_two_body_helicity_to_canonical_coupling(
            ingoing_spins[0].spin_magnitude, outgoing_spins, interaction_qns
        )
    if len(ingoing_spins) == 2 and len(outgoing_spins) == 1:
        return __check_two_body_helicity_to_canonical_coupling(
            outgoing_spins[0].spin_magnitude, ingoing_spins, interaction_qns
        )
    return False


def __check_two_body_helicity_to_canonical_coupling(
    single_spin_magnitude: Fraction,
    two_body_spins: list[SpinEdgeInput],
    interaction_qns: SpinNodeInput,
) -> bool:
    spin1 = _Spin(
        two_body_spins[0].spin_magnitude,
        two_body_spins[0].spin_projection,
    )
    spin2 = _Spin(
        two_body_spins[1].spin_magnitude,
        -two_body_spins[1].spin_projection,
    )

    helicity_diff = spin1.projection + spin2.projection
    if helicity_diff != interaction_qns.s_projection:
        return False

    ang_mom = _Spin(interaction_qns.l_magnitude, interaction_qns.l_projection)

    coupled_spin = _Spin(interaction_qns.s_magnitude, helicity_diff)
    if not _check_spin_valid(coupled_spin.magnitude, coupled_spin.projection):
        return False
    single_spin = _Spin(single_spin_magnitude, helicity_diff)
    if not _check_spin_valid(single_spin.magnitude, single_spin.projection):
        return False

    if _is_clebsch_gordan_coefficient_zero(spin1, spin2, coupled_spin):
        return False

    return not _is_clebsch_gordan_coefficient_zero(ang_mom, coupled_spin, single_spin)


def helicity_conservation(
    ingoing_helicities: list[HelicityFacts],
    outgoing_helicities: list[HelicityFacts],
) -> bool:
    r"""Implementation of helicity conservation.

    For a decay node :math:`1 \to 2\,3`, check :math:`|\lambda_2-\lambda_3| \leq S_1`.
    For a production node :math:`1\,2 \to 3`, check the mirrored condition
    :math:`|\lambda_1-\lambda_2| \leq S_3`.
    """
    if len(ingoing_helicities) == 1 and len(outgoing_helicities) == 2:
        parent_spin = ingoing_helicities[0]["spin_magnitude"]
        helicities = [x["spin_projection"] for x in outgoing_helicities]
        return abs(helicities[0] - helicities[1]) <= parent_spin
    if len(ingoing_helicities) == 2 and len(outgoing_helicities) == 1:
        daughter_spin = outgoing_helicities[0]["spin_magnitude"]
        helicities = [x["spin_projection"] for x in ingoing_helicities]
        return abs(helicities[0] - helicities[1]) <= daughter_spin
    return False


@frozen
class GellMannNishijimaInput:
    charge: EdgeQN.charge = field(converter=EdgeQN.charge)
    isospin_projection: EdgeQN.isospin_projection | None = field(
        converter=optional_converter(EdgeQN.isospin_projection), default=None
    )
    strangeness: EdgeQN.strangeness | None = field(
        converter=optional_converter(EdgeQN.strangeness), default=None
    )
    charmness: EdgeQN.charmness | None = field(
        converter=optional_converter(EdgeQN.charmness), default=None
    )
    bottomness: EdgeQN.bottomness | None = field(
        converter=optional_converter(EdgeQN.bottomness), default=None
    )
    topness: EdgeQN.topness | None = field(
        converter=optional_converter(EdgeQN.topness), default=None
    )
    baryon_number: EdgeQN.baryon_number | None = field(
        converter=optional_converter(EdgeQN.baryon_number), default=None
    )
    electron_lepton_number: EdgeQN.electron_lepton_number | None = field(
        converter=optional_converter(EdgeQN.electron_lepton_number), default=None
    )
    muon_lepton_number: EdgeQN.muon_lepton_number | None = field(
        converter=optional_converter(EdgeQN.muon_lepton_number), default=None
    )
    tau_lepton_number: EdgeQN.tau_lepton_number | None = field(
        converter=optional_converter(EdgeQN.tau_lepton_number), default=None
    )


def gellmann_nishijima(edge_qns: GellMannNishijimaInput) -> bool:
    r"""Check the Gell-Mann–Nishijima formula.

    `Gell-Mann–Nishijima formula
    <https://en.wikipedia.org/wiki/Gell-Mann%E2%80%93Nishijima_formula>`_:

    .. math::

        Q = I_3 + \frac{1}{2}(B+S+C+B'+T)

    where :math:`Q` is charge (computed), :math:`I_3` is `.Spin.projection` of
    `~.Particle.isospin`, :math:`B` is `~.Particle.baryon_number`, :math:`S` is
    `~.Particle.strangeness`, :math:`C` is `~.Particle.charmness`, :math:`B'` is
    `~.Particle.bottomness`, and :math:`T` is `~.Particle.topness`.
    """

    def calculate_hypercharge(
        particle: GellMannNishijimaInput,
    ) -> float:
        """Calculate the hypercharge :math:`Y=S+C+B+T+B`."""
        return sum(
            0.0 if x is None else x
            for x in [
                particle.strangeness,
                particle.charmness,
                particle.bottomness,
                particle.topness,
                particle.baryon_number,
            ]
        )

    if (
        edge_qns.electron_lepton_number
        or edge_qns.muon_lepton_number
        or edge_qns.tau_lepton_number
    ):
        return True
    isospin_3 = Fraction(0)
    if edge_qns.isospin_projection:
        isospin_3 = edge_qns.isospin_projection
    return float(edge_qns.charge) == isospin_3 + 0.5 * calculate_hypercharge(edge_qns)  # ruff: ignore[float-equality-comparison]


@frozen
class MassEdgeInput:
    mass: EdgeQN.mass = field(converter=EdgeQN.mass)
    width: EdgeQN.width | None = field(converter=EdgeQN.width, default=None)


class MassConservation(EdgeQNConservationRule):
    """Mass conservation rule."""

    def __init__(self, width_factor: float) -> None:
        self.__width_factor = width_factor

    def __call__(
        self,
        ingoing_edge_qns: list[MassEdgeInput],
        outgoing_edge_qns: list[MassEdgeInput],
    ) -> bool:
        r"""Implements mass conservation.

        :math:`M_{out} - N \cdot W_{out} < M_{in} + N \cdot W_{in}`

        It makes sure that the net mass outgoing state :math:`M_{out}` is smaller than
        the net mass of the ingoing state :math:`M_{in}`. Also the width :math:`W` of
        the states is taken into account.
        """
        mass_in = sum(x.mass for x in ingoing_edge_qns)
        width_in = sum(x.width for x in ingoing_edge_qns if x.width)
        mass_out = sum(x.mass for x in outgoing_edge_qns)
        width_out = sum(x.width for x in outgoing_edge_qns if x.width)

        return (mass_out - self.__width_factor * width_out) < (
            mass_in + self.__width_factor * width_in
        )
