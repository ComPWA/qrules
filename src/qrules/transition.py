"""Find allowed transitions between an initial and final state."""

from __future__ import annotations

import logging
from collections import defaultdict
from enum import Enum, auto
from typing import TYPE_CHECKING, Literal, overload

import attrs
from attrs import define, field, frozen
from attrs.validators import in_

from qrules._implementers import implement_pretty_repr
from qrules.combinatorics import InitialFacts, ensure_nested_list
from qrules.particle import Particle, ParticleCollection, load_pdg
from qrules.quantum_numbers import InteractionProperties, NodeQuantumNumber
from qrules.settings import (
    DEFAULT_INTERACTION_TYPES,
    InteractionType,
    NumberOfThreads,
    create_interaction_settings,
)
from qrules.solving import (
    EdgeSettings,
    GraphSettings,
    NodeSettings,
    QNProblemSet,
    QNResult,
)
from qrules.system_control import (
    GammaCheck,
    InteractionDeterminator,
    LeptonCheck,
    create_edge_properties,
    create_node_properties,
)
from qrules.topology import (
    FrozenDict,
    FrozenTransition,
    MutableTransition,
    Topology,
    determine_reaction_channel,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from qrules.workflow import InteractionConfig


_LOGGER = logging.getLogger(__name__)

SpinFormalism = Literal[
    "helicity",
    "canonical-helicity",
    "canonical",
]
"""Name for the spin formalism to be used.

The formalism only affects which interaction properties are kept in the output: with
``"helicity"``, the angular momentum and coupled spin magnitudes are filtered from the
interaction nodes, whereas ``"canonical-helicity"`` and ``"canonical"`` keep these
:math:`LS`-combinations.
"""


def _resolve_ls_couplings(ls_couplings: bool | None, formalism: SpinFormalism) -> bool:
    """Enumerate :math:`LS`-couplings by default only if the formalism outputs them.

    >>> _resolve_ls_couplings(None, "helicity")
    False
    >>> _resolve_ls_couplings(None, "canonical-helicity")
    True
    >>> _resolve_ls_couplings(True, "helicity")
    True
    """
    if ls_couplings is None:
        return formalism != "helicity"
    return ls_couplings


UnknownParityHandling = Literal["exclude", "include"]
"""How to handle intermediate particles with an unknown parity.

- ``"exclude"``: particles with an `.UNKNOWN` parity, :math:`C`-parity, or
  :math:`G`-parity are not used as intermediate states.
- ``"include"``: such particles are used as intermediate states. The conservation rules
  cannot check an unknown parity, so the solutions contain the :math:`LS`-couplings of
  both parity hypotheses.

This setting only affects intermediate states. Initial and final state particles are
always used.
"""


class SolvingMode(Enum):
    """Types of modes for solving."""

    FAST = auto()
    """Find "likeliest" solutions only."""
    FULL = auto()
    """Find all possible solutions."""


@implement_pretty_repr
@define(on_setattr=attrs.setters.frozen)
class ExecutionInfo:
    """Conservation rules that explain why no solution was found.

    Each attribute maps a node or edge ID to rule names. The information is only kept if
    no solution was found at all.

    - **Violated** rules were checked and always failed. These explain why the reaction
      is forbidden.
    - **Not executed** rules were never checked, usually because the solver stopped
      after an earlier rule failed. They are *not* necessarily violated.

    .. seealso::

        :doc:`/usage/troubleshooting` for examples.
    """

    not_executed_node_rules: dict[int, set[str]] = field(
        factory=lambda: defaultdict(set)
    )
    """Rules per node ID that were never evaluated by the solver."""
    violated_node_rules: dict[int, set[str]] = field(factory=lambda: defaultdict(set))
    """Rules per node ID that were evaluated and never satisfied."""
    not_executed_edge_rules: dict[int, set[str]] = field(
        factory=lambda: defaultdict(set)
    )
    """Rules per edge ID that were never evaluated by the solver."""
    violated_edge_rules: dict[int, set[str]] = field(factory=lambda: defaultdict(set))
    """Rules per edge ID that were evaluated and never satisfied."""

    def _repr_markdown_(self) -> str:  # ruff: ignore[bad-dunder-method-name]
        rows = [
            "| | Violated | Not executed |",
            "|:--|:--|:--|",
        ]
        for label, violated, not_executed in (
            ("Node", self.violated_node_rules, self.not_executed_node_rules),
            ("Edge", self.violated_edge_rules, self.not_executed_edge_rules),
        ):
            for i in sorted(violated.keys() | not_executed.keys()):
                if not violated.get(i) and not not_executed.get(i):
                    continue
                rows.append(
                    f"| **{label} {i}** | {_format_rule_names(violated.get(i))}"
                    f" | {_format_rule_names(not_executed.get(i))} |"
                )
        if len(rows) == 2:
            return "*No violated or non-executed rules*"
        return "\n".join(rows)

    def extend(
        self, other: ExecutionInfo, /, intersect_violations: bool = False
    ) -> None:
        """Merge the rules of another `ExecutionInfo` into this one.

        Non-executed rules are always merged as a union. If ``intersect_violations`` is
        `True`, a rule is only kept as violated on a node or edge if it is violated in
        both results.
        """
        for key, rules in other.not_executed_node_rules.items():
            self.not_executed_node_rules[key].update(rules)

        for key, rules in other.not_executed_edge_rules.items():
            self.not_executed_edge_rules[key].update(rules)

        _merge_violations(
            self.violated_node_rules,
            other.violated_node_rules,
            intersect_violations,
        )
        _merge_violations(
            self.violated_edge_rules,
            other.violated_edge_rules,
            intersect_violations,
        )

    def clear(self) -> None:
        self.not_executed_node_rules.clear()
        self.violated_node_rules.clear()
        self.not_executed_edge_rules.clear()
        self.violated_edge_rules.clear()


def _format_rule_names(rules: set[str] | None) -> str:
    if not rules:
        return ""
    return ", ".join(f"`{rule}`" for rule in sorted(rules))


class NoSolutionsError(RuntimeError):
    """Raised when no transitions can be found for a reaction.

    Subclasses `RuntimeError` for backward compatibility.

    .. seealso::

        :doc:`/usage/troubleshooting`
    """

    @property
    def execution_info(self) -> ExecutionInfo:
        """Conservation rules that explain why no solution was found."""
        return self.args[1]


def _merge_violations(
    violations: dict[int, set[str]], other: dict[int, set[str]], intersect: bool
) -> None:
    for key, rules in other.items():
        if intersect and key in violations:
            violations[key] &= rules
        else:
            violations[key] = violations.get(key, set()) | rules


@frozen
class SolutionContainer:
    """Particle-level solutions to a `.ProblemSet`.

    Returned by `.convert_to_particle_transitions` and summarized as `.ReactionInfo` by
    `.collect_reaction_info`.
    """

    solutions: list[MutableTransition[Particle, InteractionProperties]] = field(
        factory=list
    )
    """Transitions that satisfy all conservation rules."""
    execution_info: ExecutionInfo = field(factory=ExecutionInfo)
    """Rules that were violated or could not be executed."""

    def __attrs_post_init__(self) -> None:
        if self.solutions and (
            self.execution_info.violated_node_rules
            or self.execution_info.violated_edge_rules
        ):
            msg = (
                f"Invalid {type(self).__name__}! Found {len(self.solutions)} solutions,"
                " but also violated rules."
            )
            raise ValueError(
                msg,
                self.execution_info.violated_node_rules,
                self.execution_info.violated_edge_rules,
            )

    def extend(
        self, other: SolutionContainer, intersect_violations: bool = False
    ) -> None:
        if self.solutions or other.solutions:
            self.solutions.extend(other.solutions)
            self.execution_info.clear()
        else:
            self.execution_info.extend(other.execution_info, intersect_violations)


@implement_pretty_repr
@define
class ProblemSet:
    """Particle reaction problem set as a graph-like data structure."""

    topology: Topology
    """`.Topology` over which the problem set is defined."""
    initial_facts: InitialFacts
    """Information about the initial and final state."""
    solving_settings: GraphSettings
    """Solving settings, such as conservation rules and QN-domains."""

    def to_qn_problem_set(self) -> QNProblemSet:
        interactions = {
            k: create_node_properties(v)
            for k, v in self.initial_facts.interactions.items()
        }
        states = {
            k: create_edge_properties(v) for k, v in self.initial_facts.states.items()
        }
        return QNProblemSet(
            initial_facts=MutableTransition(self.topology, states, interactions),
            solving_settings=self.solving_settings,
        )


class StateTransitionManager:
    """Main handler for decay topologies.

    .. seealso::

        :doc:`/usage/reaction` and `.generate_transitions`
    """

    def __init__(  # ruff: ignore[too-many-positional-arguments]
        self,
        initial_state: Sequence[str],
        final_state: Sequence[str],
        particle_db: ParticleCollection | None = None,
        allowed_intermediate_particles: list[str] | None = None,
        interaction_type_settings: dict[
            InteractionType, tuple[EdgeSettings, NodeSettings]
        ]
        | None = None,
        formalism: SpinFormalism = "helicity",
        topology_building: str = "isobar",
        solving_mode: SolvingMode = SolvingMode.FULL,
        reload_pdg: bool = False,
        mass_conservation_factor: float | None = 3.0,
        max_angular_momentum: int = 1,
        max_spin_magnitude: float = 2,
        ls_couplings: bool | None = None,
        number_of_threads: int | None = None,
        unknown_parity: UnknownParityHandling = "exclude",
    ) -> None:
        self.__unknown_parity: UnknownParityHandling = unknown_parity
        if number_of_threads is not None:
            NumberOfThreads.set(number_of_threads)
        self.__number_of_threads = NumberOfThreads.get()
        from qrules.workflow import (  # ruff: ignore[import-outside-top-level]
            _create_qn_filters,
            _create_topologies,
            _validate_formalism,
            filter_intermediate_particles,
        )

        if interaction_type_settings is None:
            interaction_type_settings = {}
        _validate_formalism(formalism)
        self.__formalism = formalism
        self.__particles = ParticleCollection()
        if particle_db is not None:
            self.__particles = particle_db
        self.solving_mode = solving_mode
        """Whether to search for all solutions or stop at the strongest interaction."""
        self.initial_state = list(initial_state)
        self.final_state = list(final_state)
        self.interaction_type_settings = interaction_type_settings

        self.interaction_determinators: list[InteractionDeterminator] = [
            LeptonCheck(),
            GammaCheck(),
        ]
        """Checks that are executed over selected conservation rules.

        .. seealso::

            {ref}`usage/reaction:Select interaction types`
        """
        self.final_state_groupings: list[list[list[str]]] | None = None
        self.__allowed_interaction_types: (
            list[InteractionType] | dict[int, list[InteractionType]]
        ) = DEFAULT_INTERACTION_TYPES
        filter_remove_qns, filter_ignore_qns = _create_qn_filters(formalism)
        self.filter_remove_qns: set[type[NodeQuantumNumber]] = filter_remove_qns
        self.filter_ignore_qns: set[type[NodeQuantumNumber]] = filter_ignore_qns
        topologies, use_nbody_topology = _create_topologies(
            len(initial_state), len(final_state), topology_building
        )
        self.topologies: tuple[Topology, ...] = topologies
        """`.Topology` instances over which the STM propagates quantum numbers."""
        # turn off mass conservation, in case more than one initial state
        # particle is present
        if len(initial_state) > 1:
            mass_conservation_factor = None

        if reload_pdg or len(self.__particles) == 0:
            self.__particles = load_pdg()

        if not self.interaction_type_settings:
            self.interaction_type_settings = create_interaction_settings(
                particle_db=self.__particles,
                nbody_topology=use_nbody_topology,
                mass_conservation_factor=mass_conservation_factor,
                max_angular_momentum=max_angular_momentum,
                max_spin_magnitude=max_spin_magnitude,
                ls_couplings=_resolve_ls_couplings(ls_couplings, formalism),
            )

        if allowed_intermediate_particles is None:
            self.__intermediate_particles = filter_intermediate_particles(
                self.__particles, unknown_parity=unknown_parity
            )
        else:
            self.set_allowed_intermediate_particles(allowed_intermediate_particles)

    def set_allowed_intermediate_particles(
        self, name_patterns: Iterable[str] | str, regex: bool = False
    ) -> None:
        from qrules.workflow import filter_intermediate_particles  # ruff: ignore[import-outside-top-level]

        self.__intermediate_particles = filter_intermediate_particles(
            self.__particles,
            name_patterns,
            regex,
            unknown_parity=self.__unknown_parity,
        )

    @property
    def formalism(self) -> SpinFormalism:
        return self.__formalism

    def add_final_state_grouping(self, fs_group: list[str] | list[list[str]]) -> None:
        if not isinstance(fs_group, list):
            msg = "The final state grouping has to be of type list."
            raise TypeError(msg)
        if len(fs_group) > 0:
            if self.final_state_groupings is None:
                self.final_state_groupings = []
            nested_list = ensure_nested_list(fs_group)
            self.final_state_groupings.append(nested_list)

    @overload
    def get_allowed_interaction_types(
        self,
    ) -> list[InteractionType] | dict[int, list[InteractionType]]: ...

    @overload
    def get_allowed_interaction_types(self, node_id: int) -> list[InteractionType]: ...

    def get_allowed_interaction_types(self, node_id: int | None = None):
        interaction_config = self.__create_interaction_config()
        if node_id is None:
            return interaction_config.get_allowed_interaction_types()
        return interaction_config.get_allowed_interaction_types(node_id)

    def set_allowed_interaction_types(
        self,
        allowed_interaction_types: Iterable[InteractionType],
        node_id: int | None = None,
    ) -> None:
        config = self.__create_interaction_config()
        config.set_allowed_interaction_types(allowed_interaction_types, node_id)
        self.__allowed_interaction_types = config.allowed_types

    def __create_interaction_config(self) -> InteractionConfig:
        from qrules.workflow import InteractionConfig  # ruff: ignore[import-outside-top-level]

        return InteractionConfig(
            type_settings=self.interaction_type_settings,
            allowed_types=self.__allowed_interaction_types,
            determinators=self.interaction_determinators,
        )

    def create_problem_sets(self) -> dict[float, list[ProblemSet]]:
        from qrules.workflow import create_problem_sets  # ruff: ignore[import-outside-top-level]

        return create_problem_sets(
            self.initial_state,
            self.final_state,
            particle_db=self.__particles,
            interaction_config=self.__create_interaction_config(),
            intermediate_particles=self.__intermediate_particles,
            topologies=self.topologies,
            final_state_groupings=self.final_state_groupings,
        )

    def find_solutions(
        self, problem_sets: dict[float, list[ProblemSet]]
    ) -> ReactionInfo:
        """Check for solutions for a specific set of interaction settings.

        Raises:
            NoSolutionsError: If no transitions are found. See
                :doc:`/usage/troubleshooting` for how to interpret its
                `~.NoSolutionsError.execution_info`.
        """
        from qrules.workflow import collect_reaction_info  # ruff: ignore[import-outside-top-level]

        results = self._find_particle_transitions(problem_sets)
        return collect_reaction_info(
            results,
            final_state=self.final_state,
            formalism=self.formalism,
            filter_remove_qns=self.filter_remove_qns,
            filter_ignore_qns=self.filter_ignore_qns,
        )

    def _find_particle_transitions(
        self, problem_sets: dict[float, list[ProblemSet]]
    ) -> dict[float, SolutionContainer]:
        from qrules.workflow import convert_to_particle_transitions  # ruff: ignore[import-outside-top-level]

        qn_results = self.find_quantum_number_transitions(problem_sets)
        return convert_to_particle_transitions(qn_results, self.__particles)

    def find_quantum_number_transitions(
        self, problem_sets: dict[float, list[ProblemSet]]
    ) -> dict[float, list[tuple[QNProblemSet, QNResult]]]:
        """Find allowed transitions purely in terms of quantum number sets."""
        from qrules.workflow import _to_qn_problem_sets, solve  # ruff: ignore[import-outside-top-level]

        qn_problem_sets = _to_qn_problem_sets(problem_sets)
        return solve(
            qn_problem_sets,
            self.__intermediate_particles,
            solving_mode=self.solving_mode,
            number_of_threads=self.__number_of_threads,
        )


StateTransition = FrozenTransition[Particle, InteractionProperties]
"""Transition of initial state `.Particle` instances to final state particles."""


def _sort_tuple(iterable: Iterable[StateTransition], /) -> tuple[StateTransition, ...]:
    return tuple(sorted(iterable))


@implement_pretty_repr
@frozen
class ReactionInfo:
    """Ordered collection of `StateTransition` instances."""

    transitions: tuple[StateTransition, ...] = field(converter=_sort_tuple)
    formalism: SpinFormalism = field(validator=in_(SpinFormalism.__args__))

    initial_state: FrozenDict[int, Particle] = field(init=False, repr=False, eq=False)
    final_state: FrozenDict[int, Particle] = field(init=False, repr=False, eq=False)

    def __attrs_post_init__(self) -> None:
        transition = self.transitions[0]
        object.__setattr__(self, "final_state", dict(transition.final_states))
        object.__setattr__(self, "initial_state", dict(transition.initial_states))

    def get_intermediate_particles(self) -> ParticleCollection:
        """Extract the names of the intermediate state particles."""
        particles = {
            state
            for transition in self.transitions
            for state in transition.intermediate_states.values()
        }
        return ParticleCollection(particles)

    def group_by_topology(self) -> dict[Topology, list[StateTransition]]:
        groupings = defaultdict(list)
        for transition in self.transitions:
            groupings[transition.topology].append(transition)
        return dict(groupings)

    def group_by_channel(self) -> dict[str, list[StateTransition]]:
        """Group transitions by Mandelstam channel (`.determine_reaction_channel`)."""
        groupings = defaultdict(list)
        for transition in self.transitions:
            groupings[determine_reaction_channel(transition.topology)].append(
                transition
            )
        return dict(sorted(groupings.items()))
