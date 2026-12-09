"""Handles argument handling for rules.

Responsibilities are the check of requirements for rules and the creation of the
arguments from general graph property maps. The information is extracted from the type
annotations of the rules.
"""

from __future__ import annotations

import inspect
from fractions import Fraction
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    is_typeddict,
)

import attrs

from qrules.conservation_rules import (
    ConservationRule,
    EdgeQNConservationRule,
    GraphElementRule,
)
from qrules.quantum_numbers import (
    UNKNOWN,
    EdgeQuantumNumber,
    EdgeQuantumNumbers,
    NodeQuantumNumber,
    NodeQuantumNumbers,
    Parity,
    QuantumNumberType,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from attrs import AttrsInstance
    from typing_extensions import TypeForm, TypeIs

Scalar = int | float | Fraction
Rule = GraphElementRule | EdgeQNConservationRule | ConservationRule
"""Any type of rule"""

RuleKey = (
    Rule
    | type[GraphElementRule]
    | type[EdgeQNConservationRule]
    | type[ConservationRule]
)
"""A rule callable or rule class used as a priority key."""


_ElementType = TypeVar("_ElementType")

GraphElementPropertyMap = dict[QuantumNumberType[_ElementType], Scalar | None]
GraphEdgePropertyMap = GraphElementPropertyMap[EdgeQuantumNumber]
"""Type alias for a graph edge property map."""
GraphNodePropertyMap = GraphElementPropertyMap[NodeQuantumNumber]
"""Type alias for a graph node property map."""


def _is_optional(field_type: TypeForm[object], /) -> bool:
    return get_origin(field_type) is Union and type(None) in get_args(field_type)


def _qn_type_of(field_type: TypeForm[object], /) -> TypeForm[object]:
    """Get the quantum number type of a rule input field type, ignoring `.UNKNOWN`.

    A parity field can hold `.UNKNOWN` besides its quantum number type, but the rule
    still requires that quantum number.

    >>> _qn_type_of(Parity | UNKNOWN)
    <class 'qrules.quantum_numbers.Parity'>
    >>> _qn_type_of(Parity | UNKNOWN | None) == Parity | None
    True
    >>> _qn_type_of(int)
    <class 'int'>
    """
    if get_origin(field_type) is not Union:
        return field_type
    remaining = tuple(arg for arg in get_args(field_type) if arg is not UNKNOWN)
    if len(remaining) == 1:
        return remaining[0]
    return Union[remaining]  # ruff: ignore[non-pep604-annotation-union]


def _is_sequence_type(input_type: TypeForm[object], /) -> bool:
    return get_origin(input_type) in {list, tuple}


_QN_TYPE_BY_NAME: dict[str, Any] = {
    name: qn_type
    for qn_container in (EdgeQuantumNumbers, NodeQuantumNumbers)
    for name, qn_type in qn_container.__dict__.items()
    if not name.startswith("__")
}
"""Mapping of `.EdgeFacts`/`.NodeFacts` keys to their quantum number types."""


def _is_edge_quantum_number(qn_type: object, /) -> TypeIs[TypeForm[EdgeQuantumNumber]]:
    return qn_type in EdgeQuantumNumber.__args__


def _is_node_quantum_number(qn_type: object, /) -> TypeIs[TypeForm[NodeQuantumNumber]]:
    return qn_type in NodeQuantumNumber.__args__


class _CompositeArgumentCheck:
    def __init__(
        self,
        class_field_types: Sequence[TypeForm[object]],
    ) -> None:
        self.__class_field_types = class_field_types

    def __call__(
        self,
        props: GraphElementPropertyMap,
    ) -> bool:
        return all(
            class_field_type in props for class_field_type in self.__class_field_types
        )


class _TypedDictArgumentCheck:
    """Check that the required keys of a `~typing.TypedDict` rule input are present."""

    def __init__(self, typed_dict: type) -> None:
        self.__required_qn_types = [
            _QN_TYPE_BY_NAME[name]
            for name in typed_dict.__required_keys__  # ty: ignore[missing-attribute]
        ]

    def __call__(self, props: GraphElementPropertyMap) -> bool:
        return all(qn_type in props for qn_type in self.__required_qn_types)


class _TypedDictArgumentCreator:
    """Extract a `~typing.TypedDict` rule argument from a property map.

    The values are passed on as-is, without coercion.
    """

    def __init__(self, typed_dict: type) -> None:
        self.__qn_types = {
            name: _QN_TYPE_BY_NAME[name] for name in typed_dict.__annotations__
        }

    def __call__(self, props: GraphElementPropertyMap) -> dict[str, Any]:
        return {
            name: props[qn_type]
            for name, qn_type in self.__qn_types.items()
            if qn_type in props
        }


def _direct_qn_check(
    qn_type: type[EdgeQuantumNumber | NodeQuantumNumber],
) -> Callable[[GraphElementPropertyMap], bool]:
    def wrapper(props: GraphElementPropertyMap) -> bool:
        return qn_type in props

    return wrapper


def _sequence_input_check(func: Callable) -> Callable[[Sequence], bool]:
    def wrapper(states_list: Sequence[Any]) -> bool:
        if not isinstance(states_list, (list, tuple)):
            msg = "Rule evaluated with invalid argument type..."
            raise TypeError(msg)

        return all(func(x) for x in states_list)

    return wrapper


def _check_all_arguments(checks: list[Callable]) -> Callable[..., bool]:
    def wrapper(*args: Any) -> bool:
        return all(check(arg) for check, arg in zip(checks, args, strict=False))

    return wrapper


class _ValueExtractor(Generic[_ElementType]):
    def __init__(self, obj_type: TypeForm[_ElementType | None]) -> None:
        concrete_type = get_args(obj_type)[0] if _is_optional(obj_type) else obj_type
        self.__obj_type = cast("QuantumNumberType[_ElementType]", concrete_type)
        self.__function = self.__extract

        if _is_optional(obj_type):
            self.__function = self.__optional_extract

    def __call__(
        self, props: GraphElementPropertyMap[_ElementType]
    ) -> _ElementType | None:
        return self.__function(props)

    def __optional_extract(
        self, props: GraphElementPropertyMap[_ElementType]
    ) -> _ElementType | None:
        if self.__obj_type in props:
            return self.__extract(props)

        return None

    def __extract(
        self, props: GraphElementPropertyMap[_ElementType]
    ) -> _ElementType | None:
        value = props[self.__obj_type]
        if value is None:
            return None
        supertype = getattr(self.__obj_type, "__supertype__", None)
        if supertype == Parity:
            if value is UNKNOWN:
                return UNKNOWN
            return Parity(int(value))  # ty: ignore[invalid-explicit-return]
        return self.__obj_type(value)


class _CompositeArgumentCreator:
    def __init__(self, class_type: type[AttrsInstance]) -> None:
        self.__class_type = class_type
        self.__extractors = {
            class_field.name: _ValueExtractor(_qn_type_of(class_field.type))
            for class_field in attrs.fields(class_type)
        }

    def __call__(
        self,
        props: GraphElementPropertyMap,
    ) -> Any:
        return self.__class_type(**{
            arg_name: extractor(props)
            for arg_name, extractor in self.__extractors.items()
        })


def _sequence_arg_builder(func: Callable) -> Callable[[Sequence], list[Any]]:
    def wrapper(states_list: Sequence[Any]) -> list[Any]:
        if not isinstance(states_list, (list, tuple)):
            msg = "Rule evaluated with invalid argument type..."
            raise TypeError(msg)

        return [func(x) for x in states_list if x]

    return wrapper


def _build_all_arguments(checks: list[Callable]) -> Callable:
    def wrapper(*args: Any) -> list[Any]:
        # no filtering on falsy args: an empty property map (e.g. a node without LS
        # couplings) must still be built into a rule argument
        return [check(arg) for check, arg in zip(checks, args, strict=False)]

    return wrapper


class RuleArgumentHandler:
    def __init__(self) -> None:
        self.__rule_to_requirements_check: dict[Rule, Callable] = {}
        self.__rule_to_argument_builder: dict[Rule, Callable] = {}

    def __verify(self, rule_annotations: list) -> None:
        pass

    @staticmethod
    def __create_requirements_check(argument_types: list[type], /) -> Callable:
        individual_argument_checkers = []
        for input_type in argument_types:
            is_list = False
            qn_type = input_type
            if _is_sequence_type(input_type):
                qn_type = get_args(input_type)[0]
                is_list = True

            if is_typeddict(qn_type):
                qn_check_function: Callable[..., bool] = _TypedDictArgumentCheck(
                    qn_type
                )
            elif attrs.has(qn_type):
                class_field_types = [
                    field_qn_type
                    for class_field in attrs.fields(qn_type)
                    for field_qn_type in [_qn_type_of(class_field.type)]
                    if not _is_optional(field_qn_type)
                ]
                qn_check_function = _CompositeArgumentCheck(class_field_types)
            else:
                qn_check_function = _direct_qn_check(qn_type)

            if is_list:
                qn_check_function = _sequence_input_check(qn_check_function)

            individual_argument_checkers.append(qn_check_function)

        return _check_all_arguments(individual_argument_checkers)

    @staticmethod
    def __create_argument_builder(argument_types: list[type], /) -> Callable:
        individual_argument_builders = []
        for input_type in argument_types:
            is_list = False
            qn_type = input_type
            if _is_sequence_type(input_type):
                qn_type = get_args(input_type)[0]
                is_list = True

            if is_typeddict(qn_type):
                arg_builder: Callable[..., Any] = _TypedDictArgumentCreator(qn_type)
            elif attrs.has(qn_type):
                arg_builder = _CompositeArgumentCreator(qn_type)
            else:
                if _is_edge_quantum_number(qn_type):
                    arg_builder = _ValueExtractor[EdgeQuantumNumber](qn_type)
                elif _is_node_quantum_number(qn_type):
                    arg_builder = _ValueExtractor[NodeQuantumNumber](qn_type)
                else:
                    msg = (
                        f"Quantum number type {qn_type} is not supported. Has to be of"
                        " type Edge/NodeQuantumNumber."
                    )
                    raise TypeError(msg)

            if is_list:
                arg_builder = _sequence_arg_builder(arg_builder)

            individual_argument_builders.append(arg_builder)

        return _build_all_arguments(individual_argument_builders)

    def register_rule(self, rule: Rule) -> tuple[Callable, Callable]:
        if (
            rule not in self.__rule_to_requirements_check
            or rule not in self.__rule_to_argument_builder
        ):
            rule_annotations = _resolve_argument_type_hints(rule)

            # check type annotations are legal
            try:
                self.__verify(rule_annotations)
            except TypeError as exception:
                msg = f"rule {rule!s}: {exception!s}"
                raise TypeError(msg) from exception

            # then create requirements check function and add to dict
            self.__rule_to_requirements_check[rule] = self.__create_requirements_check(
                rule_annotations
            )

            # then create arguments builder function and add to dict
            self.__rule_to_argument_builder[rule] = self.__create_argument_builder(
                rule_annotations
            )

        return (
            self.__rule_to_requirements_check[rule],
            self.__rule_to_argument_builder[rule],
        )


def _resolve_argument_type_hints(rule: Rule) -> list:
    """Get the signature of a rule, with resolved type hints.

    >>> from qrules.conservation_rules import gellmann_nishijima, MassConservation
    >>> _resolve_argument_type_hints(gellmann_nishijima)
    [<class 'qrules.conservation_rules.GellMannNishijimaInput'>]
    >>> _resolve_argument_type_hints(MassConservation(width_factor=1.0))
    [list[qrules.conservation_rules.MassEdgeInput], list[qrules.conservation_rules.MassEdgeInput]]
    """
    func_signature = inspect.signature(rule)
    if not func_signature.return_annotation:
        msg = f"Missing return type annotation for rule {rule!s}"
        raise TypeError(msg)
    rule_annotations = []
    for par in func_signature.parameters.values():
        if not par.annotation:
            msg = f"missing type annotations for argument {par.name} of rule {rule!s}"
            raise TypeError(msg)
        rule_annotations.append(par.annotation)
    return rule_annotations


def get_required_qns(
    rule: Rule,
) -> tuple[set[type[EdgeQuantumNumber]], set[type[NodeQuantumNumber]]]:
    rule_annotations = []
    for par in inspect.signature(rule).parameters.values():
        if not par.annotation:
            msg = f"missing type annotations for rule {rule!s}"
            raise TypeError(msg)
        rule_annotations.append(par.annotation)

    required_edge_qns: set[type[EdgeQuantumNumber]] = set()
    required_node_qns: set[type[NodeQuantumNumber]] = set()

    for input_type in rule_annotations:
        class_type = input_type
        if _is_sequence_type(input_type):
            class_type = get_args(input_type)[0]

        for qn_type in _get_qn_types(class_type):
            if _is_edge_quantum_number(qn_type):
                required_edge_qns.add(qn_type)
            else:
                required_node_qns.add(qn_type)

    return required_edge_qns, required_node_qns


def _get_qn_types(class_type: Any) -> list[Any]:
    """Get the quantum number types behind a rule input type annotation."""
    if is_typeddict(class_type):
        return [_QN_TYPE_BY_NAME[name] for name in class_type.__annotations__]
    if attrs.has(class_type):
        return [
            get_args(field_type)[0] if _is_optional(field_type) else field_type
            for class_field in attrs.fields(class_type)
            for field_type in [_qn_type_of(class_field.type)]
        ]
    return [class_type]
