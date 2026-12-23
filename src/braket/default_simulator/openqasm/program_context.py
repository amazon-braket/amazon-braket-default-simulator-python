# Copyright Amazon.com Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from contextlib import contextmanager
from copy import copy
from dataclasses import fields
from functools import singledispatchmethod
from typing import TYPE_CHECKING, Any

import numpy as np
from sympy import Expr, Number

from braket.default_simulator.gate_operations import (
    BRAKET_GATES,
    GPhase,
    Projection,
    Reset,
    Unitary,
)
from braket.default_simulator.noise_operations import (
    AmplitudeDamping,
    BitFlip,
    Depolarizing,
    GeneralizedAmplitudeDamping,
    Kraus,
    PauliChannel,
    PhaseDamping,
    PhaseFlip,
    TwoQubitDephasing,
    TwoQubitDepolarizing,
)
from braket.ir.jaqcd.program_v1 import Results

from ._helpers.arrays import (
    convert_discrete_set_to_list,
    convert_range_def_to_range,
    convert_range_def_to_slice,
    flatten_indices,
    get_elements,
    get_type_width,
    update_value,
)
from ._helpers.casting import (
    LiteralType,
    cast_to,
    get_identifier_name,
    is_none_like,
)
from ._helpers.functions import (
    evaluate_binary_expression,
    evaluate_unary_expression,
)
from .circuit import Circuit, ClassicalRegister
from .parser.braket_pragmas import parse_braket_pragma
from .parser.openqasm_ast import (
    ArrayLiteral,
    ArrayReferenceType,
    ArrayType,
    BinaryExpression,
    BinaryOperator,
    BitType,
    BooleanLiteral,
    BoolType,
    ClassicalType,
    DiscreteSet,
    Expression,
    FloatLiteral,
    FloatType,
    GateModifierName,
    Identifier,
    IndexedIdentifier,
    IndexElement,
    IndexExpression,
    IntegerLiteral,
    IntType,
    QASMNode,
    QuantumGateDefinition,
    QuantumGateModifier,
    RangeDefinition,
    SubroutineDefinition,
    SymbolLiteral,
    UintType,
    UnaryExpression,
)
from .simulation_path import FramedVariable, SimulationPath

if TYPE_CHECKING:  # pragma: no cover
    from braket.default_simulator.simulator import BaseLocalSimulator

_SUPPORTED_OUTPUT_TYPES = (BoolType, IntType, UintType, FloatType, BitType)


class Table:
    """
    Utility class for storing and displaying items.
    """

    def __init__(self, title: str):
        self._title = title
        self._dict = {}

    def __getitem__(self, item: str):
        return self._dict[item]

    def __contains__(self, item: str):
        return item in self._dict

    def __setitem__(self, key: str, value: Any):
        self._dict[key] = value

    def items(self) -> Iterable[tuple[str, Any]]:
        return self._dict.items()

    def _longest_key_length(self) -> int:
        items = self.items()
        return max(len(key) for key, value in items) if items else None

    def __repr__(self):
        rows = [self._title]
        longest_key_length = self._longest_key_length()
        for item, value in self.items():
            rows.append(f"{item:<{longest_key_length}}\t{value}")
        return "\n".join(rows)


class QubitTable(Table):
    def __init__(self):
        super().__init__("Qubits")

    @singledispatchmethod
    def get_by_identifier(self, identifier: Identifier | IndexedIdentifier) -> tuple[int]:
        """
        Convenience method to get an element with a possibly indexed identifier.
        """
        if identifier.name.startswith("$"):
            return (int(identifier.name[1:]),)
        return self[identifier.name]

    @get_by_identifier.register
    def _(self, identifier: IndexedIdentifier) -> tuple[int]:
        """
        When identifier is an IndexedIdentifier, function returns a tuple
        corresponding to the elements referenced by the indexed identifier.
        """
        name = identifier.name.name
        primary_index = identifier.indices[0]

        def validate_qubit_in_range(qubit: int):
            if qubit >= len(self[name]):
                raise IndexError(
                    f"qubit register index `{qubit}` out of range for qubit register of length {len(self[name])} `{name}`."
                )

        if isinstance(primary_index, list):
            if len(primary_index) != 1:
                raise IndexError("Cannot index multiple dimensions for qubits.")
            primary_index = primary_index[0]
        if isinstance(primary_index, IntegerLiteral):
            validate_qubit_in_range(primary_index.value)
            target = (self[name][primary_index.value],)
        elif isinstance(primary_index, RangeDefinition):
            target = tuple(np.array(self[name])[convert_range_def_to_slice(primary_index)])
        # Discrete set
        else:
            indices = convert_discrete_set_to_list(primary_index)
            for index in indices:
                validate_qubit_in_range(index)
            target = tuple(np.array(self[name])[indices])

        if len(identifier.indices) == 1:
            return target
        elif len(identifier.indices) == 2:
            # used for gate calls on registers, index will be IntegerLiteral
            secondary_index = identifier.indices[1][0].value
            return (target[secondary_index],)
        raise IndexError("Cannot index multiple dimensions for qubits.")

    def get_qubit_size(self, identifier: Identifier | IndexedIdentifier) -> int:
        return len(self.get_by_identifier(identifier))


class ScopedTable(Table):
    """
    Scoped version of Table
    """

    def __init__(self, title):
        super().__init__(title)
        self._scopes = [{}]

    def push_scope(self) -> None:
        self._scopes.append({})

    def pop_scope(self) -> None:
        self._scopes.pop()

    @property
    def in_global_scope(self):
        return len(self._scopes) == 1

    @property
    def current_scope(self) -> dict[str, Any]:
        return self._scopes[-1]

    def __getitem__(self, item: str):
        """
        Resolve scope of item and return its value.
        """
        for scope in reversed(self._scopes):
            if item in scope:
                return scope[item]
        raise KeyError(f"Undefined key: {item}")

    def __setitem__(self, key: str, value: Any):
        """
        Set value of item in current scope.
        """
        try:
            self.get_scope(key)[key] = value
        except KeyError:
            self.current_scope[key] = value

    def __delitem__(self, key: str):
        """
        Delete item from first scope in which it exists.
        """
        for scope in reversed(self._scopes):
            if key in scope:
                del scope[key]
                return
        raise KeyError(f"Undefined key: {key}")

    def get_scope(self, key: str) -> dict[str, Any]:
        """Get the smallest scope containing the given key"""
        for scope in reversed(self._scopes):
            if key in scope:
                return scope
        raise KeyError(f"Undefined key: {key}")

    def items(self) -> Iterable[tuple[str, Any]]:
        items = {}
        for scope in reversed(self._scopes):
            for key, value in scope.items():
                if key not in items:
                    items[key] = value
        return items.items()

    def __repr__(self):
        rows = [self._title]
        longest_key_length = self._longest_key_length()
        for level, scope in enumerate(self._scopes):
            rows.append(f"SCOPE LEVEL {level}")
            for item, value in scope.items():
                rows.append(f"{item:<{longest_key_length}}\t{value}")
        return "\n".join(rows)


class SymbolTable(ScopedTable):
    """
    Scoped table used to map names to types.
    """

    class Symbol:
        def __init__(
            self,
            symbol_type: ClassicalType | LiteralType,
            const: bool = False,
        ):
            self.type = symbol_type
            self.const = const

        def __repr__(self):
            return f"Symbol<{self.type}, const={self.const}>"

    def __init__(self):
        super().__init__("Symbols")

    def add_symbol(
        self,
        name: str,
        symbol_type: ClassicalType | LiteralType | type[Identifier],
        const: bool = False,
    ) -> None:
        """
        Add a symbol to the symbol table.

        Args:
            name (str): Name of the symbol.
            symbol_type (ClassicalType | LiteralType | type[Identifier]): Type of the symbol.
                Symbols can have a literal type when they are a numeric argument to a gate
                or an integer literal loop variable.
            const (bool): Whether the variable is immutable.
        """
        self.current_scope[name] = SymbolTable.Symbol(symbol_type, const)

    def get_symbol(self, name: str) -> Symbol:
        """
        Get a symbol from the symbol table by name.

        Args:
            name (str): Name of the symbol.

        Returns:
            Symbol: The symbol object.
        """
        return self[name]

    def get_type(self, name: str) -> ClassicalType | type[LiteralType]:
        """
        Get the type of a symbol by name.

        Args:
            name (str): Name of the symbol.

        Returns:
            ClassicalType | type[LiteralType]: The type of the symbol.
        """
        return self.get_symbol(name).type

    def get_const(self, name: str) -> bool:
        """
        Get const status of a symbol by name.

        Args:
            name (str): Name of the symbol.

        Returns:
            bool: Whether the symbol is a const symbol.
        """
        return self.get_symbol(name).const


class VariableTable(ScopedTable):
    """
    Scoped table used store values for symbols. This implements the classical memory for
    the Interpreter.
    """

    def __init__(self):
        super().__init__("Data")

    def add_variable(self, name: str, value: Any) -> None:
        self.current_scope[name] = value

    def get_value(self, name: str) -> LiteralType:
        return self[name]

    @singledispatchmethod
    def get_value_by_identifier(
        self, identifier: Identifier, type_width: IntegerLiteral | None = None
    ) -> LiteralType:
        """
        Convenience method to get value with a possibly indexed identifier.
        """
        return self[identifier.name]

    @get_value_by_identifier.register
    def _(
        self, identifier: IndexedIdentifier, type_width: IntegerLiteral | None = None
    ) -> LiteralType:
        """
        When identifier is an IndexedIdentifier, function returns an ArrayLiteral
        corresponding to the elements referenced by the indexed identifier.
        """
        name = identifier.name.name
        value = self[name]
        indices = flatten_indices(identifier.indices)
        return get_elements(value, indices, type_width)

    def update_value(
        self,
        name: str,
        value: Any,
        var_type: ClassicalType,
        indices: list[IndexElement] | None = None,
    ) -> None:
        """Update value of a variable, optionally providing an index"""
        current_value = self[name]
        if indices:
            value = update_value(current_value, value, flatten_indices(indices), var_type)
        self[name] = value

    def is_initalized(self, name: str) -> bool:
        """Determine whether a declared variable is initialized"""
        return not is_none_like(self[name])


class RegisterTable(ScopedTable):
    """
    Scoped table mapping bit variable names to their ``ClassicalRegister`` handles.

    Every ``bit`` declaration creates a fresh register, so a shadowing declaration in an
    inner scope resolves to a different register than the outer one.
    """

    def __init__(self):
        super().__init__("Registers")

    def add_register(self, name: str, register: ClassicalRegister | None) -> None:
        """Record what ``name`` refers to in the current scope.

        ``None`` records a non-bit variable, so it hides a bit of the same name
        declared in an outer scope.

        TODO: Handle non-bit types explicitly instead of the ``None`` placeholder.
        """
        self.current_scope[name] = register

    def get_register(self, name: str) -> ClassicalRegister | None:
        """The register ``name`` resolves to, or ``None`` if it is not a bit variable."""
        try:
            return self[name]
        except KeyError:
            return None


class GateTable(ScopedTable):
    """
    Scoped table to implement gates.
    """

    def __init__(self):
        super().__init__("Gates")

    def add_gate(self, name: str, definition: QuantumGateDefinition) -> None:
        self[name] = definition

    def get_gate_definition(self, name: str) -> QuantumGateDefinition:
        return self[name]


class SubroutineTable(ScopedTable):
    """
    Scoped table to implement subroutines.
    """

    def __init__(self):
        super().__init__("Subroutines")

    def add_subroutine(self, name: str, definition: SubroutineDefinition) -> None:
        self[name] = definition

    def get_subroutine_definition(self, name: str) -> SubroutineDefinition:
        return self[name]


class ScopeManager:
    """
    Allows AbstractProgramContext subclasses to manage scope with the `with` keyword.
    """

    def __init__(self, context: AbstractProgramContext):
        self.context = context

    def __enter__(self):
        self.context.push_scope()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.context.pop_scope()


class AbstractProgramContext(ABC):
    """
    Interpreter state.

    Symbol table - symbols in scope
    Variable table - variable values
    Register table - classical register handles for bit variables
    Gate table - gate definitions
    Subroutine table - subroutine definitions
    Qubit mapping - mapping from logical qubits to qubit indices

    Circuit - IR build to hand off to the simulator
    """

    def __init__(self):
        self.symbol_table = SymbolTable()
        self.variable_table = VariableTable()
        self.register_table = RegisterTable()
        self.gate_table = GateTable()
        self.subroutine_table = SubroutineTable()
        self.qubit_mapping = QubitTable()
        self.scope_manager = ScopeManager(self)
        self.inputs = {}
        self.num_qubits = 0
        self.in_verbatim_box = False
        self._mcm_dependent_scopes: list[set[str]] = [set()]
        self._output_variables: dict[str, ClassicalType] = {}

    @property
    @abstractmethod
    def circuit(self):
        """The circuit being built in this context."""

    @property
    def is_branched(self) -> bool:
        """Whether mid-circuit measurement branching has occurred."""
        return False

    @property
    def supports_midcircuit_measurement(self) -> bool:
        """Whether this context supports mid-circuit measurement branching."""
        return False

    @property
    def active_paths(self) -> list[SimulationPath]:
        """The currently active simulation paths."""
        return []

    def __repr__(self):
        return "\n\n".join(
            repr(x)
            for x in (self.symbol_table, self.variable_table, self.gate_table, self.qubit_mapping)
        )

    def load_inputs(self, inputs: dict[str, Any]) -> None:
        """
        Load inputs for the circuit

        Args:
            inputs (dict[str, Any]): A dictionary containing the inputs to be loaded
        """
        for key, value in inputs.items():
            self.inputs[key] = value

    def parse_pragma(self, pragma_body: str):
        """
        Parse pragma

        Args:
            pragma_body (str): The body of the pragma statement.
        """
        return parse_braket_pragma(pragma_body, self.qubit_mapping)

    def declare_variable(
        self,
        name: str,
        symbol_type: type[LiteralType | Identifier] | ClassicalType,
        value: Any = None,
        const: bool = False,
    ) -> None:
        """
        Declare variable in current scope

        Args:
            name (str): The name of the variable
            symbol_type(ClassicalType | type[LiteralType] | type[Identifier]): The type of the variable.
            value (Any): The initial value of the variable . Defaults to None.
            const (bool): Flag indicating if the variable is constant. Defaults to False.
        """
        self.symbol_table.add_symbol(name, symbol_type, const)
        self.variable_table.add_variable(name, value)

    def declare_qubit_alias(
        self,
        name: str,
        value: Identifier,
    ) -> None:
        """
        Declare qubit alias in current scope

        Args:
            name(str): The name of the qubit alias.
            value(Identifier): The identifier representing the qubit
        """
        self.symbol_table.add_symbol(name, Identifier)
        self.variable_table.add_variable(name, value)

    def enter_scope(self) -> ScopeManager:
        """
        Allows pushing/popping scope with indentation and the `with` keyword.

        Usage:
        # inside the original scope
        ...
        with program_context.enter_scope():
            # inside a new scope
            ...
        # exited new scope, back in the original scope
        """
        return self.scope_manager

    def push_scope(self) -> None:
        """Enter a new scope"""
        self.symbol_table.push_scope()
        self.variable_table.push_scope()
        self.register_table.push_scope()
        self.gate_table.push_scope()
        self._mcm_dependent_scopes.append(set())

    def pop_scope(self) -> None:
        """Exit current scope"""
        self.symbol_table.pop_scope()
        self.variable_table.pop_scope()
        self.register_table.pop_scope()
        self.gate_table.pop_scope()
        self._mcm_dependent_scopes.pop()

    def declare_temporary(self, name: str, value: LiteralType) -> None:
        """Store an expression temporary without declaring a measurement register."""
        self.declare_variable(name, type(value), value)

    def discard_temporary(self, name: str) -> None:
        """Remove a consumed expression temporary from its declaration scope."""
        for table in (self.symbol_table, self.variable_table):
            for scope in table._scopes:
                scope.pop(name, None)
        for scope in self._mcm_dependent_scopes:
            scope.discard(name)

    @property
    def in_global_scope(self):
        return self.symbol_table.in_global_scope

    def get_type(self, name: str) -> ClassicalType | type[LiteralType]:
        """
        Get symbol type by name

        Args:
            name (str): The name of the symbol.

        Returns:
            ClassicalType | type[LiteralType]: The type of the symbol.
        """
        return self.symbol_table.get_type(name)

    def get_const(self, name: str) -> bool:
        """
        Get whether a symbol is const by name"

        Args:
            name (str): The name of the symbol.

        Returns:
            bool: True of the symbol os const, False otherwise.
        """
        return self.symbol_table.get_const(name)

    def get_value(self, name: str) -> LiteralType:
        """
        Get value of a variable by name

        Args:
            name(str): The name of the variable.

        Returns:
            LiteralType: The value of the variable.

        Raises:
            KeyError: If the variable is not found.
        """
        return self.variable_table.get_value(name)

    def get_value_by_identifier(self, identifier: Identifier | IndexedIdentifier) -> LiteralType:
        """
        Get value of a variable by identifier

        Args:
            identifier (Identifier | IndexedIdentifier): The identifier of the variable.

        Returns:
            LiteralType: The value of the variable.

        Raises:
            KeyError: If the variable is not found.
        """
        # find type width for the purpose of bitwise operations
        var_type = self.get_type(get_identifier_name(identifier))
        type_width = get_type_width(var_type)
        return self.variable_table.get_value_by_identifier(identifier, type_width)

    def is_initialized(self, name: str) -> bool:
        """
        Check whether variable is initialized by name

        Args:
            name (str): The name of the variable.

        Returns:
            bool: True if the variable is initialized, False otherwise.
        """
        return self.variable_table.is_initalized(name)

    def update_value(self, variable: Identifier | IndexedIdentifier, value: Any) -> None:
        """
        Update value by identifier, possible only a sub-index of a variable

        Args:
            variable (Identifier | IndexedIdentifier): The identifier of the variable.
            value (Any): The new value of the variable.
        """
        name = get_identifier_name(variable)
        var_type = self.get_type(name)
        indices = variable.indices if isinstance(variable, IndexedIdentifier) else None
        self.variable_table.update_value(name, value, var_type, indices)

    def resolve_index(self, name: str, value: LiteralType) -> int | SymbolLiteral:
        """Resolve a single index into ``name``, a sized classical variable or a qubit register.

        The caller evaluates the index in its own context, so a loop variable, a classical
        ``int`` or an arithmetic expression is accepted. Negative indices count back from the
        end of the target, as in OpenQASM 3. The size comes from the target's declared type:
        the width of a ``bit``, ``int`` or ``uint``, the first dimension of an array, or the
        length of a qubit register.

        Args:
            name (str): The name of the indexed variable or qubit register.
            value (LiteralType): The evaluated index.

        Returns:
            int | SymbolLiteral: The element index in ``range(size)`` when ``value`` is an
            integer, or ``value`` itself when it is symbolic, for example an expression over an
            unbound ``input int``, so the caller can handle it symbolically.

        Raises:
            TypeError: If ``name`` is not indexable, or the index is not an integer: ``value``
                is not an integer, or it is symbolic and references a variable that is not
                declared as an ``int`` or ``uint`` or has a non-integer coefficient.
            IndexError: If the index is an integer outside the target, or the target is a
                scalar ``bit`` or has size zero, so that no index is valid.
        """
        size = self._index_target_size(name)
        if not size:
            raise IndexError(f"'{name}' has size zero and cannot be indexed.")
        if isinstance(value, SymbolLiteral):
            expression = value.value
            if not expression.is_number:
                self._check_symbolic_index(name, expression)
                return value
            # A symbolic expression can simplify to a number, such as ``n - n``.
            if not expression.is_Integer:
                raise TypeError(f"Index into '{name}' must be an integer, got {expression}.")
            value = IntegerLiteral(int(expression))
        if not isinstance(value, IntegerLiteral):
            raise TypeError(
                f"Index into '{name}' must evaluate to an integer, got {type(value).__name__}."
            )
        if not -size <= value.value < size:
            raise IndexError(
                f"Index {value.value} is out of range for '{name}', which has size {size}."
            )
        return value.value % size

    def _check_symbolic_index(self, name: str, expression: Expr) -> None:
        """Check that a symbolic index into ``name`` is an integer by its types and constants."""
        for symbol in sorted(expression.free_symbols, key=str):
            symbol_type = self.get_type(str(symbol))
            if not isinstance(symbol_type, (IntType, UintType)):
                raise TypeError(
                    f"Index into '{name}' must be an integer, but '{symbol}' has type "
                    f"{_type_name(symbol_type)}."
                )
        if any(not number.is_Integer for number in expression.atoms(Number)):
            raise TypeError(f"Index into '{name}' must be an integer, got {expression}.")

    def _index_target_size(self, name: str) -> int:
        """The number of elements the first index of ``name`` selects from."""
        if name in self.qubit_mapping:
            return self.qubit_mapping.get_qubit_size(Identifier(name))
        match target_type := self.get_type(name):
            case BitType(size=None):
                # A scalar has size 0, so no index is in range.
                raise IndexError(f"'{name}' is a scalar bit and cannot be indexed.")
            case BitType(size=size) | IntType(size=size) | UintType(size=size) if size:
                return self._declared_size(name, size)
            case ArrayType(dimensions=dimensions) | ArrayReferenceType(dimensions=list(dimensions)):
                sizes = [self._declared_size(name, dimension) for dimension in dimensions]
                # Per the OpenQASM 3 spec, an array with any zero dimension has size zero.
                return 0 if 0 in sizes else sizes[0]
            case _:
                raise TypeError(
                    f"'{name}' of type {_type_name(target_type)} is not indexable: "
                    "it has no declared size."
                )

    def _declared_size(self, name: str, size: Expression) -> int:
        """The value of a size in the declared type of ``name``: a literal or a constant."""
        match size:
            case IntegerLiteral(value=value):
                return value
            case Identifier():
                return self.get_value_by_identifier(size).value
            case _:
                raise TypeError(
                    f"The size of '{name}' must be an integer literal or a constant, "
                    f"got {type(size).__name__}."
                )

    def add_qubits(self, name: str, num_qubits: int | None = 1) -> None:
        """
        Allocate additional qubits for the circuit

        Args:
            name(str): The name of the qubit register
            num_qubits (int | None): The number of qubits to allocate. Default is 1.
        """
        self.qubit_mapping[name] = tuple(range(self.num_qubits, self.num_qubits + num_qubits))
        self.num_qubits += num_qubits
        self.declare_qubit_alias(name, Identifier(name))

    def get_qubits(self, qubits: Identifier | IndexedIdentifier) -> tuple[int]:
        """
        Get qubit indices from a qubit identifier, possibly referring to a sub-index of
        a qubit register

        Args:
            qubits (Identifier | IndexedIdentifier): The identifier of the qubits.

        Returns:
            tuple[int]: The indices of the qubits.

        Raises:
            KeyError: If the qubit identifier is not found.
        """
        return self.qubit_mapping.get_by_identifier(qubits)

    def add_gate(self, name: str, definition: QuantumGateDefinition) -> None:
        """
        Add a gate definition

        Args:
            name(str): The name of the gate.
            definition (QuantumGateDefinition): The definition of the gate.

        Raises:
            ValueError: If a gate with the same name is already defined.
        """
        if self.is_user_defined_gate(name):
            raise ValueError(f"Gate {name} is already defined.")
        self.gate_table.add_gate(name, definition)

    def get_gate_definition(self, name: str) -> QuantumGateDefinition:
        """
        Get a gate definition by name

        Args:
            name (str): The name of the gate.

        Returns:
            QuantumGateDefinition: The definition of the gate.

        Raises:
            ValueError: If the gate is not defined.
        """
        try:
            return self.gate_table.get_gate_definition(name)
        except KeyError:
            raise ValueError(f"Gate {name} is not defined.")

    def is_user_defined_gate(self, name: str) -> bool:
        """
        Check whether the gate is user-defined gate

        Args:
            name (str): The name of the gate.

        Returns:
            bool: True of the gate is user-defined, False otherwise.
        """
        try:
            self.get_gate_definition(name)
        except ValueError:
            return False
        else:
            return True

    @abstractmethod
    def is_builtin_gate(self, name: str) -> bool:
        """
        Check if the gate with the given name is currently in scope as a built-in Braket gate.
        Args:
            name (str): name of the built-in Braket gate to be checked
        Returns:
            bool: True if the gate is a built-in gate, False otherwise.
        """

    def add_subroutine(self, name: str, definition: SubroutineDefinition) -> None:
        """
        Add a subroutine definition

        Args:
            name(str): The name of the subroutine.
            definition (SubroutineDefinition): The definition of the subroutine.
        """
        self.subroutine_table.add_subroutine(name, definition)

    def get_subroutine_definition(self, name: str) -> SubroutineDefinition:
        """
        Get a subroutine definition by name

        Args:
            name (str): The name of the subroutine.

        Returns:
            SubroutineDefinition: The definition of the subroutine.

        Raises:
            NameError: If the subroutine with the give name is not defined.
        """
        try:
            return self.subroutine_table.get_subroutine_definition(name)
        except KeyError:
            raise NameError(f"Subroutine {name} is not defined.")

    def add_result(self, result: Results) -> None:
        """
        Add result type to the circuit

        Args:
            result (Results): The result object representing the measurement results
        """
        raise NotImplementedError

    def add_output_declaration(self, name: str, var_type: ClassicalType) -> None:
        """Add an output variable

        Args:
            name (str): The declared output variable name.
            var_type (ClassicalType): The evaluated declared type.
        """
        raise NotImplementedError

    @property
    def output_variables(self) -> dict[str, ClassicalType]:
        """The variables declared with ``output``.

        Returns:
            dict[str, ClassicalType]: The declared type of each output variable,
            keyed by name, in declaration order.
        """
        return self._output_variables

    def add_phase(
        self,
        phase: FloatLiteral,
        qubits: list[Identifier | IndexedIdentifier] | None = None,
    ) -> None:
        """Add quantum phase instruction to the circuit"""
        # if targets overlap, duplicates will be ignored
        target = set(sum((self.get_qubits(q) for q in qubits), ())) if qubits else []
        self.add_phase_instruction(target, phase.value)

    @abstractmethod
    def add_phase_instruction(self, target, phase_value):
        """
        Add phase instruction to the circuit

        Args:
            target (int or list[int]): The target qubit or qubits to which the phase instruction is applied
            phase_value (float): The phase value to be applied
        """

    def add_builtin_gate(
        self,
        gate_name: str,
        parameters: list[FloatLiteral],
        qubits: list[Identifier | IndexedIdentifier],
        modifiers: list[QuantumGateModifier] | None = None,
    ) -> None:
        """
        Add a builtin gate instruction to the circuit

        Args:
            gate_name (str): The name of the built-in gate.
            parameters (list[FloatLiteral]): The list of the gate parameters.
            qubits (list[Identifier | IndexedIdentifier]): The list of qubits the gate acts on.
            modifiers (list[QuantumGateModifier] | None): The list of gate modifiers (optional).
        """
        target = sum(((*self.get_qubits(qubit),) for qubit in qubits), ())
        params = np.array([self.handle_parameter_value(param.value) for param in parameters])
        num_inv_modifiers = modifiers.count(QuantumGateModifier(GateModifierName.inv, None))
        power = 1
        if num_inv_modifiers % 2:
            power *= -1  # todo: replace with adjoint

        ctrl_mod_map = {
            GateModifierName.negctrl: 0,
            GateModifierName.ctrl: 1,
        }
        ctrl_modifiers = []
        for mod in modifiers:
            ctrl_mod_ix = ctrl_mod_map.get(mod.modifier)
            if ctrl_mod_ix is not None:
                ctrl_modifiers += [ctrl_mod_ix] * mod.argument.value
            if mod.modifier == GateModifierName.pow:
                power *= mod.argument.value
        self.add_gate_instruction(
            gate_name, target, params, ctrl_modifiers=ctrl_modifiers, power=power
        )

    def handle_parameter_value(self, value: float | Expr) -> Any:
        """Convert parameter value to required format. Default conversion is noop.
        Args:
            value (float | Expr): Value of the parameter
        """
        if isinstance(value, Expr):
            return value.evalf()
        return value

    @abstractmethod
    def add_gate_instruction(
        self, gate_name: str, target: tuple[int, ...], params, ctrl_modifiers: list[int], power: int
    ):
        r"""Add Braket gate to the circuit.
        Args:
            gate_name (str): name of the built-in Braket gate.
            target (tuple[int]): control_qubits + target_qubits.
            ctrl_modifiers (list[int]): Quantum state on which to control the
                operation. Must be a binary sequence of same length as number of qubits in
                `control-qubits` in target. For example "0101", [0, 1, 0, 1], 5 all represent
                controlling on qubits 0 and 2 being in the \|0⟩ state and qubits 1 and 3 being
                in the \|1⟩ state.
            power(float): Integer or fractional power to raise the gate to.
        """

    def add_custom_unitary(
        self,
        unitary: np.ndarray,
        target: tuple[int, ...],
    ) -> None:
        """Add a custom Unitary instruction to the circuit
        Args:
            unitary (np.ndarray): unitary matrix
            target (tuple[int, ...]): control_qubits + target_qubits
        """
        raise NotImplementedError

    def add_noise_instruction(
        self, noise_instruction: str, target: list[int], probabilities: list[float]
    ):
        """Add a noise instruction to the circuit

        Args:
            noise_instruction (str): The name of the noise operation
            target (list[int]): The target qubit or qubits to which the noise operation is applied.
            probabilities (list[float]): The probabilities associated with each possible outcome
                of the noise operation.
        """
        raise NotImplementedError

    def add_kraus_instruction(self, matrices: list[np.ndarray], target: list[int]):
        """Add a Kraus instruction to the circuit

        Args:
            matrices (list[ndarray]): The matrices defining the Kraus operation
            target (list[int]): The target qubit or qubits to which the Kraus operation is applied.
        """
        raise NotImplementedError

    def add_measure(
        self,
        target: tuple[int],
        classical_targets: Iterable[int] | None = None,
        **kwargs,
    ) -> None:
        """Add a measurement to the circuit.

        Args:
            target (tuple[int]): The qubit indices to measure.
            classical_targets (Iterable[int] | None): The element indices within the
                destination bit register that each measured qubit is written to.
                ``None`` when the destination is a whole register or a scalar bit,
                or when there is no destination. Contexts that support multiple
                classical registers receive the destination variable as the
                ``classical_destination`` keyword argument.
        """

    def add_barrier(self, target: list[int] | None = None) -> None:
        """Add a barrier instruction to the circuit. By defaul barrier is ignored.
        Barriers act as no-ops in simulation.

        Args:
            target (list[int] | None): The target qubits for the barrier. If None,
                applies to all qubits in the circuit.
        """

    def add_reset(self, target: list[int]) -> None:
        """Add a reset instruction to the circuit.

        Resets the specified qubits to the |0⟩ state.

        Args:
            target (list[int]): The target qubits to reset.
        """

    def add_verbatim_marker(self, marker) -> None:
        """Add verbatim markers"""

    def is_mcm_dependent(self, expression) -> bool:
        """Whether an expression depends on any mid-circuit measurement result.

        An expression is MCM-dependent when any identifier it references
        resolves (via lexical scoping) to a variable that was produced by
        a mid-circuit measurement. ``_mcm_dependent_scopes`` is populated
        by ``mark_mcm_dependent`` (for measurement destinations) and
        ``track_mcm_dependency`` (for classical assignments that transfer
        MCM-dependency from the rvalue to the lvalue); this check walks
        each referenced identifier's scope stack and stops at the scope
        where the name is declared.

        Used by the Interpreter to decide whether control flow and
        classical assignments need per-path evaluation. Expressions that
        are not MCM-dependent are evaluated once and eagerly, matching
        non-MCM behavior.

        Args:
            expression: The AST expression to check.

        Returns:
            bool: True if the expression depends on an MCM result.
        """
        return any(
            self._is_name_mcm_dependent(name) for name in self._referenced_identifiers(expression)
        )

    def _is_name_mcm_dependent(self, name: str) -> bool:
        """Whether ``name`` resolves to an MCM-dependent variable.

        Walks scopes from innermost to outermost. Returns True iff the
        scope that first contains the declared variable also has it in
        its MCM-dependency set. This prevents outer-scope MCM variables
        from leaking through inner-scope variables that shadow them.
        """
        for symbol_scope, mcm_scope in zip(
            reversed(self.symbol_table._scopes),
            reversed(self._mcm_dependent_scopes),
        ):
            if name in symbol_scope:
                return name in mcm_scope
        return False

    def track_mcm_dependency(self, lvalue_name: str, rvalue) -> None:
        """Propagate MCM-dependency through a classical assignment.

        If the rvalue references any MCM-dependent variable, the lvalue
        becomes MCM-dependent (recorded in the scope where the variable
        was declared). Otherwise, any previous MCM-dependency on the
        lvalue is cleared from its declaration scope. Subclasses that
        track per-path state (e.g., branched execution) should override
        this to extend the criterion.

        Args:
            lvalue_name: The name of the variable being assigned.
            rvalue: The AST expression being evaluated as the rvalue.
        """
        mcm_scope = self._scope_for_variable(lvalue_name)
        if self.is_mcm_dependent(rvalue):
            mcm_scope.add(lvalue_name)
        else:
            mcm_scope.discard(lvalue_name)

    def mark_mcm_dependent(self, name: str) -> None:
        """Unconditionally mark ``name`` as MCM-dependent in its declaration scope.

        Called by the Interpreter when a variable is assigned a value that
        is inherently MCM-dependent (e.g. the result of ``measure``).
        """
        self._scope_for_variable(name).add(name)

    def _scope_for_variable(self, name: str) -> set[str]:
        """Return the MCM-dependency scope matching the declaration scope of ``name``.

        ``name`` must refer to an already-declared variable; all call sites
        in the Interpreter invoke this only after ``declare_variable``.
        """
        for symbol_scope, mcm_scope in zip(
            reversed(self.symbol_table._scopes),
            reversed(self._mcm_dependent_scopes),
        ):
            if name in symbol_scope:
                return mcm_scope
        raise ValueError(f"No scope found for variable {name}")  # pragma: no cover

    @staticmethod
    def _referenced_identifiers(expression) -> set[str]:
        """Collect identifier names referenced anywhere in an AST expression.

        Recursively walks the AST, descending into unknown node types so that
        identifiers nested inside nodes like ``FunctionCall`` or ``SizeOf``
        are still discovered.
        """
        match expression:
            case Identifier(name=name):
                return {name}
            case list():
                return set().union(
                    *(AbstractProgramContext._referenced_identifiers(item) for item in expression)
                )
            case QASMNode():
                return set().union(
                    *(
                        AbstractProgramContext._referenced_identifiers(getattr(expression, f.name))
                        for f in fields(expression)
                        if f.name != "span"
                    )
                )
            case _:
                return set()

    def evaluate_condition(self, condition):
        """Evaluate a branching condition for mid-circuit measurement contexts.

        Called by the Interpreter when ``supports_midcircuit_measurement``
        is True. Implementations are generators that yield ``True`` (visit
        the if-block) or ``False`` (visit the else-block) for each group
        of simulation paths. The context manages path state between yields;
        the Interpreter decides which block to visit based on the yielded
        boolean.

        Args:
            condition: The AST condition expression.

        Yields:
            bool: ``True`` to visit the if-block, ``False`` to visit the
                else-block.
        """
        raise NotImplementedError

    def evaluate_for_range(self, set_declaration, loop_var: str, loop_type):
        """Set up each iteration of a for-loop for mid-circuit measurement.

        Called by the Interpreter when ``supports_midcircuit_measurement``
        is True. Implementations are generators that yield once per loop
        iteration after setting up the loop variable for the current
        iteration value. The Interpreter visits the loop body after each
        yield.

        Args:
            set_declaration: The AST range or discrete set expression.
            loop_var (str): The loop variable name.
            loop_type: The loop variable type.

        Yields:
            None: Signals the Interpreter to visit the loop body.
        """
        raise NotImplementedError

    def evaluate_while_condition(self, condition, evaluate=None):
        """Evaluate a while-loop condition for mid-circuit measurement.

        Called by the Interpreter when ``supports_midcircuit_measurement``
        is True. Implementations are generators that yield ``True`` when
        the loop should continue (at least one path has a true condition).
        The Interpreter visits the loop body after each ``True`` yield.
        The generator stops when no paths have a true condition.

        Args:
            condition: The AST condition expression.
            evaluate: Optional expression evaluator, called once per active
                path per condition check. Defaults to the context evaluator.

        Yields:
            bool: ``True`` to continue looping.
        """
        raise NotImplementedError

    def iter_classical_scopes(self, expression):
        """Set up iterations for classical expression evaluation in MCM contexts.

        Called by the Interpreter when ``supports_midcircuit_measurement``
        is True around operations that evaluate classical expressions
        which may depend on mid-circuit measurement results (classical
        assignments, variable declarations with initializers, etc.).
        Implementations are generators that yield once for each scope in
        which the expression should be independently evaluated (e.g.,
        once per active simulation path).

        Args:
            expression: The AST expression being evaluated. Subclasses
                may use it to flush pending side effects (e.g., mid-circuit
                measurements) referenced by the expression before iteration.

        Yields:
            None: Signals the Interpreter to evaluate the expression once.
        """
        raise NotImplementedError

    def handle_loop_continue(self):
        """Called by the interpreter when a continue statement is encountered in a loop body.

        Default behavior: no-op (continue to next iteration naturally).
        Override to raise NotImplementedError if continue is not supported.
        """

    @contextmanager
    def loop_scope(self):
        """Track control transfers belonging to the innermost loop."""
        yield

    def finish_loop_iteration(self):
        """Restore paths that continued before the end of the loop body."""

    @property
    def has_active_loop_paths(self) -> bool:
        """Whether execution may continue after path-local loop control.

        Non-simulating contexts do not track paths and always continue.
        """
        return True

    def handle_loop_break(self):
        """Called by the interpreter when a break statement is encountered in a loop body.

        Default behavior: no-op (break out of the loop naturally).
        Override to raise NotImplementedError if break is not supported.
        """


class _BreakSignal(Exception):
    """Internal signal raised when a BreakStatement is encountered during branched execution."""


class _ContinueSignal(Exception):
    """Internal signal raised when a ContinueStatement is encountered during branched execution."""


class ProgramContext(AbstractProgramContext):
    def __init__(self, circuit: Circuit | None = None, simulator: BaseLocalSimulator | None = None):
        """
        Args:
            circuit (Circuit | None): A partially-built circuit to continue building with this
                context. Default: None.
            simulator (BaseLocalSimulator | None): The `BaseLocalSimulator` responsible for
                computing measurement probabilities when branching occurs. Default: None, in which
                case branching will raise at measurement time.
        """
        super().__init__()
        self._circuit = circuit or Circuit()
        self._simulator = simulator

        # Path tracking for branched simulation (MCM support)
        self._paths: list[SimulationPath] = [SimulationPath()]
        self._active_path_indices: list[int] = [0]
        self._is_branched: bool = False
        self._shots: int = 0
        self._batch_size: int = 1
        self._pending_mcm_targets: list[_PendingMeasurement] = []
        # Each active loop owns its broken and continued paths. These paths
        # must not execute the remaining body, but still contribute shots.
        self._loop_paths: list[tuple[list[int], list[int]]] = []
        self._scope_loop_path_starts: list[tuple[list[int], int, list[int], int]] = []

    @contextmanager
    def loop_scope(self):
        """Suspend break/continue paths until their nearest loop resumes them."""
        broken_paths, continued_paths = [], []
        self._loop_paths.append((broken_paths, continued_paths))
        try:
            yield
        finally:
            self._active_path_indices.extend(broken_paths)
            self._active_path_indices.extend(continued_paths)
            self._loop_paths.pop()

    def finish_loop_iteration(self):
        """Continue paths rejoin at the next iteration, not after the branch."""
        if self._loop_paths:
            continued_paths = self._loop_paths[-1][1]
            self._active_path_indices.extend(continued_paths)
            continued_paths.clear()

    @property
    def has_active_loop_paths(self) -> bool:
        """Whether any paths remain in the current loop body."""
        return bool(self._active_path_indices)

    def handle_loop_break(self):
        """Suspend the current branched paths until the innermost loop exits.

        Returns:
            bool: Whether the signal was handled for individual paths.
        """
        if not self._is_branched or not self._loop_paths:
            return False
        self._loop_paths[-1][0].extend(self._active_path_indices)
        self._active_path_indices = []
        return True

    def handle_loop_continue(self):
        """Suspend the current branched paths until the next iteration.

        Returns:
            bool: Whether the signal was handled for individual paths.
        """
        if not self._is_branched or not self._loop_paths:
            return False
        self._loop_paths[-1][1].extend(self._active_path_indices)
        self._active_path_indices = []
        return True

    def push_scope(self) -> None:
        super().push_scope()
        self._enter_frame_for_active_paths()
        broken, continued = self._loop_paths[-1] if self._loop_paths else ([], [])
        self._scope_loop_path_starts.append((broken, len(broken), continued, len(continued)))

    def pop_scope(self) -> None:
        broken, broken_start, continued, continued_start = self._scope_loop_path_starts.pop()
        # Only paths suspended after this scope opened entered its frame.
        # Earlier breaks remain suspended without entering later iterations.
        self._exit_frame_for_paths(
            self._active_path_indices + broken[broken_start:] + continued[continued_start:]
        )
        super().pop_scope()

    def declare_temporary(self, name: str, value: LiteralType) -> None:
        self._store_variable(name, type(value), value, False)

    def discard_temporary(self, name: str) -> None:
        super().discard_temporary(name)
        for path in self._paths:
            path.variables.pop(name, None)

    @property
    def circuit(self):
        self._flush_pending_mcm_targets()
        return self._circuit

    @property
    def is_branched(self) -> bool:
        """Whether mid-circuit measurement branching has occurred."""
        self._flush_pending_mcm_targets()
        return self._is_branched

    @property
    def supports_midcircuit_measurement(self) -> bool:
        """Whether this context supports mid-circuit measurement branching."""
        return True

    def _flush_pending_mcm_targets(self) -> None:
        """Register pending measurements as end-of-circuit measurements.

        Called when interpretation is complete. Deferred measurements never
        affected control flow, so they are measurements of the final state.
        A register bit assigned after its measurement, such as ``c[0]`` in
        ``c = measure q; c[0] = 0;``, is added to the register's ``overwritten``
        set. A later measurement into that bit removes it, so the last
        measurement of a bit decides. Nothing is pending once execution has
        branched.
        """
        pending, self._pending_mcm_targets = self._pending_mcm_targets, []
        for target, register, register_indices, overwritten in pending:
            self._circuit.add_measure(target, register, register_indices)
            register.overwritten |= overwritten & set(register_indices)

    def _apply_pending_mcm_targets(self) -> None:
        """Apply every pending measurement now, in program order.

        Called when something in the program needs a deferred measurement to have
        happened: its result is read, control flow depends on it, or its qubit is
        operated on. Every pending entry is applied, not just the one that
        triggered the call, because all of them precede the current statement in
        program order.
        """
        if not self._pending_mcm_targets:
            return
        if not self._is_branched and self._shots > 0:
            self._is_branched = True
            self._initialize_paths_from_circuit()
        pending, self._pending_mcm_targets = self._pending_mcm_targets, []
        for entry in pending:
            if self._is_branched:
                self._branch_measurement(*entry)
            else:
                self._apply_pending_without_shots(entry)

    @property
    def active_paths(self) -> list[SimulationPath]:
        """The currently active simulation paths."""
        return [self._paths[i] for i in self._active_path_indices]

    def add_output_declaration(self, name: str, var_type: ClassicalType) -> None:
        """Record an OpenQASM ``output`` declaration for the simulation result flow.

        Args:
            name (str): The declared output variable name.
            var_type (ClassicalType): The evaluated declared type.

        Raises:
            NotImplementedError: If the declared type has no mapping to a schema
                output value (supported types: ``bool``, ``int``, ``uint``,
                ``float``, ``bit``, and one-dimensional arrays of those).
        """
        element_type = var_type
        if isinstance(var_type, ArrayType):
            element_type = var_type.base_type
            if len(var_type.dimensions) > 1:
                raise NotImplementedError(
                    "Only one-dimensional arrays are supported as output variables."
                )
        if not isinstance(element_type, _SUPPORTED_OUTPUT_TYPES):
            raise NotImplementedError(
                f"Output variables of type {type(element_type).__name__} are not supported."
            )
        self._output_variables[name] = var_type

    def declare_variable(
        self,
        name: str,
        symbol_type: type[LiteralType | Identifier] | ClassicalType,
        value: Any = None,
        const: bool = False,
    ) -> None:
        """Declare variable, storing per-path when branched.

        A ``bit`` declaration additionally creates a fresh classical register in
        the circuit and records the handle in ``register_table`` for the current
        scope. Any other declaration records ``None`` there, so a non-bit variable
        that shadows an outer bit is not mistaken for it. When branched, the symbol
        table is still updated (for type lookups), but the variable value is stored
        as a FramedVariable on each active path instead of in the shared variable
        table.
        """
        self._store_variable(name, symbol_type, value, const)
        if isinstance(symbol_type, BitType):
            size = _bit_register_size(symbol_type, value)
            self.register_table.add_register(name, self._circuit.declare_register(name, size))
        else:
            self.register_table.add_register(name, None)

    def _store_variable(
        self,
        name: str,
        symbol_type: type[LiteralType | Identifier] | ClassicalType,
        value: Any,
        const: bool,
    ) -> None:
        """Add the symbol and its value, per path when branched."""
        if not self._is_branched:
            super().declare_variable(name, symbol_type, value, const)
            return

        # Symbol table is shared across paths (type info only)
        self.symbol_table.add_symbol(name, symbol_type, const)
        self.variable_table.add_variable(name, None)
        # Store value per-path as a FramedVariable
        for path_idx in self._active_path_indices:
            path = self._paths[path_idx]
            path.set_variable(
                name, FramedVariable(name, symbol_type, value, const, path.frame_number)
            )

    def update_value(self, variable: Identifier | IndexedIdentifier, value: Any) -> None:
        """Update variable value, operating per-path when branched.

        When branched, updates the variable on all active paths. Indexed
        updates (e.g., ``arr[0] = 5``) are handled by reading the current
        value from the path, applying the index update, and writing back.
        A classical write does not depend on a pending measurement, so it
        does not apply it, guarded by ``_mark_overwritten``.
        """
        if not self._is_branched:
            self._mark_overwritten(variable)
            super().update_value(variable, value)
            return

        name = get_identifier_name(variable)
        var_type = self.get_type(name)
        indices = variable.indices if isinstance(variable, IndexedIdentifier) else None

        for path_idx in self._active_path_indices:
            path = self._paths[path_idx]
            framed_var = path.get_variable(name)
            framed_var.value = (
                update_value(framed_var.value, value, flatten_indices(indices), var_type)
                if indices
                else value
            )

    def _mark_overwritten(self, variable: Identifier | IndexedIdentifier) -> None:
        """Mark the elements of ``variable`` as classically written on pending
        entries. Only used before branching; once branched nothing is pending.
        """
        register = self.register_table.get_register(get_identifier_name(variable))
        if register is None:
            return
        written = set(
            self._indexed_elements(variable, register.size)
            if isinstance(variable, IndexedIdentifier)
            else range(register.size)
        )
        for _, entry_register, _, overwritten in self._pending_mcm_targets:
            if entry_register is register:
                overwritten |= written

    def _indexed_elements(self, variable: IndexedIdentifier, size: int) -> list[int]:
        """The register elements selected by an indexed bit register lvalue."""
        match flatten_indices(variable.indices)[0]:
            case RangeDefinition() as range_definition:
                return list(range(size)[convert_range_def_to_slice(range_definition)])
            case index:
                return [
                    self.resolve_index(
                        get_identifier_name(variable), self._evaluate_expression(index)
                    )
                ]

    def get_value(self, name: str) -> LiteralType:
        """Get variable value, reading from the first active path when branched."""
        if not self._is_branched:
            return super().get_value(name)

        return self._paths[self._active_path_indices[0]].get_variable(name).value

    def get_value_by_identifier(self, identifier: Identifier | IndexedIdentifier) -> LiteralType:
        """Get variable value by identifier, reading from the first active path when branched."""
        if not self._is_branched:
            return super().get_value_by_identifier(identifier)

        name = get_identifier_name(identifier)
        path = self._paths[self._active_path_indices[0]]
        framed_var = path.get_variable(name)
        # Fall back to the shared variable table for variables declared before
        # branching started and for identifiers shadowed by an inner scope
        # (e.g. gate-expansion qubit aliases).
        if framed_var is None or self._bound_in_inner_scope(name):
            return super().get_value_by_identifier(identifier)

        return framed_var.value

    def is_builtin_gate(self, name: str) -> bool:
        if name in _CLASSICAL_CONTROL_GATES:
            return True
        user_defined_gate = self.is_user_defined_gate(name)
        return name in BRAKET_GATES and not user_defined_gate

    def is_initialized(self, name: str) -> bool:
        """Check whether variable is initialized, including per-path variables when branched."""
        # If the variable has a pending MCM, flush it so the value becomes available.
        if self._pending_mcm_targets:
            self._flush_pending_mcm_for_variable(name)

        if not self._is_branched:
            return super().is_initialized(name)

        # Inner-scope bindings (e.g. gate-expansion qubit aliases) shadow the
        # per-path outer variable of the same name; defer to the scoped
        # variable-table lookup in super.
        path = self._paths[self._active_path_indices[0]]
        framed_var = path.get_variable(name)
        if framed_var is not None and not self._bound_in_inner_scope(name):
            return True
        return super().is_initialized(name)

    def _bound_in_inner_scope(self, name: str) -> bool:
        """Whether an inner gate/qubit alias shadows a per-path value.

        Ordinary classical bindings copied when branching starts remain
        authoritative in the path, including bindings in a loop's scope.
        Their shared-table entries contain the pre-branch value.
        """
        return (
            any(
                not is_none_like(scope[name])
                for scope in self.variable_table._scopes[1:]
                if name in scope
            )
            and self.get_type(name) is Identifier
        )

    def _flush_pending_mcm_for_variable(self, name: str) -> None:
        """If ``name`` resolves to a pending MCM's destination register, flush it.

        This handles the case where a measurement result is read in a plain
        assignment (e.g., ``mcm[0] = __bit_1__``) rather than in control flow.
        The matching pending measurement is branched (or added to the circuit)
        so that the variable has a value when read. Because matching is by
        register handle, a shadowing declaration of the same name never flushes
        the outer variable's measurement.
        """
        register = self.register_table.get_register(name)
        if register is not None and any(
            entry[1] is register for entry in self._pending_mcm_targets
        ):
            self._apply_pending_mcm_targets()

    def _apply_pending_without_shots(self, entry: _PendingMeasurement) -> None:
        """Register a deferred measurement when ``shots == 0``.

        There is nothing to sample, so the measurement is recorded in the circuit and
        the destination bits are set to 0 so that the program can keep reading them.
        """
        target, register, register_indices, overwritten = entry
        bound = self._circuit.add_measure(target, register, register_indices)
        # The destination may have gone out of scope (or be shadowed) by the time an
        # operation on the qubit forces the flush; then there is no variable to set.
        if self.register_table.get_register(register.name) is register:
            value = self.variable_table.get_value(register.name)
            for _, register_index in bound:
                if register_index not in overwritten:
                    value = _with_bit(value, register_index, 0)
            self.variable_table[register.name] = value

    def _flush_pending_mcm_for_qubits(self, qubits: tuple[int, ...] | list[int]) -> None:
        """Apply pending measurements if any of them targets one of ``qubits``.

        When a gate, reset, or other operation is about to be applied to a qubit
        that has a pending (deferred) measurement, the measurement must be applied
        first so that the instruction ordering is physically correct (measure
        before subsequent gate). See ``_apply_pending_mcm_targets``.
        """
        qubit_set = set(qubits)
        if any(qubit_set.intersection(entry[0]) for entry in self._pending_mcm_targets):
            self._apply_pending_mcm_targets()

    def add_phase_instruction(self, target: tuple[int], phase_value: int):
        self._flush_pending_mcm_for_qubits(target)
        phase_instruction = GPhase(target, phase_value)
        if self._is_branched:
            for path in self.active_paths:
                path.add_instruction(phase_instruction)
        else:
            self._circuit.add_instruction(phase_instruction)

    def add_gate_instruction(
        self, gate_name: str, target: tuple[int, ...], params, ctrl_modifiers: list[int], power: int
    ):
        if gate_name in _CLASSICAL_CONTROL_GATES:
            _CLASSICAL_CONTROL_GATES[gate_name](self, target, params)
            return
        self._flush_pending_mcm_for_qubits(target)
        instruction = BRAKET_GATES[gate_name](
            target, *params, ctrl_modifiers=ctrl_modifiers, power=power
        )
        if self._is_branched:
            for path in self.active_paths:
                path.add_instruction(instruction)
        else:
            self._circuit.add_instruction(instruction)

    def _handle_measure_ff(self, target: tuple[int, ...], params) -> None:
        """Translate ``measure_ff(key) q`` into a classical-destination measurement.

        The feedback key comes in via ``params``; we allocate (on first use)
        a synthetic bit variable ``__ff_<key>__`` and then delegate to
        ``add_measure`` so the measurement flows through the normal
        mid-circuit-measurement pipeline.
        """
        feedback_key = int(params[0])
        ff_var = _feedback_key_identifier(feedback_key)
        try:
            self.get_type(ff_var.name)
        except KeyError:
            # The feedback bit is not a program-level register, so it gets a detached
            # register that never contributes a measurement slot.
            self._store_variable(ff_var.name, BitType(size=None), None, False)
            self.register_table.add_register(ff_var.name, ClassicalRegister(ff_var.name, 1, -1))
        self.add_measure(target, classical_destination=ff_var)

    def _handle_cc_prx(self, target: tuple[int, ...], params) -> None:
        """Translate ``cc_prx(a1, a2, key) q`` into a classically-conditioned ``prx``.

        Uses ``evaluate_condition`` (the same control-flow hook used for
        ``if`` statements) to apply ``prx(a1, a2) q`` only on the paths
        whose ``__ff_<key>__`` bit is ``1``.
        """
        angle_1, angle_2, feedback_key = params[0], params[1], int(params[2])
        ff_var = _feedback_key_identifier(feedback_key)
        try:
            self.get_type(ff_var.name)
        except KeyError as exc:
            raise ValueError(
                f"cc_prx references feedback key {feedback_key} but no measure_ff "
                f"has been recorded for that key."
            ) from exc
        condition = BinaryExpression(
            op=_BINARY_EQUALS,
            lhs=ff_var,
            rhs=IntegerLiteral(1),
        )
        for branch in self.evaluate_condition(condition):
            if branch:
                instruction = BRAKET_GATES["prx"](
                    target, angle_1, angle_2, ctrl_modifiers=[], power=1
                )
                for path in self.active_paths:
                    path.add_instruction(instruction)

    def add_custom_unitary(
        self,
        unitary: np.ndarray,
        target: tuple[int, ...],
    ) -> None:
        self._flush_pending_mcm_for_qubits(target)
        instruction = Unitary(target, unitary)
        if self._is_branched:
            for path in self.active_paths:
                path.add_instruction(instruction)
        else:
            self._circuit.add_instruction(instruction)

    def add_noise_instruction(
        self, noise_instruction: str, target: list[int], probabilities: list[float]
    ):
        one_prob_noise_map = {
            "bit_flip": BitFlip,
            "phase_flip": PhaseFlip,
            "pauli_channel": PauliChannel,
            "depolarizing": Depolarizing,
            "two_qubit_depolarizing": TwoQubitDepolarizing,
            "two_qubit_dephasing": TwoQubitDephasing,
            "amplitude_damping": AmplitudeDamping,
            "generalized_amplitude_damping": GeneralizedAmplitudeDamping,
            "phase_damping": PhaseDamping,
        }
        self._flush_pending_mcm_for_qubits(target)
        instruction = one_prob_noise_map[noise_instruction](target, *probabilities)
        if self._is_branched:
            for path in self.active_paths:
                path.add_instruction(instruction)
        else:
            self._circuit.add_instruction(instruction)

    def add_kraus_instruction(self, matrices: list[np.ndarray], target: list[int]):
        self._flush_pending_mcm_for_qubits(target)
        instruction = Kraus(target, matrices)
        if self._is_branched:
            for path in self.active_paths:
                path.add_instruction(instruction)
        else:
            self._circuit.add_instruction(instruction)

    def add_barrier(self, target: list[int] | None = None) -> None:
        # Barriers are no-ops in simulation, but we still route them per-path
        # for consistency. The base implementation is a no-op.
        pass

    def add_reset(self, target: list[int]) -> None:
        self._flush_pending_mcm_for_qubits(target)
        if self._is_branched:
            for path in self.active_paths:
                for q in target:
                    path.add_instruction(Reset([q]))
        else:
            for q in target:
                self._circuit.add_instruction(Reset([q]))

    def add_result(self, result: Results) -> None:
        self._circuit.add_result(result)

    def add_measure(
        self,
        target: tuple[int],
        classical_targets: Iterable[int] | None = None,
        *,
        classical_destination: Identifier | IndexedIdentifier | None = None,
    ) -> None:
        """Add a measurement, with optional MCM support.

        The ``classical_destination`` keyword argument is only passed by the
        Interpreter when ``supports_midcircuit_measurement`` is True, so
        downstream subclasses that override the two-argument base signature
        are unaffected.

        Args:
            target (tuple[int]): The qubit indices to measure.
            classical_targets (Iterable[int] | None): Element indices within the
                destination register, one per qubit, as resolved by the
                Interpreter. ``None`` means the whole register.
            classical_destination (Identifier | IndexedIdentifier | None): The
                AST node for the classical variable being assigned (e.g. ``b``
                in ``b = measure q[0]``). When provided, the measurement is
                treated as a mid-circuit measurement candidate.
        """
        self._flush_pending_mcm_for_qubits(target)
        if classical_destination is None:
            # No destination: an end-of-circuit measurement into the anonymous
            # register. It never branches, even in branched mode.
            self._circuit.add_measure(target)
            return
        register, register_indices = self._resolve_destination(
            classical_destination, classical_targets, target
        )
        if self._is_branched:
            self._branch_measurement(target, register, register_indices)
        else:
            # Potential MCM: defer registration. Don't add to circuit yet;
            # if branching triggers later the measurement is applied per-path.
            # If branching never triggers, _flush_pending_mcm_targets will
            # register them in the circuit as normal end-of-circuit measurements.
            self._pending_mcm_targets.append((target, register, register_indices, set()))

    def _resolve_destination(
        self,
        classical_destination: Identifier | IndexedIdentifier,
        classical_targets: Iterable[int] | None,
        target: tuple[int, ...],
    ) -> tuple[ClassicalRegister, list[int]]:
        """Resolve a measurement destination to a register and indices within it.

        Args:
            classical_destination (Identifier | IndexedIdentifier): The destination
                variable in the program.
            classical_targets (Iterable[int] | None): Register indices resolved by the
                Interpreter for an indexed destination, or ``None`` for a whole
                register or scalar bit.
            target (tuple[int, ...]): The measured qubits, used to size a whole
                register destination.

        Returns:
            tuple[ClassicalRegister, list[int]]: The register the name resolves to in
            the current scope and the destination index within it for each measured
            qubit, aligned with ``target``.

        Raises:
            TypeError: If the destination is not a bit variable or an index is not a
                concrete integer.
            IndexError: If an index is out of range for the register (see ``resolve_index``).
            ValueError: If a whole register is measured from a different number of qubits.
        """
        name = get_identifier_name(classical_destination)
        register = self.register_table.get_register(name)
        if register is None:
            raise TypeError(f"Measurement destination '{name}' is not a bit or bit register.")
        if classical_targets is None:
            if register.size != len(target):
                raise ValueError(
                    f"Number of qubits ({len(target)}) does not match size of classical "
                    f"register '{name}' ({register.size})"
                )
            return register, list(range(len(target)))
        if not all(isinstance(index, int) for index in classical_targets):
            raise TypeError(
                f"Measurement destination '{name}' must be indexed by a concrete integer."
            )
        return register, [self.resolve_index(name, IntegerLiteral(i)) for i in classical_targets]

    def track_mcm_dependency(self, lvalue_name: str, rvalue) -> None:
        """Extend the base implementation with branched-subset detection.

        The lvalue becomes MCM-dependent if the base criterion holds or
        execution has branched into a subset of paths (making the
        assignment per-path).
        """
        if self._is_branched and len(self._active_path_indices) < len(self._paths):
            self._scope_for_variable(lvalue_name).add(lvalue_name)
        else:
            super().track_mcm_dependency(lvalue_name, rvalue)

    def _evaluate_expression(self, expression):
        """Lightweight expression evaluator for per-path condition evaluation.

        Evaluates an AST expression to a concrete value using the current
        active path's variable state. This replaces the need for storing
        a reference to the Interpreter's visit method.

        Args:
            expression: The AST expression node to evaluate.

        Returns:
            LiteralType: The evaluated concrete value.
        """
        match expression:
            case (
                BooleanLiteral()
                | IntegerLiteral()
                | FloatLiteral()
                | ArrayLiteral()
                | SymbolLiteral()
            ):
                return expression
            case Identifier():
                return self.get_value_by_identifier(expression)
            case BinaryExpression(lhs=lhs, rhs=rhs, op=op):
                return evaluate_binary_expression(
                    self._evaluate_expression(lhs),
                    self._evaluate_expression(rhs),
                    op,
                )
            case UnaryExpression(expression=inner, op=op):
                return evaluate_unary_expression(self._evaluate_expression(inner), op)
            case IndexExpression(collection=collection, index=index):
                return get_elements(
                    self._evaluate_expression(collection),
                    self._evaluate_expression(index),
                    get_type_width(self.get_type(get_identifier_name(collection))),
                )
            case RangeDefinition(start=start, end=end, step=step):
                return RangeDefinition(
                    self._evaluate_expression(start) if start else None,
                    self._evaluate_expression(end),
                    self._evaluate_expression(step) if step else None,
                )
            case DiscreteSet(values=values):
                return DiscreteSet(values=[self._evaluate_expression(v) for v in values])
            case list():
                return [self._evaluate_expression(item) for item in expression]
            # The interpreter pre-evaluates unsupported node types (e.g., FunctionCall,
            # SizeOf) before reaching this method; this is defensive programming.
            case _:  # pragma: no cover
                raise TypeError(  # pragma: no cover
                    f"Cannot evaluate expression of type {type(expression).__name__}"
                )

    def iter_classical_scopes(self, expression):
        """Yield once per active path for classical expression evaluation.

        Before iteration, flushes any pending mid-circuit measurements
        referenced by ``expression`` so that branching happens before the
        iteration count is decided. When multiple paths are active, yields
        once per path after setting it as the sole active path, so that
        expression evaluation reads from that path's variable state.
        Restores all paths after iteration.

        Args:
            expression: The AST expression being evaluated. Any identifiers
                it references that match pending MCMs will be flushed
                before iteration.

        Yields:
            None: Signals the Interpreter to evaluate the expression.
        """
        for name in self._referenced_identifiers(expression):
            self._flush_pending_mcm_for_variable(name)

        if not self._is_branched or len(self._active_path_indices) <= 1:
            yield
            return

        saved_active = list(self._active_path_indices)
        surviving_paths = []
        for path_idx in saved_active:
            self._focus_on_path(path_idx)
            yield
            surviving_paths.extend(self._active_path_indices)
        self._active_path_indices = surviving_paths

    def evaluate_condition(self, condition):
        """Evaluate a branching condition, yielding per-path branch decisions.

        Yields ``True`` (visit if-block) or ``False`` (visit else-block)
        for each group of simulation paths. Manages path state and frames
        between yields.

        Only called by the Interpreter when the condition is MCM-dependent,
        which implies either an active branched state or a pending MCM that
        is applied on entry (branching when ``shots > 0``, see
        ``_apply_pending_mcm_targets``).

        Args:
            condition: The AST condition expression.

        Yields:
            bool: Branch decision for the current path group.
        """
        self._apply_pending_mcm_targets()

        saved_active = list(self._active_path_indices)
        true_paths = []
        false_paths = []

        for path_idx in saved_active:
            self._focus_on_path(path_idx)
            if cast_to(BooleanLiteral, self._evaluate_expression(condition)).value:
                true_paths.append(path_idx)
            else:
                false_paths.append(path_idx)

        surviving_paths = []
        branches = [(idx, True) for idx in true_paths] + [(idx, False) for idx in false_paths]
        branch_index = -1
        try:
            for branch_index, (path_idx, branch) in enumerate(branches):
                self._focus_on_path(path_idx)
                self._enter_frame_for_active_paths()
                broken, continued = self._loop_paths[-1] if self._loop_paths else ([], [])
                broken_start, continued_start = len(broken), len(continued)
                try:
                    yield branch
                finally:
                    # A control transfer removes paths from the active set.
                    # They still need to leave every enclosing branch frame.
                    self._exit_frame_for_paths(
                        self._active_path_indices
                        + broken[broken_start:]
                        + continued[continued_start:]
                    )
                    surviving_paths.extend(self._active_path_indices)
        finally:
            self._active_path_indices = surviving_paths + [
                idx for idx, _ in branches[branch_index + 1 :]
            ]

    def evaluate_for_range(self, set_declaration, loop_var: str, loop_type):
        """Set up each for-loop iteration, yielding once per iteration.

        Evaluates the range/set per-path (different paths may see different
        values because MCM results can differ). Each initial path and any
        descendants created in its body use the same remaining range values.

        Only called by the Interpreter when the range/set is MCM-dependent,
        which implies either an active branched state or a pending MCM that
        is applied on entry (branching when ``shots > 0``, see
        ``_apply_pending_mcm_targets``).

        Args:
            set_declaration: The AST range or discrete set expression.
            loop_var (str): The loop variable name.
            loop_type: The loop variable type.

        Yields:
            None: Signals the Interpreter to visit the loop body.
        """
        self._apply_pending_mcm_targets()

        saved_active = list(self._active_path_indices)

        # Evaluate the range/set once per path so each path gets its own
        # iteration values. MCM-dependent expressions can produce different
        # values on different paths (e.g., [0:b+3] where b differs per path).
        per_path_values: dict[int, list] = {}
        for path_idx in saved_active:
            self._focus_on_path(path_idx)
            index = self._evaluate_expression(set_declaration)
            per_path_values[path_idx] = (
                [IntegerLiteral(x) for x in convert_range_def_to_range(index)]
                if isinstance(index, RangeDefinition)
                else list(index.values)
            )

        # Enter a new frame on all paths so the loop variable is scoped
        # to this for-loop and cleaned up on exit.
        self._active_path_indices = saved_active
        self._enter_frame_for_active_paths()

        finished_paths = []
        initial_index = -1
        broken, continued = self._loop_paths[-1] if self._loop_paths else ([], [])
        try:
            # A path's range is evaluated once. Its descendants inherit the
            # remaining iterations, without looking up newly-created path IDs
            # in the original range map.
            for initial_index, initial_path in enumerate(saved_active):
                self._focus_on_path(initial_path)
                for value in per_path_values[initial_path]:
                    if not self._active_path_indices:
                        break
                    for path_idx in self._active_path_indices:
                        path = self._paths[path_idx]
                        path.set_variable(
                            loop_var,
                            FramedVariable(loop_var, loop_type, value, False, path.frame_number),
                        )
                    yield
                finished_paths.extend(self._active_path_indices)
                self._active_path_indices = []
        finally:
            self._active_path_indices += finished_paths + saved_active[initial_index + 1 :]
            self._exit_frame_for_paths(self._active_path_indices + broken + continued)

    def evaluate_while_condition(self, condition, evaluate=None):
        """Evaluate a while-loop condition, yielding ``True`` per iteration.

        Evaluates the condition per-path each iteration. Yields ``True``
        when at least one path has a true condition. Stops when no paths
        remain true.

        Only called by the Interpreter when the condition is MCM-dependent,
        which implies either an active branched state or a pending MCM that
        is applied on entry (branching when ``shots > 0``, see
        ``_apply_pending_mcm_targets``).

        Args:
            condition: The AST condition expression.
            evaluate: Optional expression evaluator, called once per active
                path per condition check. Defaults to the context evaluator.

        Yields:
            bool: ``True`` to continue looping.
        """
        self._apply_pending_mcm_targets()
        evaluate = evaluate or self._evaluate_expression

        self._enter_frame_for_active_paths()

        exited_paths = []
        broken, continued = self._loop_paths[-1] if self._loop_paths else ([], [])
        broken_start, continued_start = len(broken), len(continued)
        try:
            while self._active_path_indices:
                still_true = []
                for path_idx in list(self._active_path_indices):
                    self._focus_on_path(path_idx)
                    if cast_to(BooleanLiteral, evaluate(condition)).value:
                        still_true.extend(self._active_path_indices)
                    else:
                        exited_paths.extend(self._active_path_indices)
                self._active_path_indices = still_true
                if not still_true:
                    break
                yield True
        finally:
            self._active_path_indices += exited_paths
            # A static loop may already have suspended paths before its
            # condition became MCM-dependent. Those never entered this frame.
            self._exit_frame_for_paths(
                self._active_path_indices + broken[broken_start:] + continued[continued_start:]
            )

    def _enter_frame_for_active_paths(self) -> None:
        """Enter a new variable scope frame for all active paths."""
        for path_idx in self._active_path_indices:
            self._paths[path_idx].enter_frame()

    def _focus_on_path(self, path_idx: int) -> None:
        """Temporarily narrow execution to a single simulation path.

        Subsequent reads and writes of classical state will affect only
        this path, which is essential for per-path expression evaluation
        and variable updates.
        """
        self._active_path_indices = [path_idx]

    def _exit_frame_for_paths(self, path_indices: list[int]) -> None:
        """Unwind frames on both active and suspended control-transfer paths."""
        for path_idx in path_indices:
            path = self._paths[path_idx]
            # exit_frame expects the previous frame number
            path.exit_frame(path.frame_number - 1)

    def _record_measurement_outcomes(
        self,
        target: tuple[int, ...],
        register: ClassicalRegister,
        bound: list[tuple[ClassicalRegister, int]],
        overwritten: set[int] = frozenset(),
    ) -> None:
        """Record the outcomes of a just-branched measurement on every active path.

        After ``_measure_and_branch`` has branched paths and recorded per-qubit
        outcomes, each path stores the outcome under the ``(register, element)``
        it was bound to (this is what the simulator reports in ``measurements``),
        and the classical variable (e.g. ``b`` in ``b = measure q[0]``) is updated
        so the program can read it.

        Args:
            target (tuple[int, ...]): The measured qubits.
            register (ClassicalRegister): The destination register.
            bound (list[tuple[ClassicalRegister, int]]): The ``(register, element)``
                each qubit was bound to, as returned by ``Circuit.add_measure``.
            overwritten (set[int]): Register indices classically written after the
                measurement was deferred. Their outcome is recorded but not written
                into the variable, so the program's value stands.
        """
        # A deferred measurement may be flushed after its destination went out of
        # scope (or was shadowed); the outcome is still recorded for ``measurements``
        # but there is no program variable left to update.
        in_scope = self.register_table.get_register(register.name) is register
        for path_idx in self._active_path_indices:
            path = self._paths[path_idx]
            framed_var = path.get_variable(register.name) if in_scope else None
            for qubit_idx, slot in zip(target, bound, strict=True):
                outcome = path.measurements[qubit_idx][-1]
                path.mcm_outcomes[slot] = outcome
                if framed_var is not None and slot[1] not in overwritten:
                    framed_var.value = _with_bit(framed_var.value, slot[1], outcome)

    def _initialize_paths_from_circuit(self) -> None:
        """Transfer existing circuit instructions and variables to the initial SimulationPath.

        Called once when the first mid-circuit measurement occurs. Copies all
        instructions accumulated in the Circuit so far into the first path,
        sets the path's shot allocation to the total shots, and copies all
        existing variables from the shared variable table to the path.
        """
        initial_path = self._paths[0]
        initial_path._instructions = [copy(ins) for ins in self._circuit.instructions]
        initial_path.shots = self._shots

        for frame_number, (variables, symbols) in enumerate(
            zip(self.variable_table._scopes, self.symbol_table._scopes, strict=True)
        ):
            for name, value in variables.items():
                symbol = symbols[name]
                fv = FramedVariable(
                    name=name,
                    var_type=symbol.type,
                    value=value,
                    is_const=bool(symbol.const),
                    frame_number=frame_number,
                )
                initial_path.set_variable(name, fv)

    def _branch_measurement(
        self,
        target: tuple[int, ...],
        register: ClassicalRegister,
        register_indices: list[int],
        overwritten: set[int] = frozenset(),
    ) -> None:
        """Apply a measurement with a classical destination in branched mode.

        Samples and branches every active path on each measured qubit, records the
        measurement in the circuit's register model, and stores the per-path
        outcomes (see ``_record_measurement_outcomes``).
        """
        self._measure_and_branch(target)
        bound = self._circuit.add_measure(target, register, register_indices)
        self._record_measurement_outcomes(target, register, bound, overwritten)

    def _measure_and_branch(self, target: tuple[int]) -> None:
        """Sample outcomes per active path and branch with proportional shot
        allocation.

        For each qubit in target, for each active path:
        1. Ask the subclass-supplied ``_get_qubit_samples`` for
           ``path.shots`` sampled bit outcomes of the qubit on this path.
        2. Split the path: one child gets shots that measured 0, the other
           gets shots that measured 1.
        3. If one outcome has 0 shots, don't create that branch (deterministic
           case).
        4. Remove paths with 0 shots from the active set.
        """
        for qubit_idx in target:
            new_active_indices = []
            for path_idx in list(self._active_path_indices):
                self._branch_single_qubit(path_idx, qubit_idx, new_active_indices)
            self._active_path_indices = new_active_indices

    def _branch_single_qubit(
        self, path_idx: int, qubit_idx: int, new_active_indices: list[int]
    ) -> None:
        """Branch a single path on a single qubit measurement."""
        path = self._paths[path_idx]

        # Defer to the concrete simulator to sample the target qubit's bit for
        # each of ``path.shots`` shots; then the shot-split is just a tally.
        qubit_samples = self._get_qubit_samples(path, qubit_idx)
        path_shots = path.shots
        shots_for_1 = int(np.sum(qubit_samples))
        shots_for_0 = path_shots - shots_for_1

        if shots_for_1 == 0 or shots_for_0 == 0:
            # Deterministic outcome — no branching needed
            outcome = 0 if shots_for_1 == 0 else 1

            path.add_instruction(Projection([qubit_idx], outcome=outcome))
            path.record_measurement(qubit_idx, outcome)

            new_active_indices.append(path_idx)
            return

        # Non-deterministic: branch into two paths

        # Path for outcome 0: update existing path in place
        path.add_instruction(Projection([qubit_idx], outcome=0))
        path.record_measurement(qubit_idx, 0)
        path.shots = shots_for_0
        new_active_indices.append(path_idx)

        # Path for outcome 1: create a new branched path by copying the
        # outcome-0 path and overriding the trailing projection/measurement.
        new_path = path.branch()
        new_path._instructions[-1] = Projection([qubit_idx], outcome=1)
        new_path._measurements[qubit_idx][-1] = 1
        new_path.shots = shots_for_1

        new_path_idx = len(self._paths)
        self._paths.append(new_path)
        new_active_indices.append(new_path_idx)

    def _get_qubit_samples(self, path: SimulationPath, qubit_idx: int) -> np.ndarray:
        if self._simulator is None:
            raise RuntimeError(
                "ProgramContext has no simulator to sample measurement outcomes. "
                "Construct it via ``BaseLocalSimulator.create_program_context`` or pass "
                "``simulator=...`` to provide one."
            )
        # Build a contiguous qubit map covering only the qubits this path actually touches
        used = {qubit_idx}
        for ins in path.instructions:
            used.update(ins.targets)
        qubit_map = {q: i for i, q in enumerate(sorted(used))}
        qubit_count = len(qubit_map)
        sim = self._simulator.initialize_simulation(
            qubit_count=qubit_count, shots=path.shots, batch_size=self._batch_size
        )
        remapped = []
        for ins in path.instructions:
            new_ins = copy(ins)
            new_ins._targets = tuple(qubit_map[q] for q in ins.targets)
            remapped.append(new_ins)
        sim.evolve(remapped)
        samples = np.asarray(sim.retrieve_samples())
        return (samples >> (qubit_count - 1 - qubit_map[qubit_idx])) & 1


_BINARY_EQUALS = getattr(BinaryOperator, "==")

# (target qubits, destination register, destination register index per qubit,
#  register indices classically written after the measurement, so never written back)
_PendingMeasurement = tuple[tuple[int, ...], ClassicalRegister, list[int], set[int]]


def _type_name(symbol_type: ClassicalType | type) -> str:
    """The name of a symbol type, which is a ``ClassicalType`` or, for some symbols, a class."""
    return getattr(symbol_type, "__name__", type(symbol_type).__name__)


def _bit_register_size(bit_type: BitType, value: Any) -> int:
    """Number of elements of a ``bit`` variable.

    Sized declarations carry an evaluated ``IntegerLiteral`` size. Subroutine
    parameters keep their unevaluated type, so fall back to the width of the
    value passed in. An unsized ``bit`` is a register of size 1.
    """
    if isinstance(bit_type.size, IntegerLiteral):
        return bit_type.size.value
    if isinstance(value, ArrayLiteral):
        return len(value.values)
    return 1


def _with_bit(value: Any, element: int, bit: int) -> Any:
    """Return ``value`` with register element ``element`` set to ``bit``.

    A sized bit register is an ``ArrayLiteral`` and is updated in place; a scalar
    ``bit`` (a register of size 1) is replaced by the new literal. Register elements
    are stored as ``BooleanLiteral`` so the register can still be cast to its
    declared ``bit[n]`` type (e.g. when copied with ``out = c``).
    """
    if isinstance(value, ArrayLiteral):
        value.values[element] = BooleanLiteral(value=bool(bit))
        return value
    return IntegerLiteral(value=bit)


def _feedback_key_identifier(feedback_key: int) -> Identifier:
    """Return the synthetic bit-variable Identifier used for a feedback key.

    ``measure_ff(key)`` writes its result into this variable and
    ``cc_prx(..., key)`` reads from it. The name namespace is unlikely to
    collide with user variables.
    """
    return Identifier(name=f"__ff_{int(feedback_key)}__")


_CLASSICAL_CONTROL_GATES = {
    "measure_ff": ProgramContext._handle_measure_ff,
    "cc_prx": ProgramContext._handle_cc_prx,
}
