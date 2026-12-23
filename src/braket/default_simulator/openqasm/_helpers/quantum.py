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

from ..parser.openqasm_ast import (
    FloatLiteral,
    GateModifierName,
    Identifier,
    IntegerLiteral,
    QuantumGate,
    QuantumGateModifier,
    QuantumPhase,
    QuantumStatement,
)
from .builtins import BuiltinConstants


def invert_phase(phase: QuantumPhase) -> QuantumPhase:
    """Invert a quantum phase"""
    new_modifiers = [mod for mod in phase.modifiers if mod.modifier != GateModifierName.inv]
    new_param = FloatLiteral(-phase.argument.value)
    return QuantumPhase(new_modifiers, new_param, phase.qubits)


def is_inverted(quantum_op: QuantumGate | QuantumPhase) -> bool:
    """
    Tell whether a gate with modifiers is inverted, or if the inverse modifiers
    cancel out. Since inv @ ctrl U == ctrl @ inv U, we can accomplish this by
    only counting the inverse modifiers.
    """
    inv_modifier = QuantumGateModifier(GateModifierName.inv, None)
    num_inv_modifiers = quantum_op.modifiers.count(inv_modifier)
    return bool(num_inv_modifiers % 2)


def is_controlled(phase: QuantumPhase) -> bool:
    """
    Returns whether a quantum phase has any control modifiers. If it does, then
    it will be transformed by the interpreter into a controlled global phase gate.
    """
    for mod in phase.modifiers:
        if mod.modifier in (GateModifierName.ctrl, GateModifierName.negctrl):
            return True
    return False


def convert_phase_to_gates(controlled_phase: QuantumPhase) -> list[QuantumGate]:
    """Convert a controlled quantum phase into an equivalent sequence of quantum gates"""
    *ctrl_modifiers, last_ctrl = get_ctrl_modifiers(controlled_phase.modifiers)
    if last_ctrl.argument.value > 1:
        # A new modifier, since the statements of a gate's body share theirs.
        ctrl_modifiers.append(
            QuantumGateModifier(last_ctrl.modifier, IntegerLiteral(last_ctrl.argument.value - 1))
        )
    phase_shift = QuantumGate(
        ctrl_modifiers + get_pow_modifiers(controlled_phase.modifiers),
        Identifier("U"),
        [
            IntegerLiteral(0),
            IntegerLiteral(0),
            controlled_phase.argument,
        ],
        controlled_phase.qubits,
    )
    if last_ctrl.modifier == GateModifierName.ctrl:
        return [phase_shift]
    # U(0, 0, a) puts the phase on |1>; flipping the qubit around it puts the phase on |0>.
    pi = BuiltinConstants.PI.value
    flip = QuantumGate(
        [], Identifier("U"), [pi, IntegerLiteral(0), pi], controlled_phase.qubits[-1:]
    )
    return [flip, phase_shift, flip]


def get_ctrl_modifiers(modifiers: list[QuantumGateModifier]) -> list[QuantumGateModifier]:
    """Get the control modifiers from a list of quantum gate modifiers"""
    return [
        mod
        for mod in modifiers
        if mod.modifier in (GateModifierName.ctrl, GateModifierName.negctrl)
    ]


def get_pow_modifiers(modifiers: list[QuantumGateModifier]) -> list[QuantumGateModifier]:
    """Get the power modifiers from a list of quantum gate modifiers"""
    return [mod for mod in modifiers if mod.modifier == GateModifierName.pow]


def modify_body(
    body: list[QuantumStatement],
    do_invert: bool,
    ctrl_modifiers: list[QuantumGateModifier],
    ctrl_qubits: list[Identifier],
    pow_modifiers: list[QuantumGateModifier],
) -> list[QuantumStatement]:
    """Apply modifiers information to the definition body of a quantum gate"""
    if do_invert:
        body = list(reversed(body))
        for s in body:
            s.modifiers.insert(0, QuantumGateModifier(GateModifierName.inv, None))
    for s in body:
        # A global phase in the body is a relative phase on the control qubits.
        s.modifiers = ctrl_modifiers + pow_modifiers + s.modifiers
        s.qubits = ctrl_qubits + s.qubits
    return body
