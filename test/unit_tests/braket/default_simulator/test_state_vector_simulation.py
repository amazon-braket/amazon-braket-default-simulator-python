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

from collections import Counter

import numpy as np
import pytest

from braket.default_simulator import gate_operations, observables
from braket.default_simulator.density_matrix_simulation import DensityMatrixSimulation
from braket.default_simulator.linalg_utils import controlled_matrix
from braket.default_simulator.state_vector_simulation import StateVectorSimulation

evolve_testdata = [
    ([gate_operations.Hadamard([0])], 1, [0.70710678, 0.70710678], [0.5, 0.5]),
    ([gate_operations.PauliX([0])], 1, [0, 1], [0, 1]),
    ([gate_operations.PauliY([0])], 1, [0, 1j], [0, 1]),
    ([gate_operations.PauliX([0]), gate_operations.PauliZ([0])], 1, [0, -1], [0, 1]),
    ([gate_operations.PauliX([0]), gate_operations.CX([0, 1])], 2, [0, 0, 0, 1], [0, 0, 0, 1]),
    ([gate_operations.PauliX([0]), gate_operations.CY([0, 1])], 2, [0, 0, 0, 1j], [0, 0, 0, 1]),
    ([gate_operations.PauliX([0]), gate_operations.CZ([0, 1])], 2, [0, 0, 1, 0], [0, 0, 1, 0]),
    ([gate_operations.PauliX([0]), gate_operations.Swap([0, 1])], 2, [0, 1, 0, 0], [0, 1, 0, 0]),
    ([gate_operations.PauliX([0]), gate_operations.ISwap([0, 1])], 2, [0, 1j, 0, 0], [0, 1, 0, 0]),
    (
        [gate_operations.PauliX([0]), gate_operations.Swap([0, 2])],
        3,
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
    ),
    ([gate_operations.PauliX([0]), gate_operations.S([0])], 1, [0, 1j], [0, 1]),
    ([gate_operations.PauliX([0]), gate_operations.Si([0])], 1, [0, -1j], [0, 1]),
    (
        [gate_operations.PauliX([0]), gate_operations.T([0])],
        1,
        [0, 0.70710678 + 0.70710678j],
        [0, 1],
    ),
    (
        [gate_operations.PauliX([0]), gate_operations.Ti([0])],
        1,
        [0, 0.70710678 - 0.70710678j],
        [0, 1],
    ),
    (
        [gate_operations.V([0])],
        1,
        [0.5 + 0.5j, 0.5 - 0.5j],
        [0.5, 0.5],
    ),
    (
        [gate_operations.Vi([0])],
        1,
        [0.5 - 0.5j, 0.5 + 0.5j],
        [0.5, 0.5],
    ),
    ([gate_operations.Identity([0])], 1, [1, 0], [1, 0]),
    ([gate_operations.Unitary([0], [[0, 1], [1, 0]])], 1, [0, 1], [0, 1]),
    (
        [gate_operations.PauliX([0]), gate_operations.PhaseShift([0], 0.15)],
        1,
        [0, 0.98877108 + 0.14943813j],
        [0, 1],
    ),
    (
        [
            gate_operations.PauliX([0]),
            gate_operations.PauliX([1]),
            gate_operations.CPhaseShift([0, 1], 0.15),
        ],
        2,
        [0, 0, 0, 0.98877108 + 0.14943813j],
        [0, 0, 0, 1],
    ),
    (
        [gate_operations.CPhaseShift00([0, 1], 0.15)],
        2,
        [0.98877108 + 0.14943813j, 0, 0, 0],
        [1, 0, 0, 0],
    ),
    (
        [gate_operations.PauliX([1]), gate_operations.CPhaseShift01([0, 1], 0.15)],
        2,
        [0, 0.98877108 + 0.14943813j, 0, 0],
        [0, 1, 0, 0],
    ),
    (
        [gate_operations.PauliX([0]), gate_operations.CPhaseShift10([0, 1], 0.15)],
        2,
        [0, 0, 0.98877108 + 0.14943813j, 0],
        [0, 0, 1, 0],
    ),
    ([gate_operations.RotX([0], 0.15)], 1, [0.99718882, -0.07492971j], [0.99438554, 0.00561446]),
    (
        [gate_operations.PauliX([0]), gate_operations.RotY([0], 0.15)],
        1,
        [-0.07492971, 0.99718882],
        [0.00561446, 0.99438554],
    ),
    (
        [gate_operations.Hadamard([0]), gate_operations.RotZ([0], 0.15)],
        1,
        [0.70511898 - 0.0529833j, 0.70511898 + 0.0529833j],
        [0.5, 0.5],
    ),
    (
        [gate_operations.PauliX([0]), gate_operations.PSwap([0, 1], 0.15)],
        2,
        [0, 0.98877108 + 0.14943813j, 0, 0],
        [0, 1, 0, 0],
    ),
    (
        [gate_operations.PauliX([0]), gate_operations.XY([0, 1], 0.15)],
        2,
        [0, 0.07492971j, 0.99718882, 0],
        [0, 0.00561446, 0.99438554, 0],
    ),
    (
        [gate_operations.XX([0, 1], 0.3)],
        2,
        [0.98877108, 0, 0, -0.14943813j],
        [0.97766824, 0, 0, 0.02233176],
    ),
    (
        [gate_operations.YY([0, 1], 0.3)],
        2,
        [0.98877108, 0, 0, 0.14943813j],
        [0.97766824, 0, 0, 0.02233176],
    ),
    ([gate_operations.ZZ([0, 1], 0.15)], 2, [0.99718882 - 0.07492971j, 0, 0, 0], [1, 0, 0, 0]),
    (
        [gate_operations.Hadamard([0]), gate_operations.GPi([0], 0.15)],
        1,
        [0.69916673 - 0.10566872j, 0.69916673 + 0.10566872j],
        [0.5, 0.5],
    ),
    (
        [gate_operations.Hadamard([0]), gate_operations.GPi2([0], 0.15)],
        1,
        [0.42528093 - 0.49438554j, 0.57471907 - 0.49438554j],
        [0.42528093, 0.57471907],
    ),
    (
        [gate_operations.MS([0, 1], np.pi / 2, -np.pi / 4, 0.3)],
        2,
        [0.98877108, 0, 0, 0.10566872 - 0.10566872j],
        [0.97766824, 0, 0, 0.02233176],
    ),
    (
        [gate_operations.Hadamard([0]), gate_operations.PRx([0], 0.15, 0.4)],
        1,
        [0.6844863 - 0.04880085j, 0.72575165 - 0.04880085j],
        [0.47090303, 0.52909697],
    ),
    (
        [gate_operations.Hadamard([0]), gate_operations.Hadamard([1]), gate_operations.ECR([0, 1])],
        2,
        [
            0.35355339 + 0.35355339j,
            0.35355339 + 0.35355339j,
            0.35355339 - 0.35355339j,
            0.35355339 - 0.35355339j,
        ],
        [0.25, 0.25, 0.25, 0.25],
    ),
    (
        [
            gate_operations.PauliX([0]),
            gate_operations.PauliX([1]),
            gate_operations.CCNot([0, 1, 2]),
        ],
        3,
        [0, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 1],
    ),
    (
        [
            gate_operations.PauliX([0]),
            gate_operations.PauliX([1]),
            gate_operations.CSwap([0, 1, 2]),
        ],
        3,
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
    ),
    (
        [gate_operations.Hadamard([0]), gate_operations.U([0], 0.15, 0.4, 0.7)],
        1,
        [0.66459511 - 0.03413278j, 0.36864009 + 0.64903989j],
        [0.44285171, 0.55714829],
    ),
    (
        [gate_operations.Hadamard([0]), gate_operations.GPhase([], 0.15)],
        1,
        [0.69916673 + 0.10566872j, 0.69916673 + 0.10566872j],
        [0.5, 0.5],
    ),
    (
        [gate_operations.RotX([0], np.pi / 4)],
        1,
        [0.92387953, -0.38268343j],
        [0.85355339, 0.14644661],
    ),
    ([gate_operations.RotX([0], np.pi)], 1, [0, -1j], [0, 1]),
    ([gate_operations.RotX([0], 2 * np.pi)], 1, [-1, 0], [1, 0]),
    ([gate_operations.RotY([0], np.pi / 4)], 1, [0.92387953, 0.38268343], [0.85355339, 0.14644661]),
    ([gate_operations.RotY([0], np.pi)], 1, [0, 1], [0, 1]),
    ([gate_operations.RotY([0], 2 * np.pi)], 1, [-1, 0], [1, 0]),
    ([gate_operations.RotZ([0], np.pi / 4)], 1, [0.92387953 - 0.38268343j, 0], [1, 0]),
    ([gate_operations.RotZ([0], np.pi)], 1, [-1j, 0], [1, 0]),
    ([gate_operations.RotZ([0], 2 * np.pi)], 1, [-1, 0], [1, 0]),
    (
        [gate_operations.PauliX([0]), gate_operations.RotZ([0], np.pi / 4)],
        1,
        [0, 0.92387953 + 0.38268343j],
        [0, 1],
    ),
    ([gate_operations.PhaseShift([0], np.pi / 4)], 1, [1, 0], [1, 0]),
    ([gate_operations.PhaseShift([0], np.pi)], 1, [1, 0], [1, 0]),
    (
        [gate_operations.PauliX([0]), gate_operations.PhaseShift([0], np.pi / 4)],
        1,
        [0, 0.70710678 + 0.70710678j],
        [0, 1],
    ),
    (
        [gate_operations.PauliX([0]), gate_operations.PhaseShift([0], np.pi)],
        1,
        [0, -1],
        [0, 1],
    ),
    (
        [gate_operations.RotX([1], np.pi / 2)],
        2,
        [0.70710678, -0.70710678j, 0, 0],
        [0.5, 0.5, 0, 0],
    ),
    (
        [gate_operations.PauliX([0]), gate_operations.RotX([1], np.pi / 2)],
        2,
        [0, 0, 0.70710678, -0.70710678j],
        [0, 0, 0.5, 0.5],
    ),
    (
        [gate_operations.RotY([0], np.pi / 2)],
        2,
        [0.70710678, 0, 0.70710678, 0],
        [0.5, 0, 0.5, 0],
    ),
    (
        [gate_operations.Hadamard([0]), gate_operations.RotZ([1], np.pi / 3)],
        2,
        [0.70710678 * (0.8660254 - 0.5j), 0, 0.70710678 * (0.8660254 - 0.5j), 0],
        [0.5, 0, 0.5, 0],
    ),
    (
        [gate_operations.PhaseShift([1], np.pi / 3)],
        2,
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ),
    (
        [gate_operations.PauliX([0]), gate_operations.PhaseShift([1], np.pi / 3)],
        2,
        [0, 0, 1, 0],
        [0, 0, 1, 0],
    ),
    # Test cases with non-contiguous qubits - simple cases
    (
        [gate_operations.PauliX([2])],
        3,
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
    ),
    (
        [gate_operations.Hadamard([2])],
        3,
        [0.70710678, 0.70710678, 0, 0, 0, 0, 0, 0],
        [0.5, 0.5, 0, 0, 0, 0, 0, 0],
    ),
    # Test case with unordered qubits - CX with control on higher index
    (
        [gate_operations.CX([2, 0])],
        3,
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
    ),
    (
        [gate_operations.PauliX([2]), gate_operations.CX([2, 0])],
        3,
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
    ),
    # Test case with non-contiguous qubits in two-qubit gates
    (
        [gate_operations.CX([0, 3])],
        4,
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ),
    (
        [gate_operations.PauliX([0]), gate_operations.CX([0, 3])],
        4,
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    ),
    # Test case with Swap on non-contiguous qubits
    (
        [gate_operations.PauliX([1]), gate_operations.Swap([1, 3])],
        4,
        [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ),
    # Test case with rotation gates on non-contiguous qubits
    (
        [gate_operations.RotX([2], np.pi / 2)],
        3,
        [0.70710678, -0.70710678j, 0, 0, 0, 0, 0, 0],
        [0.5, 0.5, 0, 0, 0, 0, 0, 0],
    ),
    # Test case with phase gates on non-contiguous qubits
    (
        [gate_operations.PauliX([3]), gate_operations.PhaseShift([3], np.pi / 4)],
        4,
        [0, 0.70710678 + 0.70710678j, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ),
]

apply_observables_testdata = [
    ([observables.PauliX([0])], [gate_operations.Hadamard([0])], 1),
    ([observables.PauliZ([0])], [], 1),
    ([observables.Identity([0])], [], 1),
    (
        [observables.PauliX([0]), observables.PauliZ([3]), observables.Hadamard([2])],
        [gate_operations.Hadamard([0]), gate_operations.RotY([2], -np.pi / 4)],
        5,
    ),
    (
        [
            observables.TensorProduct(
                [
                    observables.PauliX([0]),
                    observables.PauliZ([3]),
                    observables.Hadamard([2]),
                    observables.Identity([1]),
                ]
            )
        ],
        [gate_operations.Hadamard([0]), gate_operations.RotY([2], -np.pi / 4)],
        5,
    ),
    ([observables.PauliX()], [gate_operations.Hadamard([0]), gate_operations.Hadamard([1])], 2),
    ([observables.PauliZ()], [], 2),
    ([observables.Identity()], [], 2),
    ([observables.TensorProduct([observables.Identity([2]), observables.PauliZ([0])])], [], 3),
    (
        [observables.TensorProduct([observables.PauliX([2]), observables.PauliZ([0])])],
        [gate_operations.Hadamard([2])],
        3,
    ),
    # Test cases with non-contiguous qubits in observables - simple case
    (
        [observables.PauliX([2])],
        [gate_operations.Hadamard([2])],
        3,
    ),
    # Test case with unordered qubits in tensor product observable
    (
        [
            observables.TensorProduct(
                [
                    observables.PauliZ([3]),
                    observables.PauliX([1]),
                ]
            )
        ],
        [gate_operations.Hadamard([1])],
        4,
    ),
]


@pytest.fixture
def qft_circuit_operations():
    def _qft_operations(qubit_count):
        qft_ops = []
        for target_qubit in range(qubit_count):
            angle = np.pi / 2
            qft_ops.append(gate_operations.Hadamard([target_qubit]))
            for control_qubit in range(target_qubit + 1, qubit_count):
                qft_ops.append(gate_operations.CPhaseShift([control_qubit, target_qubit], angle))
                angle /= 2
        return qft_ops

    return _qft_operations


@pytest.mark.parametrize(
    "instructions, qubit_count, state_vector, probability_amplitudes", evolve_testdata
)
def test_simulation_simple_circuits(
    instructions, qubit_count, state_vector, probability_amplitudes
):
    # +2 to ensure evolve doesn't fail for partition size greater than
    # or equal to the number of instructions
    for batch_size in range(1, len(instructions) + 2):
        simulation = StateVectorSimulation(qubit_count, 0, batch_size)
        simulation.evolve(instructions)
        assert np.allclose(state_vector, simulation.state_vector)
        assert np.allclose(probability_amplitudes, simulation.probabilities)


@pytest.mark.parametrize("batch_size", [1, 5, 10])
@pytest.mark.parametrize("obs, equivalent_gates, qubit_count", apply_observables_testdata)
def test_apply_observables(obs, equivalent_gates, qubit_count, batch_size):
    sim_observables = StateVectorSimulation(qubit_count, 0, batch_size)
    sim_observables.apply_observables(obs)
    sim_gates = StateVectorSimulation(qubit_count, 0, batch_size)
    sim_gates.evolve(equivalent_gates)
    assert np.allclose(sim_observables.state_with_observables, sim_gates.state_vector)


@pytest.mark.parametrize("batch_size", [1, 5, 10])
@pytest.mark.xfail(raises=RuntimeError)
def test_apply_observables_fails_second_call(batch_size):
    simulation = StateVectorSimulation(4, 0, batch_size)
    simulation.apply_observables([observables.PauliX([0])])
    simulation.apply_observables([observables.PauliX([0])])


@pytest.mark.parametrize("batch_size", [1, 5, 10])
@pytest.mark.xfail(raises=RuntimeError)
def test_state_with_observables_fails_before_applying(batch_size):
    StateVectorSimulation(4, 0, batch_size).state_with_observables


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_simulation_qft_circuit(qft_circuit_operations, batch_size):
    qubit_count = 16
    simulation = StateVectorSimulation(qubit_count, 0, batch_size)
    operations = qft_circuit_operations(qubit_count)
    simulation.evolve(operations)
    assert np.allclose(simulation.probabilities, [1 / (2**qubit_count)] * (2**qubit_count))


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_simulation_retrieve_samples(batch_size):
    simulation = StateVectorSimulation(2, 10000, batch_size)
    simulation.evolve([gate_operations.Hadamard([0]), gate_operations.CX([0, 1])])
    counter = Counter(simulation.retrieve_samples())
    assert simulation.qubit_count == 2
    assert counter.keys() == {0, 3}
    assert 0.4 < counter[0] / (counter[0] + counter[3]) < 0.6
    assert 0.4 < counter[3] / (counter[0] + counter[3]) < 0.6
    assert counter[0] + counter[3] == 10000


@pytest.mark.parametrize("batch_size", [None, 3.14, "foo"])
@pytest.mark.xfail(raises=TypeError)
def test_instantiation_fails_batch_size_wrong_type(batch_size):
    StateVectorSimulation(4, 0, batch_size)


@pytest.mark.parametrize("batch_size", [0, -5])
@pytest.mark.xfail(raises=ValueError)
def test_instantiation_fails_batch_size_nonpositive(batch_size):
    StateVectorSimulation(4, 0, batch_size)


_ghz_tree_ops_12q = [gate_operations.Identity([q]) for q in [0, 1, 6, 7, 8, 9, 10, 11]] + [
    gate_operations.Hadamard([2]),
    gate_operations.CX([2, 3]),
    gate_operations.CX([2, 4]),
    gate_operations.CX([3, 5]),
]

_ghz_linear_ops_12q = [gate_operations.Identity([q]) for q in [0, 1, 6, 7, 8, 9, 10, 11]] + [
    gate_operations.Hadamard([2]),
    gate_operations.CX([2, 3]),
    gate_operations.CX([3, 4]),
    gate_operations.CX([4, 5]),
]

_ghz_tree_ops_6q = [
    gate_operations.Hadamard([2]),
    gate_operations.CX([2, 3]),
    gate_operations.CX([2, 4]),
    gate_operations.CX([3, 5]),
]


def _expected_ghz_probabilities(qubit_count):
    probs = np.zeros(2**qubit_count)
    probs[0] = 0.5
    idx = sum(1 << (qubit_count - 1 - q) for q in [2, 3, 4, 5])
    probs[idx] = 0.5
    return probs


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_ghz_tree_with_identity_qubits(batch_size):
    simulation = StateVectorSimulation(12, 0, batch_size)
    simulation.evolve(_ghz_tree_ops_12q)
    assert np.allclose(simulation.probabilities, _expected_ghz_probabilities(12))


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_ghz_linear_with_identity_qubits(batch_size):
    simulation = StateVectorSimulation(12, 0, batch_size)
    simulation.evolve(_ghz_linear_ops_12q)
    assert np.allclose(simulation.probabilities, _expected_ghz_probabilities(12))


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_ghz_tree_without_identity_qubits(batch_size):
    simulation = StateVectorSimulation(6, 0, batch_size)
    simulation.evolve(_ghz_tree_ops_6q)
    assert np.allclose(simulation.probabilities, _expected_ghz_probabilities(6))


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_ghz_tree_matches_linear(batch_size):
    sim_tree = StateVectorSimulation(12, 0, batch_size)
    sim_tree.evolve(_ghz_tree_ops_12q)
    sim_linear = StateVectorSimulation(12, 0, batch_size)
    sim_linear.evolve(_ghz_linear_ops_12q)
    assert np.allclose(sim_tree.state_vector, sim_linear.state_vector)


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_ghz_tree_retrieve_samples(batch_size):
    simulation = StateVectorSimulation(12, 10000, batch_size)
    simulation.evolve(_ghz_tree_ops_12q)
    counter = Counter(simulation.retrieve_samples())
    assert counter.keys() == {0, 960}
    assert 0.4 < counter[0] / (counter[0] + counter[960]) < 0.6
    assert 0.4 < counter[960] / (counter[0] + counter[960]) < 0.6
    assert counter[0] + counter[960] == 10000


_POWERS = [0, 1, 2, 3, -1, -2, 0.5, -0.5, 1.5]

_POWERED_GATES = [
    (gate_operations.Hadamard, 1, ()),
    (gate_operations.PauliX, 1, ()),
    (gate_operations.PauliZ, 1, ()),
    (gate_operations.S, 1, ()),
    (gate_operations.T, 1, ()),
    (gate_operations.RotX, 1, (0.37,)),
    (gate_operations.RotZ, 1, (0.37,)),
    (gate_operations.PhaseShift, 1, (0.37,)),
    (gate_operations.CX, 2, ()),
    (gate_operations.CY, 2, ()),
    (gate_operations.CZ, 2, ()),
    (gate_operations.Swap, 2, ()),
    (gate_operations.ISwap, 2, ()),
    (gate_operations.ECR, 2, ()),
    (gate_operations.CPhaseShift, 2, (0.37,)),
    (gate_operations.PSwap, 2, (0.37,)),
    (gate_operations.XX, 2, (0.37,)),
    (gate_operations.ZZ, 2, (0.37,)),
]


def _preparation_operations(qubit_count):
    return [gate_operations.RotY([q], 0.3 + 0.4 * q) for q in range(qubit_count)] + [
        gate_operations.RotZ([q], 0.2 + 0.3 * q) for q in range(qubit_count)
    ]


def _apply_reference(state_vector, operation, qubit_count):
    matrix = controlled_matrix(operation.matrix, operation.control_state)
    targets = operation.targets
    num_targets = len(targets)
    product = np.tensordot(
        matrix.reshape([2] * 2 * num_targets),
        state_vector.reshape([2] * qubit_count),
        axes=(range(num_targets, 2 * num_targets), targets),
    )
    return np.moveaxis(product, range(num_targets), targets).reshape(-1)


def _reference_state_vector(operations, qubit_count):
    state_vector = np.zeros(2**qubit_count, dtype=complex)
    state_vector[0] = 1
    for operation in operations:
        state_vector = _apply_reference(state_vector, operation, qubit_count)
    return state_vector


@pytest.mark.parametrize("qubit_count, targets", [(3, (2, 0)), (11, (9, 3))])
@pytest.mark.parametrize("power", _POWERS)
@pytest.mark.parametrize("gate_class, num_targets, args", _POWERED_GATES)
def test_powered_gate(gate_class, num_targets, args, power, qubit_count, targets):
    operations = _preparation_operations(qubit_count) + [
        gate_class(targets[:num_targets], *args, power=power)
    ]
    simulation = StateVectorSimulation(qubit_count, 0, 1)
    simulation.evolve(operations)
    assert np.allclose(simulation.state_vector, _reference_state_vector(operations, qubit_count))


@pytest.mark.parametrize(
    "qubit_count, targets, control_state",
    [
        (4, (1, 3, 0), (1,)),
        (4, (1, 3, 0), (0,)),
        (4, (1, 3, 0, 2), (1, 1)),
        (4, (3, 1, 2, 0), (0, 0)),
    ],
)
@pytest.mark.parametrize("power", [0, 2, 0.5, -1])
@pytest.mark.parametrize("gate_class", [gate_operations.CX, gate_operations.Swap])
def test_controlled_powered_gate(gate_class, power, qubit_count, targets, control_state):
    operations = _preparation_operations(qubit_count) + [
        gate_class(targets, ctrl_modifiers=control_state, power=power)
    ]
    simulation = StateVectorSimulation(qubit_count, 0, 1)
    simulation.evolve(operations)
    assert np.allclose(simulation.state_vector, _reference_state_vector(operations, qubit_count))


def _random_reset_operations(rng, qubit_count):
    """Resets and projections of entangled qubits between random entangling layers"""

    def entangling_layer():
        rotations = [
            gate_operations.U([qubit], *rng.uniform(0, 2 * np.pi, 3), ())
            for qubit in range(qubit_count)
        ]
        return rotations + [
            gate_operations.CX([qubit, qubit + 1]) for qubit in range(qubit_count - 1)
        ]

    qubits = [int(qubit) for qubit in rng.permutation(qubit_count)]
    return [
        *entangling_layer(),
        gate_operations.Reset(qubits[:1]),
        *entangling_layer(),
        gate_operations.Projection(qubits[1:2], outcome=int(rng.integers(2))),
        *entangling_layer(),
        *[gate_operations.Reset([qubit]) for qubit in qubits[1:]],
        *entangling_layer(),
    ]


@pytest.mark.parametrize("batch_size", [1, 10])
@pytest.mark.parametrize("qubit_count", [2, 3, 4])
@pytest.mark.parametrize("seed", range(10))
def test_reset_matches_density_matrix_simulation(seed, qubit_count, batch_size):
    operations = _random_reset_operations(np.random.default_rng(seed), qubit_count)
    simulation = StateVectorSimulation(qubit_count, 0, batch_size)
    simulation.evolve(operations)
    expected = DensityMatrixSimulation(qubit_count, 0)
    expected.evolve(operations)

    assert np.allclose(simulation.density_matrix, expected.density_matrix)
    assert np.allclose(simulation.probabilities, expected.probabilities)
    observable = observables.TensorProduct([observables.PauliX([1]), observables.PauliY([0])])
    assert np.isclose(simulation.expectation(observable), expected.expectation(observable))


@pytest.mark.parametrize("batch_size", [1, 10])
@pytest.mark.parametrize(
    "preparation",
    [
        [],
        [gate_operations.PauliX([0])],
        [gate_operations.Hadamard([0])],
        # The amplitudes of |-> sum to 0
        [gate_operations.PauliX([0]), gate_operations.Hadamard([0])],
    ],
)
def test_reset_unentangled_qubit_stays_pure(preparation, batch_size):
    simulation = StateVectorSimulation(2, 0, batch_size)
    simulation.evolve([*preparation, gate_operations.PauliY([1]), gate_operations.Reset([0])])
    assert np.allclose(simulation.state_vector, [0, 1j, 0, 0])


@pytest.mark.parametrize("batch_size", [1, 10])
def test_reset_entangled_qubit_has_no_state_vector(batch_size):
    simulation = StateVectorSimulation(2, 0, batch_size)
    simulation.evolve(
        [gate_operations.Hadamard([0]), gate_operations.CX([0, 1]), gate_operations.Reset([1])]
    )
    assert np.allclose(simulation.density_matrix, np.diag([0.5, 0, 0.5, 0]))
    with pytest.raises(ValueError, match="state is mixed"):
        _ = simulation.state_vector


@pytest.mark.parametrize("batch_size", [1, 10])
def test_repeated_reset_keeps_ensemble_small(batch_size):
    # However often the ancilla is reused, the other qubit has a density matrix of rank 2 at most
    simulation = StateVectorSimulation(2, 0, batch_size)
    for _ in range(50):
        simulation.evolve(
            [
                gate_operations.Hadamard([0]),
                gate_operations.CX([0, 1]),
                gate_operations.Reset([1]),
            ]
        )
    assert len(simulation._ensemble) == 2
    assert np.allclose(simulation.probabilities, [0.5, 0, 0.5, 0])


def test_reset_all_qubits_together():
    # Resetting these one at a time would need an ensemble of 2**6 members halfway through
    qubit_count = 12
    half = qubit_count // 2
    simulation = StateVectorSimulation(qubit_count, 0, 1)
    simulation.evolve([gate_operations.Hadamard([qubit]) for qubit in range(half)])
    simulation.evolve([gate_operations.CX([qubit, qubit + half]) for qubit in range(half)])
    simulation.evolve([gate_operations.Reset([qubit]) for qubit in range(qubit_count)])
    assert np.allclose(simulation.state_vector, np.eye(1, 2**qubit_count)[0])
