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

from itertools import groupby

import numpy as np

from braket.default_simulator.gate_operations import Projection, Reset
from braket.default_simulator.operation import GateOperation, KrausOperation, Observable
from braket.default_simulator.simulation import Simulation
from braket.default_simulator.simulation_strategies import (
    batch_operation_strategy,
    single_operation_strategy,
)


class StateVectorSimulation(Simulation):
    r"""
    This class tracks the evolution of a quantum system with `qubit_count` qubits.
    The state of system the evolves by application of `GateOperation`s using the `evolve()` method.

    How operations are applied is determined by the `batch_size` argument in `__init__`.

    If `batch_size` is set to 1, operations are applied one at a time.

    If `batch_size` is greater than 1, the operation list is first partitioned into a sequence of
    contiguous batches, each of size `batch_size`. If the number of operations is not evenly
    divisible by `batch_size`, then the number of operations in the last batch will just be the
    remainder. The operations in each batch are then applied (contracted) together. The order of the
    operations in the batches are the same as the original order of the operations. In most cases,
    tasks complete faster when run on a larger batch, but require more memory. For more details, see
    the module `batch_operation_strategy`.

    Resetting a qubit that is entangled with the rest of the system leaves the system in a mixed
    state. Such a state is stored as an ensemble of unnormalized state vectors :math:`\ket{\psi_k}`,
    one in each row of `_state_vector`, with density matrix
    :math:`\rho = \sum_k \ket{\psi_k}\bra{\psi_k}`.
    """

    def __init__(self, qubit_count: int, shots: int, batch_size: int):
        r"""
        Args:
            qubit_count (int): The number of qubits being simulated.
                All the qubits start in the :math:`\ket{\mathbf{0}}` computational basis state.
            shots (int): The number of samples to take from the simulation.
                If set to 0, only results that do not require sampling, such as state vector
                or expectation, are generated.
            batch_size (int): The size of the partitions to contract; if set to 1,
                the gates are applied one at a time, without any optimization of
                contraction order. Must be a positive integer.
        """
        if not isinstance(batch_size, int):
            raise TypeError(f"batch_size must be of type `int`, but {type(batch_size)} provided")
        if batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, but {batch_size} provided")

        super().__init__(qubit_count=qubit_count, shots=shots)
        initial_state = np.zeros(2**qubit_count, dtype=complex)
        initial_state[0] = 1
        self._state_vector = initial_state
        self._batch_size = batch_size
        self._post_observables = None
        self._rng_generator = np.random.default_rng()

    def evolve(self, operations: list[GateOperation]) -> None:
        if any(isinstance(operation, KrausOperation) for operation in operations):
            raise TypeError(
                "Noise instructions are not supported by the state vector simulator "
                "(by default). You need to use the density matrix simulator: "
                'LocalSimulator("braket_dm").'
            )
        states = self._ensemble
        for operation_type, group in groupby(operations, key=_non_unitary_type):
            if operation_type is Reset:
                states = _reset(states, self._qubit_count, list(group))
            elif operation_type is Projection:
                for projection in group:
                    states = _project(states, self._qubit_count, projection)
            else:
                gates = list(group)
                evolved = [
                    StateVectorSimulation._apply_operations(
                        state, self._qubit_count, gates, self._batch_size
                    )
                    for state in states
                ]
                # Avoid copying the state when it is pure
                states = np.stack(evolved) if len(evolved) > 1 else evolved[0][np.newaxis]
        self._state_vector = states[0] if len(states) == 1 else states

    @property
    def _ensemble(self) -> np.ndarray:
        """np.ndarray: The current state as an ensemble, with one state vector in each row."""
        return np.atleast_2d(self._state_vector)

    def apply_observables(self, observables: list[Observable]) -> None:
        """Applies the diagonalizing matrices of the given observables
        to the state of the simulation.

        This method can only be called once.

        Args:
            observables (list[Observable]): The observables to apply

        Raises:
            RuntimeError: If this method is called more than once
        """
        if self._post_observables is not None:
            raise RuntimeError("Observables have already been applied.")
        operations = [
            observable.diagonalizing_gates(self._qubit_count) for observable in observables
        ]
        self._post_observables = StateVectorSimulation._apply_operations(
            self.state_vector, self._qubit_count, [*sum(operations, ())], self._batch_size
        )

    @staticmethod
    def _apply_operations(
        state: np.ndarray, qubit_count: int, operations: list[GateOperation], batch_size: int
    ) -> np.ndarray:
        state_tensor = np.reshape(state, [2] * qubit_count)
        final = (
            single_operation_strategy.apply_operations(state_tensor, qubit_count, operations)
            if batch_size == 1
            else batch_operation_strategy.apply_operations(
                state_tensor, qubit_count, operations, batch_size
            )
        )
        return np.reshape(final, 2**qubit_count)

    def retrieve_samples(self) -> np.ndarray:
        return np.searchsorted(
            np.cumsum(self.probabilities), self._rng_generator.random(size=self._shots)
        )

    @property
    def state_vector(self) -> np.ndarray:
        """
        np.ndarray: The state vector specifying the current state of the simulation.

        Note:
            Mutating this array will mutate the state of the simulation.

        Raises:
            ValueError: If the state is mixed, because a qubit was reset while entangled with others
        """
        if self._state_vector.ndim > 1:
            raise ValueError(
                "The state is mixed because a qubit was reset while entangled with other qubits, "
                "so it cannot be described by a state vector. "
                "Request probabilities, expectation values or the density matrix instead."
            )
        return self._state_vector

    @property
    def density_matrix(self) -> np.ndarray:
        """
        np.ndarray: The density matrix specifying the current state of the simulation.
        """
        return self._ensemble.T @ self._ensemble.conj()

    @property
    def state_with_observables(self) -> np.ndarray:
        """
        np.ndarray: The state vector diagonalized in the basis of the measured observables.

        Raises:
            RuntimeError: If observables have not been applied
        """
        if self._post_observables is None:
            raise RuntimeError("No observables applied")
        return self._post_observables

    def expectation(self, observable: Observable) -> float:
        qubit_count = self._qubit_count
        return sum(
            complex(np.vdot(state, observable.apply(np.reshape(state, [2] * qubit_count)))).real
            for state in self._ensemble
        )

    @property
    def probabilities(self) -> np.ndarray:
        """
        np.ndarray: The probabilities of each computational basis state of the current state
            of the simulation.
        """
        return sum(self._probabilities(state) for state in self._ensemble)

    @staticmethod
    def _probabilities(state: np.ndarray) -> np.ndarray:
        """The probabilities of each computational basis state of a given state vector.

        Args:
            state (np.ndarray): The state vector from which probabilities are extracted.

        Returns:
            np.ndarray: The probabilities of each computational basis state.
        """
        return np.abs(state) ** 2


def _non_unitary_type(operation: GateOperation) -> type[Reset] | type[Projection] | None:
    """The type of an operation that is not a gate, and so needs the whole ensemble; else None."""
    return next((kind for kind in (Reset, Projection) if isinstance(operation, kind)), None)


def _project(states: np.ndarray, qubit_count: int, projection: Projection) -> np.ndarray:
    """Projects a qubit onto a measurement outcome and normalizes the ensemble.

    The norms of the members relative to each other are kept: they are the probabilities of the
    members given the outcome.

    Args:
        states (np.ndarray): The ensemble, with one unnormalized state vector in each row
        qubit_count (int): The number of qubits in the system
        projection (Projection): The projection to apply

    Returns:
        np.ndarray: The ensemble after the projection
    """
    (qubit,) = projection.targets
    projected = np.zeros_like(states)
    kept = np.s_[:, :, projection.outcome]
    split_on_qubit = (len(states), 2**qubit, 2, 2 ** (qubit_count - qubit - 1))
    projected.reshape(split_on_qubit)[kept] = states.reshape(split_on_qubit)[kept]
    norm = np.linalg.norm(projected)
    return projected / norm if norm > 0 else projected


def _reset(states: np.ndarray, qubit_count: int, resets: list[Reset]) -> np.ndarray:
    r"""Resets qubits to :math:`\ket{0}`, whatever their state.

    Resetting the qubits :math:`S` is the channel
    :math:`\rho \mapsto \ket{0}\bra{0}_S \otimes \mathrm{Tr}_S(\rho)`. It turns each member
    :math:`\ket{\psi_k}` of the ensemble into the members
    :math:`\ket{0}_S \otimes \braket{s|\psi_k}`, one for each basis state :math:`s` of :math:`S`.

    Args:
        states (np.ndarray): The ensemble, with one unnormalized state vector in each row
        qubit_count (int): The number of qubits in the system
        resets (list[Reset]): Consecutive resets to apply. These are applied together because
            resetting them one by one can need a much larger ensemble in between.

    Returns:
        np.ndarray: The ensemble after the resets, with as few members as possible
    """
    qubits = sorted({qubit for reset in resets for qubit in reset.targets})
    axes = [qubit + 1 for qubit in qubits]
    remaining = [2] * (qubit_count - len(qubits))

    # One row for each pair of basis state s and member k, holding <s|psi_k>
    branches = np.moveaxis(
        states.reshape([-1] + [2] * qubit_count), axes, range(len(axes))
    ).reshape(-1, 2 ** len(remaining))
    branches = _compress(branches)

    result = np.zeros([len(branches)] + [2] * qubit_count, dtype=complex)
    np.moveaxis(result, axes, range(len(axes)))[(0,) * len(axes)] = branches.reshape(
        [-1, *remaining]
    )
    return result.reshape(len(branches), -1)


def _compress(states: np.ndarray) -> np.ndarray:
    """Finds the smallest ensemble with the same density matrix as the given ensemble.

    Args:
        states (np.ndarray): The ensemble, with one unnormalized state vector in each row

    Returns:
        np.ndarray: An ensemble whose size is the rank of the density matrix
    """
    weights = np.linalg.norm(states, axis=1) ** 2
    total = np.sum(weights)
    cutoff = np.finfo(float).eps * total
    if np.count_nonzero(weights > cutoff) > 1:
        _, singular_values, vectors = np.linalg.svd(states, full_matrices=False)
        rank = np.count_nonzero(singular_values**2 > cutoff)
        if rank > 1:
            return singular_values[:rank, np.newaxis] * vectors[:rank]
    # The state is pure. Rescale a member instead of using a singular vector, whose phase is arbitrary
    largest = np.argmax(weights)
    return states[[largest]] * np.sqrt(total / weights[largest])
