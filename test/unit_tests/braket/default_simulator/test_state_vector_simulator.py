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

import cmath
import json
import re
import sys
from collections import Counter, namedtuple
from unittest.mock import patch

import numpy as np
import pytest
from scipy.linalg import fractional_matrix_power
from braket.device_schema.simulators import (
    GateModelSimulatorDeviceCapabilities,
    GateModelSimulatorDeviceParameters,
)
from braket.ir.jaqcd import Amplitude, DensityMatrix, Expectation, Probability
from braket.ir.jaqcd import Program as JaqcdProgram
from braket.ir.jaqcd import StateVector, Variance
from braket.ir.openqasm import Program as OpenQASMProgram
from braket.ir.openqasm.program_set_v1 import ProgramSet
from braket.ir.openqasm.program_v1 import Program
from braket.task_result import AdditionalMetadata, TaskMetadata
from braket.default_simulator.linalg_utils import multiply_matrix
from braket.task_result.program_set_executable_result_v1 import (
    ProgramSetExecutableResult,
    ProgramSetExecutableResultMetadata,
)
from braket.task_result.program_set_task_metadata_v1 import ProgramMetadata, ProgramSetTaskMetadata

from braket.default_simulator import DefaultSimulator, StateVectorSimulator, observables

CircuitData = namedtuple("CircuitData", "circuit_ir probability_zero")


@pytest.fixture(params=["OpenQASM", "Jaqcd"])
def ir_type(request):
    return request.param


@pytest.fixture
def grcs_16_qubit(ir_type):
    if ir_type == "Jaqcd":
        with open("test/resources/grcs_16.json") as circuit_file:
            data = json.load(circuit_file)
            return CircuitData(
                JaqcdProgram.parse_raw(json.dumps(data["ir"])), data["probability_zero"]
            )
    return CircuitData(OpenQASMProgram(source="test/resources/grcs_16.qasm"), 0.0000062)


@pytest.fixture
def noncontiguous_jaqcd():
    with open("test/resources/noncontiguous_jaqcd.json") as jaqcd_definition:
        data = json.load(jaqcd_definition)
        return json.dumps(data)


@pytest.fixture
def bell_ir(ir_type):
    return (
        JaqcdProgram.parse_raw(
            json.dumps(
                {
                    "instructions": [
                        {"type": "h", "target": 0},
                        {"type": "cnot", "target": 1, "control": 0},
                    ]
                }
            )
        )
        if ir_type == "Jaqcd"
        else OpenQASMProgram(
            source="""
            OPENQASM 3.0;
            qubit[2] q;

            h q[0];
            cnot q[0], q[1];
            """
        )
    )


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_simulator_run_grcs_16(grcs_16_qubit, batch_size):
    simulator = StateVectorSimulator()
    if isinstance(grcs_16_qubit.circuit_ir, JaqcdProgram):
        result = simulator.run(
            grcs_16_qubit.circuit_ir, qubit_count=16, shots=0, batch_size=batch_size
        )
    else:
        result = simulator.run(grcs_16_qubit.circuit_ir, shots=0, batch_size=batch_size)
    state_vector = result.resultTypes[0].value
    assert cmath.isclose(abs(state_vector[0]) ** 2, grcs_16_qubit.probability_zero, abs_tol=1e-7)


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_simulator_run_bell_pair(bell_ir, batch_size, caplog):
    simulator = StateVectorSimulator()
    shots_count = 10000
    if isinstance(bell_ir, JaqcdProgram):
        # Ignore qubit_count
        result = simulator.run(bell_ir, shots=shots_count, batch_size=batch_size)
    else:
        result = simulator.run(bell_ir, shots=shots_count, batch_size=batch_size)

    assert all([len(measurement) == 2] for measurement in result.measurements)
    assert len(result.measurements) == shots_count
    counter = Counter(["".join(measurement) for measurement in result.measurements])
    assert counter.keys() == {"00", "11"}
    assert 0.4 < counter["00"] / (counter["00"] + counter["11"]) < 0.6
    assert 0.4 < counter["11"] / (counter["00"] + counter["11"]) < 0.6
    assert result.taskMetadata == TaskMetadata(
        id=result.taskMetadata.id,
        deviceId=StateVectorSimulator.DEVICE_ID,
        shots=shots_count,
        createdAt=result.taskMetadata.createdAt,
        endedAt=result.taskMetadata.endedAt,
    )
    assert result.additionalMetadata == AdditionalMetadata(action=bell_ir)
    assert not caplog.text


def test_properties():
    simulator = StateVectorSimulator()
    observables = ["x", "y", "z", "h", "i", "hermitian"]
    max_shots = sys.maxsize
    qubit_count = 26
    expected_properties = GateModelSimulatorDeviceCapabilities.parse_obj(
        {
            "service": {
                "executionWindows": [
                    {
                        "executionDay": "Everyday",
                        "windowStartHour": "00:00",
                        "windowEndHour": "23:59:59",
                    }
                ],
                "shotsRange": [0, max_shots],
            },
            "action": {
                "braket.ir.openqasm.program": {
                    "actionType": "braket.ir.openqasm.program",
                    "version": ["1"],
                    "supportedOperations": [
                        # OpenQASM primitives
                        "U",
                        "GPhase",
                        # builtin Braket gates
                        "ccnot",
                        "cnot",
                        "cphaseshift",
                        "cphaseshift00",
                        "cphaseshift01",
                        "cphaseshift10",
                        "cswap",
                        "cv",
                        "cy",
                        "cz",
                        "ecr",
                        "gpi",
                        "gpi2",
                        "h",
                        "i",
                        "iswap",
                        "ms",
                        "pswap",
                        "phaseshift",
                        "prx",
                        "rx",
                        "ry",
                        "rz",
                        "s",
                        "si",
                        "swap",
                        "t",
                        "ti",
                        "unitary",
                        "v",
                        "vi",
                        "x",
                        "xx",
                        "xy",
                        "y",
                        "yy",
                        "z",
                        "zz",
                        "reset",
                    ],
                    "supportedModifiers": [
                        {
                            "name": "ctrl",
                        },
                        {
                            "name": "negctrl",
                        },
                        {
                            "name": "pow",
                            "exponent_types": ["int", "float"],
                        },
                        {
                            "name": "inv",
                        },
                    ],
                    "supportedPragmas": [
                        "braket_unitary_matrix",
                        "braket_result_type_state_vector",
                        "braket_result_type_density_matrix",
                        "braket_result_type_sample",
                        "braket_result_type_expectation",
                        "braket_result_type_variance",
                        "braket_result_type_probability",
                        "braket_result_type_amplitude",
                    ],
                    "forbiddenPragmas": [
                        "braket_noise_amplitude_damping",
                        "braket_noise_bit_flip",
                        "braket_noise_depolarizing",
                        "braket_noise_kraus",
                        "braket_noise_pauli_channel",
                        "braket_noise_generalized_amplitude_damping",
                        "braket_noise_phase_flip",
                        "braket_noise_phase_damping",
                        "braket_noise_two_qubit_dephasing",
                        "braket_noise_two_qubit_depolarizing",
                        "braket_result_type_adjoint_gradient",
                    ],
                    "supportedResultTypes": [
                        {
                            "name": "Sample",
                            "observables": observables,
                            "minShots": 1,
                            "maxShots": max_shots,
                        },
                        {
                            "name": "Expectation",
                            "observables": observables,
                            "minShots": 0,
                            "maxShots": max_shots,
                        },
                        {
                            "name": "Variance",
                            "observables": observables,
                            "minShots": 0,
                            "maxShots": max_shots,
                        },
                        {"name": "Probability", "minShots": 0, "maxShots": max_shots},
                        {"name": "StateVector", "minShots": 0, "maxShots": 0},
                        {"name": "DensityMatrix", "minShots": 0, "maxShots": 0},
                        {"name": "Amplitude", "minShots": 0, "maxShots": 0},
                    ],
                    "supportPhysicalQubits": False,
                    "supportsPartialVerbatimBox": False,
                    "requiresContiguousQubitIndices": False,
                    "requiresAllQubitsMeasurement": False,
                    "supportsUnassignedMeasurements": True,
                    "disabledQubitRewiringSupported": False,
                },
                "braket.ir.jaqcd.program": {
                    "actionType": "braket.ir.jaqcd.program",
                    "version": ["1"],
                    "supportedOperations": [
                        "ccnot",
                        "cnot",
                        "cphaseshift",
                        "cphaseshift00",
                        "cphaseshift01",
                        "cphaseshift10",
                        "cswap",
                        "cv",
                        "cy",
                        "cz",
                        "ecr",
                        "h",
                        "i",
                        "iswap",
                        "pswap",
                        "phaseshift",
                        "rx",
                        "ry",
                        "rz",
                        "s",
                        "si",
                        "swap",
                        "t",
                        "ti",
                        "unitary",
                        "v",
                        "vi",
                        "x",
                        "xx",
                        "xy",
                        "y",
                        "yy",
                        "z",
                        "zz",
                        "reset",
                    ],
                    "supportedResultTypes": [
                        {
                            "name": "Sample",
                            "observables": observables,
                            "minShots": 1,
                            "maxShots": max_shots,
                        },
                        {
                            "name": "Expectation",
                            "observables": observables,
                            "minShots": 0,
                            "maxShots": max_shots,
                        },
                        {
                            "name": "Variance",
                            "observables": observables,
                            "minShots": 0,
                            "maxShots": max_shots,
                        },
                        {"name": "Probability", "minShots": 0, "maxShots": max_shots},
                        {"name": "StateVector", "minShots": 0, "maxShots": 0},
                        {"name": "DensityMatrix", "minShots": 0, "maxShots": 0},
                        {"name": "Amplitude", "minShots": 0, "maxShots": 0},
                    ],
                },
                "braket.ir.openqasm.program_set": {
                    "actionType": "braket.ir.openqasm.program_set",
                    "version": ["1"],
                    "maximumExecutables": 100,
                    "maximumTotalShots": 200_000,
                },
            },
            "paradigm": {"qubitCount": qubit_count},
            "deviceParameters": GateModelSimulatorDeviceParameters.schema(),
        }
    )
    assert simulator.properties == expected_properties


def test_alias():
    assert StateVectorSimulator().properties == DefaultSimulator().properties


@pytest.fixture
def sv_adder():
    return """
    OPENQASM 3;

    input uint[4] a_in;
    input uint[4] b_in;

    gate majority a, b, c {
        cnot c, b;
        cnot c, a;
        ccnot a, b, c;
    }

    gate unmaj a, b, c {
        ccnot a, b, c;
        cnot c, a;
        cnot a, b;
    }

    qubit cin;
    qubit[4] a;
    qubit[4] b;
    qubit cout;

    // set input states
    for int[8] i in [0: 3] {
      if(bool(a_in[i])) x a[i];
      if(bool(b_in[i])) x b[i];
    }

    // add a to b, storing result in b
    majority cin, b[3], a[3];
    for int[8] i in [3: -1: 1] { majority a[i], b[i - 1], a[i - 1]; }
    cnot a[0], cout;
    for int[8] i in [1: 3] { unmaj a[i], b[i - 1], a[i - 1]; }
    unmaj cin, b[3], a[3];

    // todo: subtle bug when trying to get a result type for both at once
    #pragma braket result probability cout, b
    #pragma braket result probability cout
    #pragma braket result probability b
    """


def test_indices_jumbled():
    qasm = """
    OPENQASM 3;
    qubit[3] q;
    bit[3] c;
    h q[0];
    cnot q[0], q[1];
    cnot q[1], q[2];
    c[1] = measure q[2];
    c[2] = measure q[1];
    c[0] = measure q[0];
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=100)
    assert result.measuredQubits == [0, 2, 1]


def test_gphase():
    qasm = """
    qubit[2] qs;

    int[8] two = 2;

    gate x a { U(π, 0, π) a; }
    gate cx c, a { ctrl @ x c, a; }
    gate phase c, a {
        gphase(π/2);
        pow(1) @ ctrl(two) @ gphase(π) c, a;
    }
    gate h a { U(π/2, 0, π) a; }

    inv @ U(π/2, 0, π) qs[0];
    cx qs[0], qs[1];
    phase qs[0], qs[1];

    gphase(π);
    inv @ gphase(π / 2);
    negctrl @ ctrl @ gphase(2 * π) qs[0], qs[1];

    #pragma braket result amplitude '00', '01', '10', '11'
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm))
    sv = [result.resultTypes[0].value[state] for state in ("00", "01", "10", "11")]
    assert np.allclose(sv, [-1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])


def test_adder(sv_adder):
    simulator = StateVectorSimulator()
    inputs = {"a_in": 7, "b_in": 3}
    result = simulator.run(OpenQASMProgram(source=sv_adder, inputs=inputs), shots=100)
    assert result.resultTypes[0] == Probability(targets=[9, 5, 6, 7, 8])


def test_adder_analytic(sv_adder):
    simulator = StateVectorSimulator()
    inputs = {"a_in": 7, "b_in": 3}
    result = simulator.run(OpenQASMProgram(source=sv_adder, inputs=inputs))
    expected_probs = np.zeros(2**5)
    expected_probs[10] = 1
    probs = np.outer(result.resultTypes[1].value, result.resultTypes[2].value).flatten()
    assert np.allclose(probs, expected_probs)


def test_result_types_analytic():
    simulator = StateVectorSimulator()
    qasm = """
    qubit[3] q;
    bit[3] c;

    h q[0];
    cnot q[0], q[1];
    cnot q[1], q[2];
    x q[2];

    // {{ 001: .5, 110: .5 }}

    #pragma braket result state_vector
    #pragma braket result probability
    #pragma braket result probability all
    #pragma braket result probability q
    #pragma braket result probability q[0]
    #pragma braket result probability q[0:1]
    #pragma braket result probability q[{0, 2, 1}]
    #pragma braket result amplitude "001", "110"
    #pragma braket result density_matrix
    #pragma braket result density_matrix q
    #pragma braket result density_matrix q[0]
    #pragma braket result density_matrix q[0:1]
    #pragma braket result density_matrix q[0], q[1]
    #pragma braket result density_matrix q[{0, 2, 1}]
    #pragma braket result expectation z(q[0])
    #pragma braket result expectation x all
    #pragma braket result variance x(q[0]) @ z(q[2]) @ h(q[1])
    #pragma braket result expectation hermitian([[0, -1im], [0 + 1im, 0]]) q[0]
    """
    program = OpenQASMProgram(source=qasm)
    result = simulator.run(program, shots=0)

    result_types = result.resultTypes

    assert result_types[0].type == StateVector()
    assert result_types[1].type == Probability()
    assert result_types[2].type == Probability()
    assert result_types[3].type == Probability(targets=(0, 1, 2))
    assert result_types[4].type == Probability(targets=(0,))
    assert result_types[5].type == Probability(targets=(0, 1))
    assert result_types[6].type == Probability(targets=(0, 2, 1))
    assert result_types[7].type == Amplitude(states=("001", "110"))
    assert result_types[8].type == DensityMatrix()
    assert result_types[9].type == DensityMatrix(targets=(0, 1, 2))
    assert result_types[10].type == DensityMatrix(targets=(0,))
    assert result_types[11].type == DensityMatrix(targets=(0, 1))
    assert result_types[12].type == DensityMatrix(targets=(0, 1))
    assert result_types[13].type == DensityMatrix(targets=(0, 2, 1))
    assert result_types[14].type == Expectation(observable=("z",), targets=(0,))
    assert result_types[15].type == Expectation(observable=("x",))
    assert result_types[16].type == Variance(observable=("x", "z", "h"), targets=(0, 2, 1))
    assert result_types[17].type == Expectation(
        observable=([[[0, 0], [0, -1]], [[0, 1], [0, 0]]],),
        targets=(0,),
    )

    assert np.allclose(
        result_types[0].value,
        [0, 1 / np.sqrt(2), 0, 0, 0, 0, 1 / np.sqrt(2), 0],
    )
    assert np.allclose(
        result_types[1].value,
        [0, 0.5, 0, 0, 0, 0, 0.5, 0],
    )
    assert np.allclose(
        result_types[2].value,
        [0, 0.5, 0, 0, 0, 0, 0.5, 0],
    )
    assert np.allclose(
        result_types[3].value,
        [0, 0.5, 0, 0, 0, 0, 0.5, 0],
    )
    assert np.allclose(
        result_types[4].value,
        [0.5, 0.5],
    )
    assert np.allclose(
        result_types[5].value,
        [0.5, 0, 0, 0.5],
    )
    assert np.allclose(
        result_types[6].value,
        [0, 0, 0.5, 0, 0, 0.5, 0, 0],
    )
    assert np.isclose(result_types[7].value["001"], 1 / np.sqrt(2))
    assert np.isclose(result_types[7].value["110"], 1 / np.sqrt(2))
    assert np.allclose(
        result_types[8].value,
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0.5, 0, 0, 0, 0, 0.5, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0.5, 0, 0, 0, 0, 0.5, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
    )
    assert np.allclose(
        result_types[9].value,
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0.5, 0, 0, 0, 0, 0.5, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0.5, 0, 0, 0, 0, 0.5, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
    )
    assert np.allclose(
        result_types[10].value,
        np.eye(2) * 0.5,
    )
    assert np.allclose(
        result_types[11].value,
        [[0.5, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0.5]],
    )
    assert np.allclose(
        result_types[12].value,
        [[0.5, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0.5]],
    )
    assert np.allclose(
        result_types[13].value,
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0.5, 0, 0, 0.5, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0.5, 0, 0, 0.5, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
    )
    assert np.allclose(result_types[14].value, 0)
    assert np.allclose(result_types[14].value, 0)
    assert np.allclose(result_types[16].value, 1)
    assert np.allclose(result_types[17].value, 0)


def test_standard_observable_broadcast_over_register():
    qasm = """
    qubit[2] qs;
    i qs;
    #pragma braket result variance x(qs)
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=0)

    assert len(result.resultTypes) == 1
    assert result.resultTypes[0].type == Variance(observable=["x"], targets=None)
    assert np.allclose(result.resultTypes[0].value, [1.0, 1.0])


def test_standard_observable_broadcast_over_register_end_to_end():
    qasm = """
    qubit[2] q;
    h q;
    #pragma braket result expectation h(q)
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=0)

    assert len(result.resultTypes) == 1
    assert result.resultTypes[0].type == Expectation(observable=["h"], targets=None)
    assert np.allclose(result.resultTypes[0].value, [1 / np.sqrt(2), 1 / np.sqrt(2)])


@pytest.mark.parametrize("shots", (0, 10))
def test_invalid_hermitian_target(shots):
    qasm = """
    OPENQASM 3.0;
    qubit[3] q;
    i q;
    #pragma braket result expectation hermitian([[-6+0im, 2+1im, -3+0im, -5+2im], [2-1im, 0im, 2-1im, -5+4im], [-3+0im, 2+1im, 0im, -4+3im], [-5-2im, -5-4im, -4-3im, -6+0im]]) q[0] # noqa: E501
    """
    simulator = StateVectorSimulator()
    program = OpenQASMProgram(source=qasm)

    invalid_observable = re.escape(
        "Invalid observable specified: ["
        "[[-6.0, 0.0], [2.0, 1.0], [-3.0, 0.0], [-5.0, 2.0]], "
        "[[2.0, -1.0], [0.0, 0.0], [2.0, -1.0], [-5.0, 4.0]], "
        "[[-3.0, 0.0], [2.0, 1.0], [0.0, 0.0], [-4.0, 3.0]], "
        "[[-5.0, -2.0], [-5.0, -4.0], [-4.0, -3.0], [-6.0, 0.0]]"
        "], targets: [0]"
    )

    with pytest.raises(ValueError, match=invalid_observable):
        simulator.run(program, shots=shots)


@pytest.fixture
def bell_ir_with_result(ir_type):
    def _bell_ir_with_result(targets=None):
        if ir_type == "Jaqcd":
            return JaqcdProgram.parse_raw(
                json.dumps(
                    {
                        "instructions": [
                            {"type": "h", "target": 0},
                            {"type": "cnot", "target": 1, "control": 0},
                        ],
                        "results": [
                            {"type": "amplitude", "states": ["11"]},
                            {"type": "expectation", "observable": ["x"], "targets": targets},
                        ],
                    }
                )
            )
        if targets is None:
            observable_string = "x all"
        elif len(targets) == 1:
            observable_string = f"x(q[{targets[0]}])"
        else:
            raise ValueError("bad test")

        return OpenQASMProgram(
            source=f"""
            qubit[2] q;

            h q[0];
            cnot q[0], q[1];

            #pragma braket result amplitude "11"
            #pragma braket result expectation {observable_string}
            """
        )

    return _bell_ir_with_result


@pytest.fixture
def circuit_noise(ir_type):
    if ir_type == "Jaqcd":
        return JaqcdProgram.parse_raw(
            json.dumps(
                {
                    "instructions": [
                        {"type": "h", "target": 0},
                        {"type": "cnot", "target": 1, "control": 0},
                        {"type": "bit_flip", "target": 0, "probability": 0.15},
                    ]
                }
            )
        )
    else:
        return OpenQASMProgram(
            source="""
            OPENQASM 3.0;
            qubit[2] q;
            h q[0];
            cnot q[0], q[1];
            #pragma braket noise bit_flip(.15) q[0]
            """
        )


def test_simulator_identity(caplog):
    simulator = StateVectorSimulator()
    shots_count = 1000
    programs = (
        JaqcdProgram.parse_raw(
            json.dumps({"instructions": [{"type": "i", "target": 0}, {"type": "i", "target": 1}]})
        ),
        OpenQASMProgram(
            source="""
            qubit[2] q;
            i q;
            """
        ),
    )
    for program in programs:
        if isinstance(program, JaqcdProgram):
            result = simulator.run(
                program,
                qubit_count=2,
                shots=shots_count,
            )
        else:
            result = simulator.run(
                program,
                shots=shots_count,
            )
        counter = Counter(["".join(measurement) for measurement in result.measurements])
        assert counter.keys() == {"00"}
        assert counter["00"] == shots_count
    assert not caplog.text


def test_simulator_instructions_not_supported(circuit_noise):
    simulator = StateVectorSimulator()
    no_noise = re.escape(
        "Noise instructions are not supported by the state vector simulator (by default). "
        'You need to use the density matrix simulator: LocalSimulator("braket_dm").'
    )
    with pytest.raises(TypeError, match=no_noise):
        if isinstance(circuit_noise, JaqcdProgram):
            simulator.run(circuit_noise, qubit_count=2, shots=0)
        else:
            simulator.run(circuit_noise, shots=0)


@pytest.mark.xfail(raises=ValueError)
def test_simulator_run_no_results_no_shots(bell_ir):
    simulator = StateVectorSimulator()
    if isinstance(bell_ir, JaqcdProgram):
        simulator.run(bell_ir, qubit_count=2, shots=0)
    else:
        simulator.run(bell_ir, shots=0)


def test_simulator_run_amplitude_shots():
    simulator = StateVectorSimulator()
    jaqcd = JaqcdProgram.parse_raw(
        json.dumps(
            {
                "instructions": [{"type": "h", "target": 0}],
                "results": [{"type": "amplitude", "states": ["00"]}],
            }
        )
    )
    qasm = OpenQASMProgram(
        source="""
        qubit q;
        h q;
        #pragma braket result amplitude "00"
        """
    )
    with pytest.raises(ValueError):
        simulator.run(jaqcd, qubit_count=2, shots=100)
    with pytest.raises(ValueError):
        simulator.run(qasm, shots=100)


def test_simulator_run_amplitude_no_shots_invalid_states():
    simulator = StateVectorSimulator()
    qasm = OpenQASMProgram(
        source="""
        qubit[2] q;
        h q[0];
        i q[1];
        #pragma braket result amplitude "0"
        """
    )
    with pytest.raises(ValueError):
        simulator.run(qasm, shots=0)
    jaqcd = JaqcdProgram.parse_raw(
        json.dumps(
            {
                "instructions": [{"type": "h", "target": 0}, {"type": "i", "target": 1}],
                "results": [{"type": "amplitude", "states": ["0"]}],
            }
        )
    )
    with pytest.raises(ValueError):
        simulator.run(jaqcd, qubit_count=2, shots=0)


def test_simulator_run_statevector_shots():
    simulator = StateVectorSimulator()
    jaqcd = JaqcdProgram.parse_raw(
        json.dumps(
            {"instructions": [{"type": "h", "target": 0}], "results": [{"type": "statevector"}]}
        )
    )
    qasm = OpenQASMProgram(
        source="""
        qubit q;
        h q;
        #pragma braket result state_vector
        """
    )
    with pytest.raises(ValueError):
        simulator.run(jaqcd, qubit_count=2, shots=100)
    with pytest.raises(ValueError):
        simulator.run(qasm, shots=100)


def test_simulator_run_result_types_shots(caplog):
    simulator = StateVectorSimulator()
    jaqcd = JaqcdProgram.parse_raw(
        json.dumps(
            {
                "instructions": [
                    {"type": "h", "target": 0},
                    {"type": "cnot", "target": 1, "control": 0},
                ],
                "results": [{"type": "expectation", "observable": ["z"], "targets": [1]}],
            }
        )
    )
    qasm = OpenQASMProgram(
        source="""
        qubit[2] qs;
        h qs[0];
        cnot qs[0], qs[1];
        #pragma braket result expectation x(qs[1])
        """
    )
    shots_count = 100
    jaqcd_result = simulator.run(jaqcd, qubit_count=2, shots=shots_count)
    qasm_result = simulator.run(qasm, shots=shots_count)
    for result in jaqcd_result, qasm_result:
        assert all([len(measurement) == 2] for measurement in result.measurements)
        assert len(result.measurements) == shots_count
        assert result.measuredQubits == [0, 1]
    # qasm_result.resultTypes carries info back to the BDK to calculate results
    assert not jaqcd_result.resultTypes
    assert not caplog.text


def test_simulator_run_result_types_shots_basis_rotation_gates(caplog):
    simulator = StateVectorSimulator()
    jaqcd = JaqcdProgram.parse_raw(
        json.dumps(
            {
                "instructions": [
                    {"type": "h", "target": 0},
                    {"type": "cnot", "target": 1, "control": 0},
                ],
                "basis_rotation_instructions": [{"type": "h", "target": 1}],
                "results": [{"type": "expectation", "observable": ["x"], "targets": [1]}],
            }
        )
    )
    qasm = OpenQASMProgram(
        source="""
        qubit[2] q;
        h q[0];
        cnot q[0], q[1];
        #pragma braket result expectation x(q[1])
        """
    )
    shots_count = 1000
    jaqcd_result = simulator.run(jaqcd, qubit_count=2, shots=shots_count)
    qasm_result = simulator.run(qasm, shots=shots_count)
    for result in jaqcd_result, qasm_result:
        assert all([len(measurement) == 2] for measurement in result.measurements)
        assert len(result.measurements) == shots_count
        assert result.measuredQubits == [0, 1]
    assert not jaqcd_result.resultTypes
    assert not caplog.text


@pytest.mark.xfail(raises=ValueError)
def test_simulator_run_result_types_shots_basis_rotation_gates_value_error():
    # not a valid computation path for openqasm, since basis rotation instructions
    # are calculated from the result types during simulation
    simulator = StateVectorSimulator()
    ir = JaqcdProgram.parse_raw(
        json.dumps(
            {
                "instructions": [
                    {"type": "h", "target": 0},
                    {"type": "cnot", "target": 1, "control": 0},
                ],
                "basis_rotation_instructions": [{"type": "foo", "target": 1}],
                "results": [{"type": "expectation", "observable": ["x"], "targets": [1]}],
            }
        )
    )
    shots_count = 1000
    simulator.run(ir, qubit_count=2, shots=shots_count)


@pytest.mark.parametrize(
    "ir, qubit_count",
    [
        (
            JaqcdProgram.parse_raw(
                json.dumps(
                    {
                        "instructions": [{"type": "z", "target": 2}],
                        "basis_rotation_instructions": [],
                        "results": [],
                    }
                )
            ),
            1,
        ),
        (
            JaqcdProgram.parse_raw(
                json.dumps(
                    {
                        "instructions": [{"type": "h", "target": 0}],
                        "basis_rotation_instructions": [{"type": "z", "target": 3}],
                        "results": [],
                    }
                )
            ),
            2,
        ),
    ],
)
def test_simulator_run_non_contiguous_qubits(ir, qubit_count):
    # not relevant for openqasm, since it handles qubit allocation
    simulator = StateVectorSimulator()
    shots_count = 1000
    simulator.run(ir, qubit_count=qubit_count, shots=shots_count)


@pytest.mark.parametrize(
    "ir, qubit_count",
    [
        (
            JaqcdProgram.parse_raw(
                json.dumps(
                    {
                        "results": [{"targets": [2], "type": "expectation", "observable": ["z"]}],
                        "basis_rotation_instructions": [],
                        "instructions": [{"type": "z", "target": 0}],
                    }
                )
            ),
            1,
        ),
        (
            JaqcdProgram.parse_raw(
                json.dumps(
                    {
                        "results": [{"targets": [2], "type": "expectation", "observable": ["z"]}],
                        "basis_rotation_instructions": [],
                        "instructions": [{"type": "z", "target": 0}, {"type": "z", "target": 1}],
                    }
                )
            ),
            2,
        ),
        (
            OpenQASMProgram(
                source="""
                qubit[2] q;
                z q;
                #pragma braket result expectation z(q[2])
                """
            ),
            None,
        ),
    ],
)
def test_simulator_run_observable_references_invalid_qubit(ir, qubit_count):
    simulator = StateVectorSimulator()
    shots_count = 0
    if isinstance(ir, JaqcdProgram):
        with pytest.raises(ValueError):
            simulator.run(ir, qubit_count=qubit_count, shots=shots_count)
    else:
        # index error since you're indexing from a logical qubit
        with pytest.raises(IndexError):
            simulator.run(ir, shots=shots_count)


@pytest.mark.parametrize("batch_size", [1, 5, 10])
@pytest.mark.parametrize("targets", [(None), ([1]), ([0])])
def test_simulator_bell_pair_result_types(bell_ir_with_result, targets, batch_size, caplog):
    simulator = StateVectorSimulator()
    ir = bell_ir_with_result(targets)
    if isinstance(ir, JaqcdProgram):
        result = simulator.run(ir, qubit_count=2, shots=0, batch_size=batch_size)
    else:
        result = simulator.run(ir, shots=0, batch_size=batch_size)
    assert len(result.resultTypes) == 2
    assert result.resultTypes[0].type == Amplitude(states=["11"])
    assert np.isclose(result.resultTypes[0].value["11"], 1 / np.sqrt(2))
    expected_expectation = Expectation(observable=["x"], targets=targets)
    assert result.resultTypes[1].type == expected_expectation
    assert np.allclose(result.resultTypes[1].value, 0 if targets else [0, 0])
    assert result.taskMetadata == TaskMetadata(
        id=result.taskMetadata.id,
        deviceId=StateVectorSimulator.DEVICE_ID,
        shots=0,
        createdAt=result.taskMetadata.createdAt,
        endedAt=result.taskMetadata.endedAt,
    )
    assert result.additionalMetadata == AdditionalMetadata(action=ir)
    assert not caplog.text


def test_simulator_fails_samples_0_shots():
    simulator = StateVectorSimulator()
    jaqcd = JaqcdProgram.parse_raw(
        json.dumps(
            {
                "instructions": [{"type": "h", "target": 0}],
                "results": [{"type": "sample", "observable": ["x"], "targets": [0]}],
            }
        )
    )
    qasm = OpenQASMProgram(
        source="""
        qubit q;
        h q;
        #pragma braket result sample x(q)
        """
    )
    with pytest.raises(ValueError):
        simulator.run(jaqcd, qubit_count=1, shots=0)
    with pytest.raises(ValueError):
        simulator.run(qasm, shots=0)


@pytest.mark.parametrize(
    "result_types,expected",
    [
        (
            [
                {"type": "expectation", "observable": ["x"], "targets": [1]},
                {"type": "variance", "observable": ["x"], "targets": [1]},
            ],
            [0, 1],
        ),
        (
            [
                {"type": "expectation", "observable": ["x"]},
                {"type": "variance", "observable": ["x"], "targets": [1]},
            ],
            [[0, 0], 1],
        ),
        (
            [
                {
                    "type": "expectation",
                    "observable": [[[[0, 0], [1, 0]], [[1, 0], [0, 0]]]],
                    "targets": [1],
                },
                {
                    "type": "variance",
                    "observable": [[[[0, 0], [1, 0]], [[1, 0], [0, 0]]]],
                    "targets": [1],
                },
            ],
            [0, 1],
        ),
        (
            [
                {
                    "type": "expectation",
                    "observable": ["x", [[[0, 0], [1, 0]], [[1, 0], [0, 0]]]],
                    "targets": [0, 1],
                },
                {
                    "type": "expectation",
                    "observable": ["x", [[[0, 0], [1, 0]], [[1, 0], [0, 0]]]],
                    "targets": [0, 1],
                },
            ],
            [1, 1],
        ),
        (
            [
                {"type": "variance", "observable": ["x"], "targets": [1]},
                {"type": "expectation", "observable": ["x"]},
                {
                    "type": "expectation",
                    "observable": ["x", [[[0, 0], [1, 0]], [[1, 0], [0, 0]]]],
                    "targets": [0, 1],
                },
            ],
            [1, [0, 0], 1],
        ),
    ],
)
def test_simulator_valid_observables(result_types, expected):
    simulator = StateVectorSimulator()
    prog = JaqcdProgram.parse_raw(
        json.dumps(
            {
                "instructions": [
                    {"type": "h", "target": 0},
                    {"type": "cnot", "target": 1, "control": 0},
                ],
                "results": result_types,
            }
        )
    )
    result = simulator.run(prog, qubit_count=2, shots=0)
    for i in range(len(result_types)):
        assert np.allclose(result.resultTypes[i].value, expected[i])


@pytest.mark.parametrize(
    "result_types,expected",
    [
        (
            """
            #pragma braket result expectation x(q[1])
            #pragma braket result variance x(q[1])
            """,
            [0, 1],
        ),
        (
            """
            #pragma braket result expectation x all
            #pragma braket result variance x(q[1])
            """,
            [[0, 0], 1],
        ),
        (
            """
            #pragma braket result expectation hermitian([[0, 1], [1, 0]]) q[1]
            #pragma braket result variance hermitian([[0, 1], [1, 0]]) q[1]
            """,
            [0, 1],
        ),
        (
            """
            #pragma braket result expectation x(q[0]) @ hermitian([[0, 1], [1, 0]]) q[1]
            #pragma braket result expectation x(q[0]) @ hermitian([[0, 1], [1, 0]]) q[1]
            """,
            [1, 1],
        ),
        (
            """
            #pragma braket result variance x(q[1])
            #pragma braket result expectation x all
            #pragma braket result expectation x(q[0]) @ hermitian([[0, 1], [1, 0]]) q[1]
            """,
            [1, [0, 0], 1],
        ),
    ],
)
def test_simulator_valid_observables_qasm(result_types, expected, caplog):
    simulator = StateVectorSimulator()
    prog = OpenQASMProgram(
        source=f"""
        qubit[2] q;
        h q[0];
        cnot q[0], q[1];
        {result_types}
        """
    )
    result = simulator.run(prog, shots=0)
    for i in range(len(result_types.split("\n")) - 2):
        assert np.allclose(result.resultTypes[i].value, expected[i])
    assert not caplog.text


@pytest.mark.parametrize("shots", [0, 10])
def test_simulator_rejects_sum_observable_qasm(shots):
    prog = OpenQASMProgram(
        source="""
        qubit[2] q;
        h q[0];
        rx(0.5) q[1];
        cnot q[0], q[1];
        ry(0.5) q[0];
        #pragma braket result expectation x(q[0]) @ x(q[1]) + z(q[0]) @ z(q[1])
        """
    )

    with pytest.raises(TypeError, match="Sum observables are not supported"):
        StateVectorSimulator().run(prog, shots=shots)


def test_observable_hash_tensor_product():
    matrix = np.eye(4)
    obs = observables.TensorProduct(
        [observables.PauliX([0]), observables.Hermitian(matrix, [1, 2]), observables.PauliY([1])]
    )
    hash_dict = StateVectorSimulator._observable_hash(obs)
    matrix_hash = hash_dict[1]
    assert hash_dict == {0: "PauliX", 1: matrix_hash, 2: matrix_hash, 3: "PauliY"}


def test_basis_rotation(caplog):
    qasm = """
    qubit q;
    qubit[2] qs;
    i q;
    h qs;
    #pragma braket result expectation x(q[0])
    #pragma braket result expectation x(qs[0]) @ i(qs[1])
    #pragma braket result variance x(q[0])
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=1000)
    measurements = np.array(result.measurements, dtype=int)
    assert 400 < np.sum(measurements, axis=0)[0] < 600
    assert np.sum(measurements, axis=0)[1] == 0
    assert 400 < np.sum(measurements, axis=0)[2] < 600
    assert not caplog.text


def test_basis_rotation_all(caplog):
    qasm = """
    qubit q;
    qubit[2] qs;
    h q;
    h qs;
    #pragma braket result variance x all
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=1000)
    measurements = np.array(result.measurements, dtype=int)
    assert np.array_equal(measurements, np.zeros([1000, 3]))


@pytest.mark.parametrize(
    "qasm, error_string",
    (
        (
            """
        qubit[2] q;
        i q;
        #pragma braket result expectation x(q[0])
        // # noqa: E501
        #pragma braket result expectation hermitian([[-6+0im, 2+1im, -3+0im, -5+2im], [2-1im, 0im, 2-1im, -5+4im], [-3+0im, 2+1im, 0im, -4+3im], [-5-2im, -5-4im, -4-3im, -6+0im]]) q[0:1]
        """,
            "Qubit part of incompatible results targets",
        ),
        (
            """
        qubit[2] q;
        i q;
        // # noqa: E501
        // # noqa: E501
        #pragma braket result expectation hermitian([[-6+0im, 2+1im, -3+0im, -5+2im], [2-1im, 0im, 2-1im, -5+4im], [-3+0im, 2+1im, 0im, -4+3im], [-5-2im, -5-4im, -4-3im, -6+0im]]) q[0:1]
        // # noqa: E501
        #pragma braket result expectation hermitian([[-5+0im, 2+1im, -3+0im, -5+2im], [2-1im, 0im, 2-1im, -5+4im], [-3+0im, 2+1im, 0im, -4+3im], [-5-2im, -5-4im, -4-3im, -6+0im]]) q[0:1]
        """,
            "Conflicting result types applied to a single qubit",
        ),
        (
            """
        qubit[2] q;
        i q;
        #pragma braket result expectation x(q[0])
        #pragma braket result expectation z(q[0]) @ x(q[1])
        """,
            "Conflicting result types applied to a single qubit",
        ),
    ),
)
def test_partially_overlapping_basis_rotation(qasm, error_string):
    with pytest.raises(ValueError, match=error_string):
        simulator = StateVectorSimulator()
        simulator.run(OpenQASMProgram(source=qasm), shots=1000)


def test_sample(caplog):
    qasm = """
    qubit[2] qs;
    i qs;
    #pragma braket result sample x(qs[0]) @ i(qs[1])
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=1000)
    measurements = np.array(result.measurements, dtype=int)
    assert 400 < np.sum(measurements, axis=0)[0] < 600
    assert np.sum(measurements, axis=0)[1] == 0
    assert not caplog.text


def test_adjoint_gradient_pragma_sv1():
    simulator = StateVectorSimulator()
    prog = OpenQASMProgram(
        source="""
        input float alpha;
        input float beta;
        qubit[1] q;
        h q[0];
        #pragma braket result adjoint_gradient h(q[0]) alpha, beta
        """,
        inputs={"alpha": 0.2, "beta": 0.3},
    )
    ag_not_supported = "Result type adjoint_gradient is not supported."

    with pytest.raises(TypeError, match=ag_not_supported):
        simulator.run(prog, shots=0)


def test_missing_input():
    qasm = """
    input int[8] in_int;
    int[8] doubled;

    doubled = in_int * 2;
    qubit q;
    rx(doubled) q;
    """
    simulator = StateVectorSimulator()
    missing_input = "Missing input variable 'in_int'."
    with pytest.raises(NameError, match=missing_input):
        simulator.run(OpenQASMProgram(source=qasm), shots=1000)


def test_measure_targets():
    qasm = """
    qubit[2] q;
    bit[1] b;
    h q[0];
    cnot q[0], q[1];
    b[0] = measure q[0];
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=1000)
    measurements = np.array(result.measurements, dtype=int)
    assert 400 < np.sum(measurements, axis=0)[0] < 600
    assert len(measurements[0]) == 1
    assert result.measuredQubits == [0]


def test_measure_no_gates():
    qasm = """
    bit[4] b;
    qubit[4] q;
    b[0] = measure q[0];
    b[1] = measure q[1];
    b[2] = measure q[2];
    b[3] = measure q[3];
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=1000)
    measurements = np.array(result.measurements, dtype=int)
    assert np.all(measurements == np.zeros((1000, 4)))
    # assert np.sum(measurements, axis=0)[2] == 0
    # assert len(measurements[0]) == 4
    assert result.measuredQubits == [0, 1, 2, 3]


def test_measure_with_qubits_not_used():
    qasm = """
    bit[5] b;
    qubit[5] q;
    h q[1];
    cnot q[1], q[3];
    b = measure q;
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=1000)
    measurements = np.array(result.measurements, dtype=int)
    assert 400 < np.sum(measurements, axis=0)[1] < 600
    assert 400 < np.sum(measurements, axis=0)[3] < 600
    assert np.sum(measurements, axis=0)[0] == 0
    assert np.sum(measurements, axis=0)[2] == 0
    assert np.sum(measurements, axis=0)[4] == 0
    assert len(measurements[0]) == 5
    assert result.measuredQubits == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    "operation, state_vector",
    [
        ["rx(π) q[0];", [0, -1j]],
        ["rx(pi) q[0];", [0, -1j]],
        ["rx(ℇ) q[0];", [0.21007866, -0.97768449j]],
        ["rx(euler) q[0];", [0.21007866, -0.97768449j]],
        ["rx(τ) q[0];", [-1, 0]],
        ["rx(tau) q[0];", [-1, 0]],
        ["rx(pi + pi) q[0];", [-1, 0]],
        ["rx(pi - pi) q[0];", [1, 0]],
        ["rx(-pi + pi) q[0];", [1, 0]],
        ["rx(pi * 2) q[0];", [-1, 0]],
        ["rx(pi / 2) q[0];", [0.70710678, -0.70710678j]],
        ["rx(-pi / 2) q[0];", [0.70710678, 0.70710678j]],
        ["rx(-pi) q[0];", [0, 1j]],
        ["rx(pi + 2 * pi) q[0];", [0, 1j]],
        ["rx(pi + pi / 2) q[0];", [-0.70710678, -0.70710678j]],
        ["rx((pi / 4) + (pi / 2) / 2) q[0];", [0.70710678, -0.70710678j]],
        ["rx(0) q[0];", [1, 0]],
        ["rx(0 + 0) q[0];", [1, 0]],
        ["rx((1.1 + 2.04) / 2) q[0];", [0.70738827, -0.70682518j]],
        ["rx((6 - 2.86) * 0.5) q[0];", [0.70738827, -0.70682518j]],
        ["rx(pi ** 2) q[0];", [0.22058404, 0.97536797j]],
    ],
)
def test_rotation_parameter_expressions(operation, state_vector):
    qasm = f"""
    OPENQASM 3.0;
    bit[1] b;
    qubit[1] q;
    {operation}
    #pragma braket result state_vector
    """
    simulator = StateVectorSimulator()
    result = simulator.run(OpenQASMProgram(source=qasm), shots=0)
    assert result.resultTypes[0].type == StateVector()
    assert np.allclose(result.resultTypes[0].value, np.array(state_vector))


def test_noncontiguous_qubits_jaqcd(noncontiguous_jaqcd):
    prg = JaqcdProgram.parse_raw(noncontiguous_jaqcd)
    result = StateVectorSimulator().run(prg, qubit_count=2, shots=1)

    assert result.measuredQubits == [0, 1]
    assert result.measurements in ([["0", "0"]], [["1", "1"]])


@pytest.mark.parametrize("qasm_file_name", ["noncontiguous_virtual", "noncontiguous_physical"])
def test_noncontiguous_qubits_openqasm(qasm_file_name):
    simulator = StateVectorSimulator()
    shots = 1000
    result = simulator.run(
        OpenQASMProgram(source=f"test/resources/{qasm_file_name}.qasm"), shots=shots
    )

    assert result.measuredQubits == [2, 8]
    measurements = np.array(result.measurements, dtype=int)
    assert measurements.shape == (shots, 2)
    assert all(
        (np.allclose(measurement, [0, 0]) or np.allclose(measurement, [1, 1]))
        for measurement in measurements
    )


def test_noncontiguous_qubits_jaqcd_multiple_controls():
    jaqcd_program = {
        "braketSchemaHeader": {"name": "braket.ir.jaqcd.program", "version": "1"},
        "instructions": [
            {"type": "x", "target": 3},
            {"type": "x", "target": 4},
            {"type": "ccnot", "controls": [3, 4], "target": 5},
        ],
    }
    prg = JaqcdProgram.parse_raw(json.dumps(jaqcd_program))
    result = StateVectorSimulator().run(prg, qubit_count=3, shots=1)

    assert result.measuredQubits == [0, 1, 2]
    assert result.measurements == [["1", "1", "1"]]


def test_noncontiguous_qubits_jaqcd_multiple_targets():
    jaqcd_program = {
        "braketSchemaHeader": {"name": "braket.ir.jaqcd.program", "version": "1"},
        "instructions": [{"type": "x", "target": 3}, {"type": "swap", "targets": [3, 4]}],
        "results": [{"type": "expectation", "observable": ["z"], "targets": [4]}],
    }
    prg = JaqcdProgram.parse_raw(json.dumps(jaqcd_program))
    result = StateVectorSimulator().run(prg, qubit_count=2, shots=0)

    assert result.measuredQubits == [0, 1]
    assert result.resultTypes[0].value == -1


def test_run_multiple():
    payloads = [
        OpenQASMProgram(
            source=f"""
            OPENQASM 3.0;
            bit[1] b;
            qubit[1] q;
            {gate} q[0];
            #pragma braket result state_vector
            """
        )
        for gate in ["h", "z", "x"]
    ]
    simulator = StateVectorSimulator()
    results = simulator.run_multiple(payloads, shots=0)
    assert np.allclose(results[0].resultTypes[0].value, np.array([1, 1]) / np.sqrt(2))
    assert np.allclose(results[1].resultTypes[0].value, np.array([1, 0]))
    assert np.allclose(results[2].resultTypes[0].value, np.array([0, 1]))


@pytest.mark.parametrize(
    "n_qubits,qubit_0,qubit_1",
    [
        (2, 0, 1),  # 2 qubits, swap 0 and 1
        (3, 0, 2),  # 3 qubits, swap 0 and 2
        (4, 1, 2),  # 4 qubits, swap 1 and 2
    ],
)
def test_run_multiple_swap_large(n_qubits, qubit_0, qubit_1):
    payload = OpenQASMProgram(
        source=f"""
        OPENQASM 3.0;
        qubit[{n_qubits}] q;
        h q[0:{n_qubits}];
        swap q[{qubit_0}], q[{qubit_1}];
        #pragma braket result state_vector
        """
    )

    simulator = StateVectorSimulator()
    result = simulator.run(payload, shots=0)

    size = 1 << n_qubits
    assert np.allclose(np.sum(np.abs(result.resultTypes[0].value) ** 2), 1.0)
    assert len(result.resultTypes[0].value) == size

    double_swap = OpenQASMProgram(
        source=f"""
        OPENQASM 3.0;
        qubit[{n_qubits}] q;
        h q[0:{n_qubits}];
        swap q[{qubit_0}], q[{qubit_1}];
        swap q[{qubit_0}], q[{qubit_1}];
        #pragma braket result state_vector
        """
    )

    double_result = simulator.run(double_swap, shots=0)
    expected_state = np.ones(size) / np.sqrt(size)
    assert np.allclose(double_result.resultTypes[0].value, expected_state)


def test_multiply_matrix_controlled_no_swap_info():
    state = np.zeros((2, 2), dtype=complex)
    state[0, 1] = 1.0

    x_matrix = np.array([[0, 1], [1, 0]], dtype=complex)

    result = multiply_matrix(
        state=state,
        matrix=x_matrix,
        targets=(1,),
        controls=(0,),
        control_state=(0,),
        return_swap_info=False,
    )

    expected = np.zeros((2, 2), dtype=complex)
    expected[0, 0] = 1.0

    assert isinstance(result, np.ndarray)
    assert not isinstance(result, tuple)
    assert np.allclose(result, expected)

    result_with_swap = multiply_matrix(
        state=state,
        matrix=x_matrix,
        targets=(1,),
        controls=(0,),
        control_state=(0,),
        return_swap_info=True,
    )

    assert isinstance(result_with_swap, tuple)
    assert len(result_with_swap) == 2
    assert isinstance(result_with_swap[0], np.ndarray)
    assert isinstance(result_with_swap[1], bool)
    assert np.allclose(result_with_swap[0], expected)


@pytest.mark.parametrize(
    "qasm_all_one, qasm_all_zero",
    [
        (
            "bit[2] b;\nqubit[6] q;\nx q[2];\nx q[5];\nb[0] = measure q[2];\nb[1] = measure q[5];",
            "bit[2] b;\nqubit[6] q;\nz q[2];\nz q[5];\nb[0] = measure q[2];\nb[1] = measure q[5];",
        ),
        (
            "bit[2] b;\nx $2;\nx $5;\nb[0] = measure $2;\nb[1] = measure $5;",
            "bit[2] b;\nz $2;\nz $5;\nb[0] = measure $2;\nb[1] = measure $5;",
        ),
    ],
)
@patch("uuid.uuid4")
def test_run_program_set(mock_uuid, qasm_all_one, qasm_all_zero):
    shots = 10
    patched_id = "foo-bar"

    mock_uuid.return_value = patched_id
    prog1 = Program(source=qasm_all_one)
    prog2 = Program(source=qasm_all_zero)
    program_set = ProgramSet(programs=[prog1, prog2])
    result = StateVectorSimulator().run(program_set, shots=shots)

    expected_metadata = ProgramSetTaskMetadata(
        id=patched_id,
        requestedShots=shots,
        successfulShots=shots,
        totalFailedExecutables=0,
        deviceId="braket_sv",
        programMetadata=[
            ProgramMetadata(executables=[ProgramSetExecutableResultMetadata()]),
            ProgramMetadata(executables=[ProgramSetExecutableResultMetadata()]),
        ],
        createdAt=result.taskMetadata.createdAt,
        endedAt=result.taskMetadata.endedAt,
    )
    expected_program_0_executable_results = ProgramSetExecutableResult(
        inputsIndex=0,
        measurements=[[1, 1], [1, 1], [1, 1], [1, 1], [1, 1]],
        measuredQubits=[2, 5],
    )
    expected_program_1_executable_results = ProgramSetExecutableResult(
        inputsIndex=0,
        measurements=[[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
        measuredQubits=[2, 5],
    )
    assert result.programResults[0].executableResults[0] == expected_program_0_executable_results
    assert result.programResults[1].executableResults[0] == expected_program_1_executable_results
    assert result.taskMetadata == expected_metadata


@patch("uuid.uuid4")
def test_program_set_parametric(mock_uuid):
    shots = 10
    patched_id = "foo-bar-parametric"

    mock_uuid.return_value = patched_id
    qasm = """
    OPENQASM 3.0;
    input float theta;
    bit[1] b;
    qubit[1] q;
    rx(theta) q[0];
    b = measure q;
    """
    program_set = ProgramSet(
        programs=[Program(source=qasm, inputs={"theta": [3.141592653589793, 6.283185307179586]})]
    )
    result = StateVectorSimulator().run(program_set, shots=shots)

    expected_metadata = ProgramSetTaskMetadata(
        id=patched_id,
        requestedShots=shots,
        successfulShots=shots,
        totalFailedExecutables=0,
        deviceId="braket_sv",
        programMetadata=[
            ProgramMetadata(
                executables=[
                    ProgramSetExecutableResultMetadata(),
                    ProgramSetExecutableResultMetadata(),
                ]
            )
        ],
        createdAt=result.taskMetadata.createdAt,
        endedAt=result.taskMetadata.endedAt,
    )
    expected_program_executable_0_results = ProgramSetExecutableResult(
        inputsIndex=0,
        measurements=[[1], [1], [1], [1], [1]],
        measuredQubits=[0],
    )
    expected_program_executable_1_results = ProgramSetExecutableResult(
        inputsIndex=1,
        measurements=[[0], [0], [0], [0], [0]],
        measuredQubits=[0],
    )
    assert result.programResults[0].executableResults[0] == expected_program_executable_0_results
    assert result.programResults[0].executableResults[1] == expected_program_executable_1_results
    assert result.taskMetadata == expected_metadata


def test_program_set_invalid_shots():
    program = Program(source="bit[2] b;\nqubit[2] q;\nx q;\nb = measure q;")
    program_set = ProgramSet(programs=[program, program])
    with pytest.raises(ValueError):
        StateVectorSimulator().run(program_set, shots=0)
    with pytest.raises(ValueError):
        StateVectorSimulator().run(program_set, shots=5)


def test_program_set_validation():
    """Test that program set validation works correctly for valid and invalid programs."""
    valid_program = Program(source="bit[2] b;\nqubit[2] q;\nx q;\nb = measure q;")
    valid_program_set = ProgramSet(programs=[valid_program])

    simulator = StateVectorSimulator()
    result = simulator.run(valid_program_set, shots=10)
    assert result is not None

    valid_program_2 = Program(source="bit[1] b;\nqubit[1] q;\nh q;\nb = measure q;")
    multi_program_set = ProgramSet(programs=[valid_program, valid_program_2])

    result = simulator.run(multi_program_set, shots=10)
    assert result is not None


_TWO_QUBIT_BASE_MATRICES = {
    "cnot": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex),
    "swap": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex),
    "cz": np.diag([1, 1, 1, -1]).astype(complex),
    "iswap": np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex),
}

_CONTROLLED_BASE_MATRICES = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "h": np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    "s": np.diag([1, 1j]).astype(complex),
    **_TWO_QUBIT_BASE_MATRICES,
}


def _controlled_unitary(matrix, control_state):
    size = len(matrix)
    unitary = np.eye(size << len(control_state), dtype=complex)
    offset = int("".join(str(value) for value in control_state), 2) * size
    unitary[offset : offset + size, offset : offset + size] = matrix
    return unitary


def _openqasm_matrix(matrix):
    return (
        "["
        + ", ".join("[" + ", ".join(f"{z.real}{z.imag:+}im" for z in row) + "]" for row in matrix)
        + "]"
    )


def _assert_same_state_vector(*sources):
    result_type = "#pragma braket result state_vector\n"
    results = [
        np.asarray(
            StateVectorSimulator()
            .run(OpenQASMProgram(source=source + result_type), shots=0)
            .resultTypes[0]
            .value
        )
        for source in sources
    ]
    assert np.allclose(*results)


@pytest.mark.parametrize("power", [0, 2, 3, -1, -2, 0.5, -0.5, 1.5])
@pytest.mark.parametrize("gate", list(_TWO_QUBIT_BASE_MATRICES))
def test_pow_two_qubit_gate_matches_unitary(gate, power):
    preparation = "qubit[2] q;\nry(0.7) q[0];\nry(0.3) q[1];\n"
    powered = f"OPENQASM 3.0;\n{preparation}pow({power}) @ {gate} q[0], q[1];\n"
    matrix = fractional_matrix_power(_TWO_QUBIT_BASE_MATRICES[gate], power)
    unitary = (
        f"OPENQASM 3.0;\n{preparation}"
        f"#pragma braket unitary({_openqasm_matrix(matrix)}) q[0], q[1]\n"
    )
    _assert_same_state_vector(powered, unitary)


@pytest.mark.parametrize("qubit_count", [4, 7])
@pytest.mark.parametrize(
    "gate, controls, control_state, targets",
    [
        ("x", (2,), (1,), (0,)),
        ("h", (3,), (0,), (1,)),
        ("s", (1,), (1,), (0,)),
        ("x", (0, 1), (1, 0), (2,)),
        ("h", (3, 1), (0, 1), (0,)),
        ("cnot", (1,), (1,), (0, 2)),
        ("swap", (3,), (1,), (0, 1)),
        ("cz", (2,), (0,), (3, 0)),
        ("iswap", (0, 2), (0, 1), (3, 1)),
    ],
)
def test_control_modifiers_match_unitary(gate, controls, control_state, targets, qubit_count):
    preparation = f"qubit[{qubit_count}] q;\n" + "".join(
        f"ry({0.3 + 0.4 * qubit}) q[{qubit}];\nrz({0.2 + 0.3 * qubit}) q[{qubit}];\n"
        for qubit in range(qubit_count)
    )
    modifiers = "".join("ctrl @ " if value else "negctrl @ " for value in control_state)
    qubits = ", ".join(f"q[{qubit}]" for qubit in (*controls, *targets))
    controlled = f"OPENQASM 3.0;\n{preparation}{modifiers}{gate} {qubits};\n"
    matrix = _controlled_unitary(_CONTROLLED_BASE_MATRICES[gate], control_state)
    unitary = (
        f"OPENQASM 3.0;\n{preparation}#pragma braket unitary({_openqasm_matrix(matrix)}) {qubits}\n"
    )
    _assert_same_state_vector(controlled, unitary)


def test_output_classical_value_derived_from_unreported_register():
    """Only the ``int`` output is reported. The bit register it is computed from
    is measured, but is not an output."""
    qasm = """
    OPENQASM 3.0;
    output int n;
    bit[2] b;
    qubit[2] q;
    x q;
    b = measure q;
    n = uint(b) + 1;
    """
    result = StateVectorSimulator().run(OpenQASMProgram(source=qasm), shots=10)
    assert result.outputs == [{"n": 4}] * 10


def test_output_mid_circuit_measurement_register_not_reported():
    """The mid-circuit measurement ``m`` drives control flow but is not an output.
    Only ``r`` is reported."""
    qasm = """
    OPENQASM 3.0;
    output bit r;
    bit m;
    qubit[2] q;
    h q[0];
    m = measure q[0];
    if (m) { x q[1]; }
    r = measure q[1];
    """
    result = StateVectorSimulator().run(OpenQASMProgram(source=qasm), shots=100)
    assert all(output.keys() == {"r"} for output in result.outputs)
    assert {output["r"] for output in result.outputs} == {0, 1}
    assert result.measurements is None
