# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test utility functions for the circuit synthesis module."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pytest
import stim
import z3
from qiskit import AncillaRegister, ClassicalRegister, QuantumCircuit, QuantumRegister
from stim import Flow, PauliString

from mqt.qecc.circuit_synthesis.circuit_utils import (
    collect_circuit_layers,
    compact_stim_circuit,
    compose_circuits,
    compose_compact_stim_circuits,
    get_stim_qubit_values,
    measured_qubits,
    num_two_qubit_gates,
    qiskit_to_stim_circuit,
    relabel_qubits,
    remove_single_qubit_gates,
    remove_swap_gates,
    two_qubit_gate_depth,
    unmeasured_qubits,
)
from mqt.qecc.circuit_synthesis.synthesis_utils import (
    measure_flagged,
    measure_stab_unflagged,
    odd_overlap,
    symbolic_scalar_mult,
    symbolic_vector_add,
    symbolic_vector_eq,
    vars_to_stab,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt
    from qiskit.circuit import AncillaQubit, Clbit, Qubit


class MatrixTest(NamedTuple):
    """Test matrix and expected results."""

    matrix: npt.NDArray[np.int8]
    min_col_ops: int
    max_parallel_steps: int


def check_correct_elimination(
    matrix: npt.NDArray[np.int8],
    final_matrix: npt.NDArray[np.int8],
    col_ops: list[tuple[int, int]],
) -> bool:
    """Check if the matrix is correctly eliminated."""
    matrix = matrix.copy()
    for op in col_ops:
        matrix[:, op[1]] = (matrix[:, op[0]] + matrix[:, op[1]]) % 2
    return np.array_equal(matrix, final_matrix)


def get_n_parallel_layers(ops: list[tuple[int, int]]) -> int:
    """Get the number of parallel layers in the elimination."""
    used_cols: set[int] = set()
    layer = 0
    for op in ops:
        if op[0] in used_cols or op[1] in used_cols:
            layer += 1
            used_cols = set()
        used_cols.add(op[0])
        used_cols.add(op[1])
    return layer


@pytest.fixture
def identity_matrix() -> MatrixTest:
    """Return a 4x4 identity matrix."""
    return MatrixTest(np.eye(4, dtype=np.int8), 0, 0)


@pytest.fixture
def full_matrix() -> MatrixTest:
    """Return a 4x4 matrix with all ones."""
    return MatrixTest(
        np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], dtype=np.int8),
        3,
        2,
    )


@pytest.fixture
def single_row_matrix() -> MatrixTest:
    """Return a matrix with a single row."""
    return MatrixTest(np.array([[1, 0, 1, 0]], dtype=np.int8), 1, 1)


@pytest.fixture
def single_column_matrix() -> MatrixTest:
    """Return a matrix with a single ."""
    return MatrixTest(np.array([[1], [0], [1], [1]], dtype=np.int8), 0, 0)


class MeasurementTest(NamedTuple):
    """Class containing all information for a measurement test."""

    qc: QuantumCircuit
    stab: list[Qubit]
    ancilla: AncillaQubit
    measurement_bit: Clbit


def _make_measurement_test(n: int, stab: list[int]) -> MeasurementTest:
    q = QuantumRegister(n, "q")
    c = ClassicalRegister(1, "c")
    anc = AncillaRegister(1, "anc")
    qc = QuantumCircuit(q, c, anc)
    stab_qubits = [q[i] for i in stab]
    ancilla = anc[0]
    measurement_bit = c[0]
    return MeasurementTest(qc, stab_qubits, ancilla, measurement_bit)


def correct_stabilizer_propagation(
    qc: QuantumCircuit, stab: list[Qubit], ancilla: AncillaQubit, z_measurement: bool
) -> bool:
    """Check that the stabilizer is propagated correctly."""
    circ = qiskit_to_stim_circuit(qc)
    pauli = "Z" if z_measurement else "X"
    anc_idx = qc.find_bit(ancilla).index
    initial_pauli = PauliString("_" * (anc_idx) + "Z" + "_" * (len(qc.qubits) - anc_idx - 1))
    final_pauli = PauliString(
        "".join([pauli if q in stab else "_" for q in qc.qubits]) + "_" * (len(qc.qubits) - anc_idx - 1)
    )
    f = Flow(input=initial_pauli, output=final_pauli, measurements=[qc.num_ancillas - 1])
    return bool(circ.has_flow(f))


@pytest.mark.parametrize("w", list(range(4, 12)))
@pytest.mark.parametrize("z_measurement", [True, False])
def test_one_flag_measurements(w: int, z_measurement: bool) -> None:
    """Test one-flag measurement circuits."""
    z_test = _make_measurement_test(w, list(range(w)))
    qc = z_test.qc
    stab = z_test.stab
    ancilla = z_test.ancilla
    measurement_bit = z_test.measurement_bit

    measure_flagged(qc, stab, ancilla, measurement_bit, t=1, z_measurement=z_measurement)
    assert qc.depth() == len(stab) + 3 + 2 * int(not z_measurement)  # 6 CNOTs + Measurement + 2 possible hadamards
    assert qc.count_ops().get("cx", 0) == len(stab) + 2  # CNOTs from measurement + 2 flagging CNOTs
    assert correct_stabilizer_propagation(qc, stab, ancilla, z_measurement)


@pytest.mark.parametrize("w", list(range(4, 20)))
@pytest.mark.parametrize("z_measurement", [True, False])
def test_two_flag_measurements(w: int, z_measurement: bool) -> None:
    """Test two-flag measurement circuits."""
    z_test = _make_measurement_test(w, list(range(w)))
    qc = z_test.qc
    stab = z_test.stab
    ancilla = z_test.ancilla
    measurement_bit = z_test.measurement_bit

    measure_flagged(qc, stab, ancilla, measurement_bit, t=2, z_measurement=z_measurement)
    assert correct_stabilizer_propagation(qc, stab, ancilla, z_measurement)


@pytest.mark.parametrize("w", [4, 5, 6, 7, 8, 11, 12])
@pytest.mark.parametrize("z_measurement", [True, False])
def test_three_flag_measurements(w: int, z_measurement: bool) -> None:
    """Test three-flag measurement circuits."""
    z_test = _make_measurement_test(w, list(range(w)))
    qc = z_test.qc
    stab = z_test.stab
    ancilla = z_test.ancilla
    measurement_bit = z_test.measurement_bit

    measure_flagged(qc, stab, ancilla, measurement_bit, t=3, z_measurement=z_measurement)
    assert correct_stabilizer_propagation(qc, stab, ancilla, z_measurement)


@pytest.mark.parametrize("w", list(range(4, 30)))
@pytest.mark.parametrize("z_measurement", [True, False])
def test_unflagged_measurements(w: int, z_measurement: bool) -> None:
    """Test unflagged measurement circuits."""
    z_test = _make_measurement_test(w, list(range(w)))
    qc = z_test.qc
    stab = z_test.stab
    ancilla = z_test.ancilla
    measurement_bit = z_test.measurement_bit

    measure_stab_unflagged(qc, stab, ancilla, measurement_bit, z_measurement)
    assert correct_stabilizer_propagation(qc, stab, ancilla, z_measurement)


@pytest.mark.parametrize("w", [5, 6])
@pytest.mark.parametrize("z_measurement", [True, False])
def test_w_flag(w: int, z_measurement: bool) -> None:
    """Test three-flag measurement circuits."""
    z_test = _make_measurement_test(w, list(range(w)))
    qc = z_test.qc
    stab = z_test.stab
    ancilla = z_test.ancilla
    measurement_bit = z_test.measurement_bit

    measure_flagged(qc, stab, ancilla, measurement_bit, t=w, z_measurement=z_measurement)
    assert correct_stabilizer_propagation(qc, stab, ancilla, z_measurement)


def test_compact_stim_circuit() -> None:
    """Test compaction method."""
    circ = stim.Circuit()
    circ.append("H", [0])
    circ.append("CX", [0, 1])
    circ.append("H", [2])
    circ.append("CX", [2, 3])

    assert len(circ) == 4
    compacted = compact_stim_circuit(circ, scheduling_method="asap")
    assert len(compacted) == 2
    compacted = compact_stim_circuit(circ, scheduling_method="alap")
    assert len(compacted) == 2


def test_compose_compact_stim_circuits() -> None:
    """Test compaction method."""
    circ1 = stim.Circuit()
    circ1.append("H", [0])
    circ1.append("CX", [0, 1])
    circ2 = stim.Circuit()
    circ2.append("CX", [2, 3])

    compacted1 = compose_compact_stim_circuits([circ1, circ2], align="start")
    assert len(compacted1) == 2
    assert compacted1 == stim.Circuit("H 0\nCX 2 3 0 1")
    compacted2 = compose_compact_stim_circuits([circ1, circ2], align="end")
    assert len(compacted2) == 2
    assert compacted2 == stim.Circuit("H 0\nCX 0 1 2 3")


def test_invalid_compose_option() -> None:
    """Test invalid compaction option raises an error."""
    circ1 = stim.Circuit(" ")
    with pytest.raises(ValueError, match="align must be 'start' or 'end'"):
        compose_compact_stim_circuits([circ1], align="foo")


class TestSymbolicVectorOperations:
    """Test class for symbolic vector operations, including ~odd_overlap~."""

    x = z3.Bool("x")
    y = z3.Bool("y")

    @pytest.mark.parametrize(
        ("lhs", "rhs", "expected_result"),
        [
            (np.array([True, False, True]), np.array([False, True, False]), z3.unsat),
            (np.array([True, False, True]), np.array([True, False, True]), z3.sat),
            (np.array([x, y, z3.Not(x)]), np.array([x, y, z3.Not(x)]), z3.sat),
            (np.array([x, y, z3.Not(x)]), np.array([y, x, y]), z3.unsat),
            (np.array([True, False, x]), np.array([True, False, x]), z3.sat),
            (np.array([True, False, x]), np.array([False, True, x]), z3.unsat),
            (np.array([], dtype=bool), np.array([], dtype=bool), z3.sat),
        ],
    )
    def test_symbolic_vector_eq(self, lhs, rhs, expected_result):  # ruff:ignore[no-self-use]
        """Parameterized test for ~symbolic_vector_eq~."""
        # Test equal vectors
        solver = z3.Solver()
        solver.add(symbolic_vector_eq(lhs, rhs))
        assert solver.check() == expected_result

    def test_symbolic_vector_eq_different_lengths(self):
        """Test symbolic_vector_eq with vectors of different lengths."""
        lhs = np.array([True, False, self.x])
        rhs = np.array([True, False])
        with pytest.raises(ValueError, match=r"Vectors must have the same length for equality check."):
            symbolic_vector_eq(lhs, rhs)

    @pytest.mark.parametrize(
        ("v_sym", "v_con", "expected_result"),
        [
            # Empty constant vector
            (
                np.array([z3.Bool(f"x{i}") for i in range(5)]),
                np.array([0, 0, 0, 0, 0], dtype=np.int8),
                z3.unsat,
            ),
            (
                np.array([z3.Bool(f"x{i}") for i in range(5)]),
                np.array([1, 0, 1, 0, 0], dtype=np.int8),
                z3.sat,
            ),
            (
                np.array([z3.Bool(f"x{i}") for i in range(5)]),
                np.array([1, 0, 1, 0, 1], dtype=np.int8),
                z3.sat,
            ),
            # Mixed boolean and symbolic values
            (
                np.array([True, z3.Bool("x1"), False, z3.Bool("x3"), True]),
                np.array([1, 1, 0, 1, 0], dtype=np.int8),
                z3.sat,
            ),
            (np.array([True, x, x]), np.array([False, True, True]), z3.unsat),
        ],
    )
    def test_odd_overlap(self, v_sym, v_con, expected_result):  # ruff:ignore[no-self-use]
        """Parameterized test for ~odd_overlap~."""
        solver = z3.Solver()
        solver.add(odd_overlap(v_sym, v_con))
        assert solver.check() == expected_result, f"Test failed for v_sym={v_sym}, v_con={v_con}"

    @pytest.mark.parametrize(
        ("v", "scalar", "expected_result"),
        [
            # Empty vector
            (np.array([], dtype=np.int8), True, np.array([])),
            # Scalar multiplication with True
            (np.array([1, 0, 1], dtype=np.int8), True, np.array([True, False, True])),
            # Scalar multiplication with False
            (
                np.array([1, 0, 1], dtype=np.int8),
                False,
                np.array([False, False, False]),
            ),
            # Scalar multiplication with a Z3 variable (x)
            (np.array([1, 0, 1], dtype=np.int8), x, np.array([x, False, x])),
            # Scalar multiplication with a Z3 variable (y)
            (np.array([1, 0, 0, 1], dtype=np.int8), y, np.array([y, False, False, y])),
        ],
    )
    def test_symbolic_scalar_mult(self, v, scalar, expected_result):  # ruff:ignore[no-self-use]
        """Parameterized test for ~symbolic_scalar_mult~."""
        result = symbolic_scalar_mult(v, scalar)
        assert np.array_equal(result, expected_result), f"Test failed for v={v}, scalar={scalar}"

    @pytest.mark.parametrize(
        ("v1", "v2", "expected_result"),
        [
            # Empty vectors
            (np.array([]), np.array([]), np.array([])),
            # Addition of boolean vectors
            (
                np.array([True, False, True]),
                np.array([False, True, False]),
                np.array([True, True, True]),
            ),
            # Addition of symbolic vectors
            (
                np.array([x, y, z3.Not(x)]),
                np.array([x, y, z3.Not(x)]),
                np.array([z3.BoolVal(False), z3.BoolVal(False), z3.BoolVal(False)]),
            ),
            # Mixed boolean and symbolic vectors
            (
                np.array([True, False, x]),
                np.array([False, True, y]),
                np.array([True, True, z3.Xor(x, y)]),
            ),
            # Boolean and symbolic simplifications
            (
                np.array([True, x, False]),
                np.array([False, y, True]),
                np.array([True, z3.Xor(x, y), True]),
            ),
        ],
    )
    def test_symbolic_vector_add(self, v1, v2, expected_result):  # ruff:ignore[no-self-use]
        """Parameterized test for ~symbolic_vector_add~."""
        result = symbolic_vector_add(v1, v2)
        assert np.array_equal(result, expected_result), f"Test failed for v1={v1}, v2={v2}"

    @pytest.mark.parametrize(
        ("measurement", "generators", "expected_result"),
        [
            # Single generator
            (
                [True],
                np.array([[1, 0, 1]], dtype=np.int8),
                np.array([True, False, True]),
            ),
            # Multiple generators with boolean measurements
            (
                [True, False],
                np.array([[1, 0, 1], [0, 1, 0]], dtype=np.int8),
                np.array([True, False, True]),
            ),
            # Multiple generators with symbolic measurements
            (
                [x, y],
                np.array([[1, 0, 1], [0, 1, 0]], dtype=np.int8),
                np.array([x, y, x]),
            ),
            # Mixed boolean and symbolic measurements
            (
                [True, y],
                np.array([[1, 0, 1], [0, 1, 0]], dtype=np.int8),
                np.array([True, y, True]),
            ),
        ],
    )
    def test_vars_to_stab_valid_inputs(self, measurement, generators, expected_result):  # ruff:ignore[no-self-use]
        """Test ~vars_to_stab~ with valid inputs."""
        result = vars_to_stab(measurement, generators)
        assert np.array_equal(result, expected_result), (
            f"Test failed for measurement={measurement}, generators={generators}"
        )

    @pytest.mark.parametrize(
        ("measurement", "generators", "expected_exception", "expected_message"),
        [
            # Empty measurement
            (
                [],
                np.array([[1, 0, 1]], dtype=np.int8),
                ValueError,
                "Measurement must not be empty",
            ),
            # Mismatched lengths
            (
                [True],
                np.array([[1, 0, 1], [0, 1, 0]], dtype=np.int8),
                ValueError,
                "Generators and measurement must have the same length",
            ),
        ],
    )
    def test_vars_to_stab_exceptions(self, measurement, generators, expected_exception, expected_message):  # ruff:ignore[no-self-use]
        """Test ~vars_to_stab~ with invalid inputs that raise exceptions."""
        with pytest.raises(expected_exception, match=expected_message):
            vars_to_stab(measurement, generators)


def test_compact_stim_circuit_empty() -> None:
    """Test compaction method on empty circuit."""
    circ = stim.Circuit()
    assert len(circ) == 0
    compacted = compact_stim_circuit(circ)
    assert len(compacted) == 0


def test_collect_circuit_layers_asap() -> None:
    """Test collecting circuit layers with ASAP scheduling."""
    circ = stim.Circuit()
    circ.append("RX", [0])
    circ.append("CX", [0, 1])
    circ.append("TICK")  # ty: ignore[invalid-argument-type]
    circ.append("H", [2])

    layers = collect_circuit_layers(circ, scheduling_method="asap")

    # Two layers: RX+H first (parallel), then CX
    assert len(layers) == 2
    # RX 0 and H 2 can be in either order in the same layer
    assert layers[0] == stim.Circuit("RX 0\nH 2") or layers[0] == stim.Circuit("H 2\nRX 0")
    assert layers[1] == stim.Circuit("CX 0 1")


def test_collect_circuit_layers_alap() -> None:
    """Test collecting circuit layers with ALAP scheduling."""
    circ = stim.Circuit()
    circ.append("RX", [0])
    circ.append("CX", [0, 1])
    circ.append("TICK")  # ty: ignore[invalid-argument-type]
    circ.append("H", [2])

    layers = collect_circuit_layers(circ, scheduling_method="alap")

    # Two layers: CX first, then RX+H
    assert len(layers) == 2
    assert layers[0] == stim.Circuit("RX 0")
    assert layers[1] == stim.Circuit("CX 0 1\nH 2") or layers[1] == stim.Circuit("H 2\nCX 0 1")


def test_invalid_scheduling_method() -> None:
    """Test invalid scheduling method raises an error."""
    circ = stim.Circuit("H 0")
    with pytest.raises(ValueError, match="scheduling_method must be 'asap' or 'alap'"):
        collect_circuit_layers(circ, scheduling_method="foo")


def test_collect_circuit_layers_empty_circuit() -> None:
    """Test collecting layers from an empty circuit."""
    circ = stim.Circuit()
    layers = collect_circuit_layers(circ)
    assert len(layers) == 0  # No layers in an empty circuit


def test_collect_circuit_layers_single_operation() -> None:
    """Test collecting layers from a circuit with a single operation."""
    circ = stim.Circuit("H 0")
    layers = collect_circuit_layers(circ)
    assert len(layers) == 1  # One layer with a single operation
    assert layers[0] == stim.Circuit("H 0")


@pytest.mark.parametrize(
    ("circuit_operations", "expected_unmeasured"),
    [
        ([], []),
        ([("H", [0]), ("CX", [0, 1])], [0, 1]),
        ([("H", [0]), ("CX", [0, 1]), ("MR", [1])], [0]),
        ([("H", [0]), ("CX", [0, 1]), ("M", [1])], [0]),
        ([("H", [0]), ("CX", [0, 1]), ("MX", [0]), ("MZ", [1])], []),
        ([("H", [0]), ("CX", [0, 1]), ("MR", [0]), ("MR", [1])], []),
        (
            [("H", [i]) for i in range(10)] + [("MR", [2]), ("MR", [5]), ("MR", [7])],
            [0, 1, 3, 4, 6, 8, 9],
        ),
    ],
)
def test_unmeasured_qubits(circuit_operations, expected_unmeasured):
    """Parameterized test for unmeasured_qubits."""
    circ = stim.Circuit()
    for op, targets in circuit_operations:
        circ.append_operation(op, targets)
    assert sorted(unmeasured_qubits(circ)) == sorted(expected_unmeasured)


@pytest.mark.parametrize(
    ("circuit_operations", "expected_measured"),
    [
        # Test case 1: Empty circuit
        ([], []),
        # Test case 2: Circuit with no measurements
        ([("H", [0]), ("CX", [0, 1])], []),
        # Test case 3: Circuit with one measurement
        ([("H", [0]), ("CX", [0, 1]), ("MR", [1])], [1]),
        # Test case 4: Circuit with multiple measurements
        ([("H", [0]), ("CX", [0, 1]), ("MR", [1]), ("MR", [0])], [1, 0]),
        # Test case 5: Circuit with interleaved operations and measurements
        (
            [("H", [0]), ("MR", [1]), ("CX", [0, 1]), ("MR", [0]), ("MR", [2])],
            [1, 0, 2],
        ),
        # Test case 6: Large circuit with measurements
        (
            [("H", [i]) for i in range(10)] + [("MR", [2]), ("MR", [5]), ("MR", [7])],
            [2, 5, 7],
        ),
    ],
)
def test_measured_qubits(circuit_operations, expected_measured):
    """Parameterized test for measured_qubits."""
    circ = stim.Circuit()
    for op, targets in circuit_operations:
        circ.append_operation(op, targets)
    assert measured_qubits(circ) == expected_measured


@pytest.mark.parametrize(
    (
        "circ1_ops",
        "circ2_ops",
        "wiring",
        "expected_num_qubits",
        "expected_mapping1",
        "expected_mapping2",
    ),
    [
        # Test case 1: No wiring, circuits are vertically stacked
        (
            [("H", [0]), ("CX", [0, 1])],  # circ1 operations
            [("H", [0]), ("CX", [0, 1])],  # circ2 operations
            None,  # No wiring
            4,  # Total qubits in composed circuit
            {0: 0, 1: 1},  # Mapping for circ1
            {0: 2, 1: 3},  # Mapping for circ2
        ),
        # Test case 2: Wiring connects qubits between circuits
        (
            [("H", [0]), ("CX", [0, 1])],
            [("H", [0]), ("CX", [0, 1])],
            {1: 0},  # Wiring connects qubit 1 of circ1 to qubit 0 of circ2
            3,  # Total qubits in composed circuit
            {0: 0, 1: 2},  # Mapping for circ1
            {0: 2, 1: 1},  # Mapping for circ2
        ),
        # Test case 3: Empty circuits
        (
            [],  # circ1 operations
            [],  # circ2 operations
            None,  # No wiring
            0,  # Total qubits in composed circuit
            {},  # Mapping for circ1
            {},  # Mapping for circ2
        ),
        # Test case 4: Wiring connects all qubits
        (
            [("H", [0]), ("CX", [0, 1])],
            [("H", [0]), ("CX", [0, 1])],
            {0: 0, 1: 1},  # Wiring connects all qubits
            2,  # Total qubits in composed circuit
            {0: 0, 1: 1},  # Mapping for circ1
            {0: 0, 1: 1},  # Mapping for circ2
        ),
    ],
)
def test_compose_circuits(
    circ1_ops,
    circ2_ops,
    wiring,
    expected_num_qubits,
    expected_mapping1,
    expected_mapping2,
):
    """Parameterized test for compose_circuits."""
    # Create the first circuit
    circ1 = stim.Circuit()
    for op, targets in circ1_ops:
        circ1.append_operation(op, targets)

    # Create the second circuit
    circ2 = stim.Circuit()
    for op, targets in circ2_ops:
        circ2.append_operation(op, targets)

    # Compose the circuits
    composed, mapping1, mapping2 = compose_circuits(circ1, circ2, wiring)

    # Check the number of qubits in the composed circuit
    assert composed.num_qubits == expected_num_qubits

    # Check the mappings
    assert mapping1 == expected_mapping1
    assert mapping2 == expected_mapping2


def test_compose_circuits_explicit_num_qubits() -> None:
    """Test that `compose_circuits` keeps qubits that no gate of either circuit touches."""
    circ = stim.Circuit("H 0")

    # without widths, qubit 1 of each circuit does not exist
    _, mapping1, mapping2 = compose_circuits(circ, circ)
    assert len(set(mapping1.values()) | set(mapping2.values())) == 2

    # with widths, qubit 1 of each circuit is kept as an unconnected idle qubit
    _, mapping1, mapping2 = compose_circuits(circ, circ, None, 2, 2)
    assert sorted(mapping1) == [0, 1]
    assert sorted(mapping2) == [0, 1]
    assert len(set(mapping1.values()) | set(mapping2.values())) == 4

    # with widths and full wiring, the idle qubits are connected
    _, mapping1, mapping2 = compose_circuits(circ, circ, {0: 0, 1: 1}, 2, 2)
    assert mapping1 == mapping2 == {0: 0, 1: 1}

    with pytest.raises(ValueError, match=r"smaller than the number of qubits of the circuit"):
        compose_circuits(stim.Circuit("H 1"), circ, None, 1, 1)


def test_compose_circuits_qubit_order() -> None:
    """Test the documented qubit order: unconnected qubits of circ1, then of circ2, each ascending, then the wiring."""
    circ1 = stim.Circuit("I 0 1 2 3 4 5 6 7 8")
    circ2 = stim.Circuit("I 0 1 2 3 4 5")
    wiring = {4: 0, 3: 1, 2: 2, 1: 3, 0: 4}

    _, mapping1, mapping2 = compose_circuits(circ1, circ2, wiring)

    assert mapping1 == {5: 0, 6: 1, 7: 2, 8: 3, 4: 5, 3: 6, 2: 7, 1: 8, 0: 9}
    assert mapping2 == {5: 4, 0: 5, 1: 6, 2: 7, 3: 8, 4: 9}


@pytest.mark.parametrize(
    ("circuit", "count_swaps", "expected_count"),
    [
        (stim.Circuit(), False, 0),
        (stim.Circuit(), True, 0),
        (stim.Circuit("H 0"), False, 0),
        (stim.Circuit("H 0"), True, 0),
        (stim.Circuit("CX 0 1"), False, 1),
        (stim.Circuit("CX 0 1"), True, 1),
        (stim.Circuit("H 0\nCX 0 1\nCX 1 2"), False, 2),
        (stim.Circuit("H 0\nCX 0 1\nCX 1 2"), True, 2),
        (stim.Circuit("H 0\nCX 0 1\nCX 1 2\nH 2"), False, 2),
        (stim.Circuit("H 0\nCX 0 1\nCX 1 2\nH 2"), True, 2),
        (stim.Circuit("CX 0 1\nCX 1 2\nCX 2 3"), False, 3),
        (stim.Circuit("CX 0 1\nCX 1 2\nCX 2 3"), True, 3),
        (stim.Circuit("SWAP 0 1"), False, 0),
        (stim.Circuit("SWAP 0 1"), True, 1),
        (stim.Circuit("H 0\nSWAP 0 1\nH 2"), False, 0),
        (stim.Circuit("H 0\nSWAP 0 1\nH 2"), True, 1),
        (stim.Circuit("CX 0 1\nSWAP 1 2"), False, 1),
        (stim.Circuit("CX 0 1\nSWAP 1 2"), True, 2),
        (stim.Circuit("SWAP 0 1\nSWAP 1 2"), False, 0),
        (stim.Circuit("SWAP 0 1\nSWAP 1 2"), True, 2),
    ],
)
def test_num_two_qubit_gates(circuit: stim.Circuit, count_swaps: bool, expected_count: int) -> None:
    """Test the num_two_qubit_gates function."""
    assert num_two_qubit_gates(circuit, count_swaps=count_swaps) == expected_count


@pytest.mark.parametrize(
    ("circuit_ops", "expected_ops"),
    [
        ([], []),
        ([("H", [0])], []),
        ([("H", [0]), ("X", [1])], []),
        ([("CX", [0, 1])], [("CX", [0, 1])]),
        ([("H", [0]), ("CX", [0, 1]), ("X", [2])], [("CX", [0, 1])]),
        ([("CX", [0, 1]), ("H", [0]), ("CX", [1, 2])], [("CX", [0, 1]), ("CX", [1, 2])]),
        ([("SWAP", [0, 1])], [("SWAP", [0, 1])]),
        ([("H", [0]), ("SWAP", [0, 1]), ("X", [2])], [("SWAP", [0, 1])]),
    ],
)
def test_remove_single_qubit_gates(circuit_ops, expected_ops):
    """Parameterized test for remove_single_qubit_gates."""
    circ = stim.Circuit()
    for op, targets in circuit_ops:
        circ.append_operation(op, targets)

    result = remove_single_qubit_gates(circ)

    expected = stim.Circuit()
    for op, targets in expected_ops:
        expected.append_operation(op, targets)

    assert result == expected


@pytest.mark.parametrize(
    ("circuit_ops", "expected_ops"),
    [
        ([], []),
        ([("SWAP", [0, 1])], []),
        ([("H", [0]), ("SWAP", [0, 1])], [("H", [0])]),
        ([("CX", [0, 1]), ("SWAP", [1, 2])], [("CX", [0, 1])]),
        ([("SWAP", [0, 1]), ("CX", [0, 1]), ("SWAP", [1, 2])], [("CX", [0, 1])]),
        ([("H", [0]), ("CX", [0, 1])], [("H", [0]), ("CX", [0, 1])]),
        ([("SWAP", [0, 1]), ("SWAP", [1, 2]), ("SWAP", [2, 3])], []),
    ],
)
def test_remove_swap_gates(circuit_ops, expected_ops):
    """Parameterized test for remove_swap_gates."""
    circ = stim.Circuit()
    for op, targets in circuit_ops:
        circ.append_operation(op, targets)

    result = remove_swap_gates(circ)

    expected = stim.Circuit()
    for op, targets in expected_ops:
        expected.append_operation(op, targets)

    assert result == expected


STIM_HAS_TAGS = hasattr(stim.CircuitInstruction, "tag")
requires_stim_tags = pytest.mark.skipif(not STIM_HAS_TAGS, reason="Stim supports tags from version 1.15.")


@pytest.mark.parametrize(
    ("circuit", "expected"),
    [
        ("H 0\nCX 0 1", "H 2\nCX 2 3"),
        ("M !0 1", "M !2 3"),
        ("M(0.1) 0\nX_ERROR(0.01) 1\nDEPOLARIZE2(0.02) 0 1", "M(0.1) 2\nX_ERROR(0.01) 3\nDEPOLARIZE2(0.02) 2 3"),
        ("QUBIT_COORDS(1, 2) 0\nSHIFT_COORDS(1)\nTICK", "QUBIT_COORDS(1, 2) 2\nSHIFT_COORDS(1)\nTICK"),
        (
            "M 0\nDETECTOR(1) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]",
            "M 2\nDETECTOR(1) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        ),
        ("M 0\nCX rec[-1] 1 sweep[0] 0", "M 2\nCX rec[-1] 3 sweep[0] 2"),
        ("MPP X0*!Y1 Z0", "MPP X2*!Y3 Z2"),
        ("MPAD 0 1", "MPAD 0 1"),
        (
            "REPEAT 2 {\n    REPEAT 3 {\n        M !1\n    }\n    H 0\n}",
            "REPEAT 2 {\n    REPEAT 3 {\n        M !3\n    }\n    H 2\n}",
        ),
        pytest.param(
            "H[a] 0\nREPEAT[b] 2 {\n    M[c](0.1) !1\n}",
            "H[a] 2\nREPEAT[b] 2 {\n    M[c](0.1) !3\n}",
            marks=requires_stim_tags,
        ),
    ],
)
@pytest.mark.parametrize("qubit_mapping", [2, {0: 2, 1: 3}])
def test_relabel_qubits_changes_only_qubits(circuit: str, expected: str, qubit_mapping: dict[int, int] | int) -> None:
    """Test that relabel_qubits changes qubit indices and keeps every other part of each instruction."""
    assert relabel_qubits(stim.Circuit(circuit), qubit_mapping) == stim.Circuit(expected)


def test_relabel_qubits_dict_mapping() -> None:
    """Test that relabel_qubits applies a dictionary mapping to each qubit separately."""
    circuit = stim.Circuit("CX 0 1 1 2\nMPP X0*Z2\nM !2")
    expected = stim.Circuit("CX 5 0 0 3\nMPP X5*Z3\nM !3")
    assert relabel_qubits(circuit, {0: 5, 1: 0, 2: 3}) == expected


@pytest.mark.parametrize(
    ("circuit", "expected"),
    [
        ("X_ERROR(0.1) 0\nSWAP 0 1\nM !0\nDETECTOR(1) rec[-1]", "X_ERROR(0.1) 0\nM !0\nDETECTOR(1) rec[-1]"),
        ("M 0\nCX rec[-1] 1\nSWAP 0 1\nMPP X0*Z1", "M 0\nCX rec[-1] 1\nMPP X0*Z1"),
        pytest.param("H[a] 0\nSWAP 0 1\nCX[b] 0 1", "H[a] 0\nCX[b] 0 1", marks=requires_stim_tags),
    ],
)
def test_remove_swap_gates_keeps_other_instructions(circuit: str, expected: str) -> None:
    """Test that remove_swap_gates copies every other instruction unchanged."""
    assert remove_swap_gates(stim.Circuit(circuit)) == stim.Circuit(expected)


@pytest.mark.parametrize(
    ("circuit", "expected"),
    [
        ("DEPOLARIZE2(0.1) 0 1\nX_ERROR(0.1) 0\nMPP X0*Z1", "DEPOLARIZE2(0.1) 0 1\nMPP X0*Z1"),
        ("M 0\nCX rec[-1] 1\nH 1", "CX rec[-1] 1"),
        pytest.param("CX[a] 0 1\nH[b] 0", "CX[a] 0 1", marks=requires_stim_tags),
    ],
)
def test_remove_single_qubit_gates_keeps_other_instructions(circuit: str, expected: str) -> None:
    """Test that remove_single_qubit_gates copies every kept instruction unchanged."""
    assert remove_single_qubit_gates(stim.Circuit(circuit)) == stim.Circuit(expected)


@pytest.mark.parametrize(
    ("circuit_ops", "count_swaps", "expected_depth"),
    [
        ([], False, 0),
        ([], True, 0),
        ([("H", [0])], False, 0),
        ([("H", [0])], True, 0),
        ([("CX", [0, 1])], False, 1),
        ([("CX", [0, 1])], True, 1),
        ([("H", [0]), ("CX", [0, 1]), ("H", [2])], False, 1),
        ([("CX", [0, 1]), ("CX", [1, 2])], False, 2),
        ([("CX", [0, 1]), ("CX", [2, 3])], False, 1),
        ([("SWAP", [0, 1])], False, 0),
        ([("SWAP", [0, 1])], True, 1),
        ([("H", [0]), ("SWAP", [0, 1]), ("X", [2])], False, 0),
        ([("H", [0]), ("SWAP", [0, 1]), ("X", [2])], True, 1),
        ([("CX", [0, 1]), ("SWAP", [1, 2])], False, 1),
        ([("CX", [0, 1]), ("SWAP", [1, 2])], True, 2),
        ([("CX", [0, 1]), ("H", [0]), ("CX", [0, 2])], False, 2),
        ([("CX", [0, 1]), ("H", [2]), ("CX", [2, 3])], False, 1),
    ],
)
def test_two_qubit_gate_depth(circuit_ops, count_swaps, expected_depth):
    """Parameterized test for two_qubit_gate_depth."""
    circ = stim.Circuit()
    for op, targets in circuit_ops:
        circ.append_operation(op, targets)

    result = two_qubit_gate_depth(circ, count_swaps=count_swaps)

    assert result == expected_depth


def test_plain_measurements_count_as_measured() -> None:
    """M, MX, MY and MZ measure their qubits like the measure-and-reset instructions."""
    assert unmeasured_qubits(stim.Circuit("H 0\nCX 0 1\nM 1")) == [0]
    assert measured_qubits(stim.Circuit("M 0\nMX 1\nMY 2\nMZ 3")) == [0, 1, 2, 3]


@pytest.mark.parametrize("function", [measured_qubits, unmeasured_qubits])
def test_pauli_product_measurements_are_rejected(function: Callable[[stim.Circuit], list[int]]) -> None:
    """MPP measures a product of qubits, so it has no measured qubit."""
    with pytest.raises(ValueError, match="MPP"):
        function(stim.Circuit("MPP Z0*Z1"))


def test_alap_scheduling_keeps_measurement_order() -> None:
    """ALAP scheduling keeps the order of the measurement results."""
    circ = stim.Circuit("X 0\nM 0 1")
    for scheduled in (compact_stim_circuit(circ, "alap"), compose_compact_stim_circuits([circ], align="end")):
        assert scheduled.compile_sampler().sample(1)[0].tolist() == [True, False]


def test_collect_circuit_layers_keeps_gate_arguments_and_targets() -> None:
    """Noise channels, measurement flip probabilities and inverted targets survive the layering."""
    circ = stim.Circuit("X_ERROR(0.1) 0\nM(0.2) !1\nCX 0 1")
    layers = collect_circuit_layers(circ)
    assert sum(layers, stim.Circuit()) == circ


@pytest.mark.parametrize(
    "circ",
    [
        "R 0\nM 0\nDETECTOR rec[-1]",
        "MPP Z0*Z1",
        "MPP Z0",
        "MPAD 0 1",
        "X 0\nE(1) X0\nELSE_CORRELATED_ERROR(1) X1\nM 0 1",
        "REPEAT 2 {\n    H 0\n}",
    ],
)
def test_collect_circuit_layers_rejects_instructions_that_cannot_move(circ: str) -> None:
    """Moving an annotation, a Pauli product measurement or a REPEAT block to another layer would change it."""
    with pytest.raises(ValueError, match="does not support"):
        collect_circuit_layers(stim.Circuit(circ))


def test_qiskit_to_stim_circuit_keeps_idle_qubits() -> None:
    """The stim circuit spans all qubits of the Qiskit circuit, also the ones that no gate touches."""
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    assert qiskit_to_stim_circuit(qc).num_qubits == 4


def test_qiskit_to_stim_circuit_measurement_resets() -> None:
    """A Qiskit measurement becomes MR, so a second measurement of the same qubit gives 0."""
    qc = QuantumCircuit(1, 2)
    qc.x(0)
    qc.measure(0, 0)
    qc.measure(0, 1)
    assert qiskit_to_stim_circuit(qc).compile_sampler().sample(1)[0].tolist() == [True, False]


@pytest.mark.parametrize("t", [1, 2, 3])
def test_weight_3_stabilizers_need_no_flag(t: int) -> None:
    """A weight-3 stabilizer is measured without flags for every t."""
    flagged = _make_measurement_test(3, [0, 1, 2])
    measure_flagged(flagged.qc, flagged.stab, flagged.ancilla, flagged.measurement_bit, t)
    unflagged = _make_measurement_test(3, [0, 1, 2])
    measure_stab_unflagged(unflagged.qc, unflagged.stab, unflagged.ancilla, unflagged.measurement_bit)
    assert flagged.qc == unflagged.qc


@pytest.mark.parametrize("w", [11, 12])
def test_weight_11_and_12_stabilizers_raise_for_unsupported_t(w: int) -> None:
    """For t >= 4, the measurement of a weight-11 or weight-12 stabilizer is not implemented."""
    mt = _make_measurement_test(w, list(range(w)))
    with pytest.raises(NotImplementedError, match=f"w={w} and t=4"):
        measure_flagged(mt.qc, mt.stab, mt.ancilla, mt.measurement_bit, t=4)


@pytest.mark.parametrize(
    ("circ", "scheduling_method"),
    [
        ("X 0\nM 0\nM 1", "asap"),
        ("X 0\nM 0 1\nH 1", "alap"),
        ("X 0\nM 0\nH 1\nM 1", "asap"),
        ("X 0\nM 0\nMZZ 1 2", "asap"),
        ("X 1\nMZZ 0 1\nM 2", "asap"),
    ],
)
def test_scheduling_keeps_measurement_order_across_layers(circ: str, scheduling_method: str) -> None:
    """No measurement moves ahead of an earlier measurement, also when they end up in different layers."""
    original = stim.Circuit(circ)
    scheduled = compact_stim_circuit(original, scheduling_method)
    expected = original.compile_sampler(seed=1).sample(1)[0].tolist()
    assert scheduled.compile_sampler(seed=1).sample(1)[0].tolist() == expected


@pytest.mark.parametrize("circ", ["SPP X0*X1\nH 2", "SPP_DAG Z0*Y1 X2"])
def test_collect_circuit_layers_keeps_pauli_product_rotations(circ: str) -> None:
    """A Pauli product rotation stays one product, not one rotation per factor."""
    original = stim.Circuit(circ)
    assert sum(collect_circuit_layers(original), stim.Circuit()).to_tableau() == original.to_tableau()


def test_get_stim_qubit_values_skips_combiners() -> None:
    """The qubit values of a Pauli product measurement are its qubits, without the combiners."""
    assert get_stim_qubit_values(stim.Circuit("MPP X0*Z2")[0]) == [0, 2]


def test_get_stim_qubit_values_rejects_measurement_records() -> None:
    """A measurement record is no qubit, so it has no qubit value."""
    with pytest.raises(ValueError, match="not all qubits"):
        get_stim_qubit_values(stim.Circuit("M 0\nCX rec[-1] 1")[1])
