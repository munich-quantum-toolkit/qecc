# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test the simulation of fault-tolerant state preparation circuits."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import stim
from qiskit import QuantumCircuit

from mqt.qecc import CSSCode
from mqt.qecc.circuit_synthesis import (
    LutDecoder,
    SteaneNDFTStatePrepSimulator,
    VerificationNDFTStatePrepSimulator,
    gate_optimal_verification_circuit,
    heuristic_prep_circuit,
    naive_verification_circuit,
)
from mqt.qecc.circuit_synthesis.noise import CircuitLevelNoiseIdlingParallel

# Number of shots for the tests that compare a logical error rate with a bound. Each rate is at least 4 times
# below or above its bound, so 20,000 shots give a false failure with probability below 1e-8 per comparison.
NUM_SHOTS = 20_000


def make_uniform_error_model(p: float) -> CircuitLevelNoiseIdlingParallel:
    """Create a uniform error model."""
    return CircuitLevelNoiseIdlingParallel(p_tqg=p, p_sqg=p, p_idle=p * 0.01, p_meas=2 / 3 * p, p_init=p)


@pytest.fixture
def steane_code() -> CSSCode:
    """Return the Steane code."""
    return CSSCode.from_code_name("steane")


@pytest.fixture
def non_ft_steane_zero(steane_code: CSSCode) -> QuantumCircuit:
    """Return a non fault-tolerant Steane code state preparation circuit."""
    return heuristic_prep_circuit(steane_code).circ.to_qiskit_circuit()


@pytest.fixture
def non_ft_steane_plus(steane_code: CSSCode) -> QuantumCircuit:
    """Return a non fault-tolerant Steane code state preparation circuit."""
    return heuristic_prep_circuit(steane_code, state="all_plus").circ.to_qiskit_circuit()


@pytest.fixture
def ft_steane_zero(steane_code: CSSCode) -> QuantumCircuit:
    """Return a fault-tolerant Steane code state preparation circuit."""
    circ = heuristic_prep_circuit(steane_code)
    return gate_optimal_verification_circuit(circ, max_timeout=2)


@pytest.fixture
def ft_steane_zero_naive(steane_code: CSSCode) -> QuantumCircuit:
    """Return a fault-tolerant Steane code state preparation circuit measuring all stabilizers."""
    circ = heuristic_prep_circuit(steane_code)
    return naive_verification_circuit(circ, flag_first_layer=True)


@pytest.fixture
def ft_steane_plus(steane_code: CSSCode) -> QuantumCircuit:
    """Return a fault-tolerant Steane code state preparation circuit."""
    circ = heuristic_prep_circuit(steane_code, state="all_plus")
    return gate_optimal_verification_circuit(circ, max_timeout=2)


@pytest.mark.parametrize("init_luts", [True, False])
@pytest.mark.parametrize("row_order", [[0, 1, 2], [1, 2, 0]])
def test_lut_self_dual_code_decodes_both_types(steane_code: CSSCode, init_luts: bool, row_order: list[int]) -> None:
    """The LUT decoder corrects single-qubit errors of a self-dual code, also when Hz lists the rows of Hx in another order."""
    code = CSSCode(steane_code.Hx, steane_code.Hx[row_order], 3)
    lut = LutDecoder(code, init_luts=init_luts)
    for qubit in range(code.n):
        error = np.zeros(code.n, dtype=np.int8)
        error[qubit] = 1
        x_syndrome = ((code.Hx @ error) % 2).astype(np.int8)
        z_syndrome = ((code.Hz @ error) % 2).astype(np.int8)
        np.testing.assert_array_equal((code.Hx @ lut.decode_z(x_syndrome)) % 2, x_syndrome)
        np.testing.assert_array_equal((code.Hz @ lut.decode_x(z_syndrome)) % 2, z_syndrome)


@pytest.fixture
def steane_lut(steane_code: CSSCode) -> LutDecoder:
    """Return a LutDecoder for the Steane code."""
    return LutDecoder(steane_code, init_luts=True)


def test_lut(steane_code: CSSCode) -> None:
    """Test the LutDecoder class."""
    assert steane_code.Hx is not None, "Steane code does not have X stabilizers."
    assert steane_code.Hz is not None, "Steane code does not have Z stabilizers."

    lut = LutDecoder(steane_code, init_luts=False)

    assert len(lut.x_lut) == 0
    assert len(lut.z_lut) == 0

    lut.generate_x_lut()
    lut.generate_z_lut()

    assert len(lut.x_lut) != 0
    assert lut.x_lut is lut.z_lut  # Code is self dual so luts should be the same

    error_1 = np.zeros(steane_code.n, dtype=np.int8)
    error_1[0] = 1

    error_w1 = (steane_code.Hx[0] + error_1) % 2
    syndrome_1 = steane_code.get_x_syndrome(error_w1)
    estimate_1 = lut.decode_x(syndrome_1.astype(np.int8))
    assert steane_code.stabilizer_eq_x_error(estimate_1, error_1)
    assert steane_code.stabilizer_eq_z_error(estimate_1, error_1)

    error_2 = np.zeros(steane_code.n, dtype=np.int8)
    error_2[0] = 1
    error_2[1] = 1
    error_w2 = (steane_code.Hx[0] + error_2) % 2
    syndrome_2 = steane_code.get_x_syndrome(error_w2)
    estimate_2 = lut.decode_x(syndrome_2.astype(np.int8))

    # Weight 2 error should have be estimated to be weight 1
    assert not steane_code.stabilizer_eq_x_error(estimate_2, error_2)
    assert np.sum(estimate_2) == 1

    error_3 = np.ones((steane_code.n), dtype=np.int8)
    error_w3 = (steane_code.Hx[0] + error_3) % 2
    syndrome_3 = steane_code.get_x_syndrome(error_w3)
    estimate_3 = lut.decode_x(syndrome_3.astype(np.int8))
    # Weight 3 error should have be estimated to be weight 0
    assert not steane_code.stabilizer_eq_x_error(estimate_3, error_3)
    assert steane_code.stabilizer_eq_x_error(estimate_3, np.zeros(steane_code.n, dtype=np.int8))
    assert np.sum(estimate_3) == 0


@pytest.mark.parametrize("print_progress", [False, True])
def test_lut_chunked_parallel(print_progress: bool) -> None:
    """Test that the multi-chunk (parallel) LUT generation agrees with the single-chunk one."""
    checks = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)

    serial_lut = LutDecoder._generate_lut(checks, print_progress=print_progress)  # ruff: ignore[private-member-access]
    parallel_lut = LutDecoder._generate_lut(  # ruff: ignore[private-member-access]
        checks, chunk_size=1, num_workers=2, print_progress=print_progress
    )

    assert set(parallel_lut) == set(serial_lut)
    assert len(parallel_lut) == 2 ** checks.shape[0]  # all syndromes are covered
    for syndrome, state in parallel_lut.items():
        assert ((checks @ state) % 2).astype(np.int8).tobytes() == syndrome
        assert np.sum(state) == np.sum(serial_lut[syndrome])  # same (minimal) error weight


def test_ideal_sim(steane_code: CSSCode, non_ft_steane_zero: QuantumCircuit) -> None:
    """Test the simulation of a non fault-tolerant state preparation circuit for the Steane |0>."""
    noise = make_uniform_error_model(0)
    simulator = VerificationNDFTStatePrepSimulator(non_ft_steane_zero, steane_code)
    p_l, _, _, _ = simulator.logical_error_rate(noise, shots=100, shots_per_batch=10, at_least_min_errors=False)

    assert np.isclose(p_l, 0.0)

    # steane code prep is already FT2 due to error degeneracy.
    _p_l_correction, _, _, _ = simulator.secondary_logical_error_rate(
        noise, 0, shots=100, shots_per_batch=10, at_least_min_errors=False
    )

    assert np.isclose(p_l, 0.0)


def test_non_ft_sim_zero(steane_code: CSSCode, non_ft_steane_zero: QuantumCircuit) -> None:
    """Test the simulation of a non fault-tolerant state preparation circuit for the Steane |0>."""
    tol = 5e-4
    p = 1e-3
    noise = make_uniform_error_model(p)
    lower = 1e-4
    simulator = VerificationNDFTStatePrepSimulator(non_ft_steane_zero, steane_code)
    p_l, _, _, _ = simulator.logical_error_rate(noise, shots=NUM_SHOTS, min_errors=10)

    assert p_l - tol > lower

    # steane code prep is already FT2 due to error degeneracy.
    p_l_correction, _, _, _ = simulator.secondary_logical_error_rate(
        noise, p, shots=NUM_SHOTS, at_least_min_errors=False
    )

    assert p_l_correction - tol < lower


@pytest.mark.skipif(os.getenv("CI") is not None and sys.platform == "win32", reason="Too slow for CI on Windows")
def test_ft_sim_zero(steane_code: CSSCode, ft_steane_zero: QuantumCircuit) -> None:
    """Test the simulation of a fault-tolerant state preparation circuit for the Steane |0>."""
    tol = 5e-4
    p = 1e-3
    noise = make_uniform_error_model(p)
    lower = 1e-4
    simulator = VerificationNDFTStatePrepSimulator(ft_steane_zero, steane_code)
    p_l, _, _, _ = simulator.logical_error_rate(noise, shots=NUM_SHOTS, at_least_min_errors=False)

    assert p_l - tol < lower

    p_l_correction, _, _, _ = simulator.secondary_logical_error_rate(
        noise, p, shots=NUM_SHOTS, at_least_min_errors=False
    )

    assert p_l_correction - tol < lower


def test_non_ft_sim_plus(steane_code: CSSCode, non_ft_steane_plus: QuantumCircuit, steane_lut: LutDecoder) -> None:
    """Test the simulation of a non fault-tolerant state preparation circuit for the Steane |0>."""
    tol = 5e-4
    p = 1e-3
    noise = make_uniform_error_model(p)
    lower = 1e-4
    simulator = VerificationNDFTStatePrepSimulator(
        non_ft_steane_plus, steane_code, zero_state=False, decoder=steane_lut
    )
    p_l, _, _, _ = simulator.logical_error_rate(noise, shots=NUM_SHOTS, min_errors=10)

    assert p_l - tol > lower

    p_l_correction, _, _, _ = simulator.secondary_logical_error_rate(
        noise, p, shots=NUM_SHOTS, at_least_min_errors=False
    )

    assert p_l_correction - tol < lower


@pytest.mark.skipif(os.getenv("CI") is not None and sys.platform == "win32", reason="Too slow for CI on Windows")
def test_ft_sim_plus(steane_code: CSSCode, ft_steane_plus: QuantumCircuit, steane_lut: LutDecoder) -> None:
    """Test the simulation of a fault-tolerant state preparation circuit for the Steane |0>."""
    tol = 5e-4
    p = 1e-3
    noise = make_uniform_error_model(p)
    lower = 1e-4

    simulator = VerificationNDFTStatePrepSimulator(ft_steane_plus, steane_code, zero_state=False, decoder=steane_lut)

    p_l, _, _, _ = simulator.logical_error_rate(noise, shots=NUM_SHOTS, at_least_min_errors=False)

    assert p_l - tol < lower

    p_l_correction, _, _, _ = simulator.secondary_logical_error_rate(
        noise, p, shots=NUM_SHOTS, at_least_min_errors=False
    )

    assert p_l_correction - tol < lower


def test_naive_verification_circuit_with_flags(
    steane_code: CSSCode, ft_steane_zero_naive: QuantumCircuit, steane_lut: LutDecoder
) -> None:
    """Test that naive verification is correct."""
    tol = 5e-4

    p = 1e-3
    noise = make_uniform_error_model(p)
    lower = 1e-4
    simulator = VerificationNDFTStatePrepSimulator(
        ft_steane_zero_naive, steane_code, zero_state=True, decoder=steane_lut
    )

    p_l, _, _, _ = simulator.logical_error_rate(noise, shots=NUM_SHOTS, at_least_min_errors=False)

    assert p_l - tol < lower

    p_l_correction, _, _, _ = simulator.secondary_logical_error_rate(
        noise, p, shots=NUM_SHOTS, at_least_min_errors=False
    )

    assert p_l_correction - tol < lower


def test_steane_type_ftsp_trivial(steane_code: CSSCode, non_ft_steane_zero: QuantumCircuit) -> None:
    """Test state preparation using Steane-type verification.

    This is overkill for the Steane code but this is just for testing purposes.
    """
    tol = 5e-3
    p = 1e-2
    noise = make_uniform_error_model(p)
    lower = 1e-2
    simulator = SteaneNDFTStatePrepSimulator(
        non_ft_steane_zero,
        non_ft_steane_zero,
        steane_code,
        non_ft_steane_zero,
        non_ft_steane_zero,
        zero_state=True,
    )

    p_l, _, _, _ = simulator.logical_error_rate(noise, shots=NUM_SHOTS, at_least_min_errors=False)
    assert p_l - tol < lower

    p_l_correction, _, _, _ = simulator.secondary_logical_error_rate(
        noise, p, shots=NUM_SHOTS, at_least_min_errors=False
    )

    assert p_l_correction - tol < lower


def test_steane_type_ftsp_one_ancilla(steane_code: CSSCode, non_ft_steane_zero: QuantumCircuit) -> None:
    """Test state preparation using Steane-type verification.

    This is overkill for the Steane code but this is just for testing purposes.
    """
    tol = 5e-3
    p = 1e-2
    noise = make_uniform_error_model(p)
    lower = 1e-2
    simulator = SteaneNDFTStatePrepSimulator(
        non_ft_steane_zero,
        non_ft_steane_zero,
        steane_code,
        zero_state=True,
    )

    p_l, _, _, _ = simulator.logical_error_rate(noise, shots=NUM_SHOTS, at_least_min_errors=False)
    assert p_l - tol < lower

    p_l_correction, _, _, _ = simulator.secondary_logical_error_rate(
        noise, p, shots=NUM_SHOTS, at_least_min_errors=False
    )

    assert p_l_correction - tol < lower


def _steane_zero_with_flipped_pair(steane_code: CSSCode) -> stim.Circuit:
    """A Steane zero-state preparation plus two extra qubits that are always measured as 1."""
    circ = heuristic_prep_circuit(steane_code).circ.to_stim_circuit()
    circ.append("X", [7, 8])
    circ.append("M", [7, 8])
    return circ


def test_verification_simulator_accepts_on_detector_parity(steane_code: CSSCode) -> None:
    """With detectors, a shot is accepted if every detector parity is 0, even if single measurements are 1."""
    with_detector = _steane_zero_with_flipped_pair(steane_code)
    with_detector.append("DETECTOR", [stim.target_rec(-1), stim.target_rec(-2)])
    simulator = VerificationNDFTStatePrepSimulator(with_detector, steane_code)
    _, accepted, errors, _ = simulator.logical_error_rate(
        make_uniform_error_model(0.0), shots=100, shots_per_batch=100, at_least_min_errors=False
    )
    assert accepted == 1.0  # ruff: ignore[float-equality-comparison]  (no noise: every parity is 0)
    assert errors == 0

    without_detector = _steane_zero_with_flipped_pair(steane_code)
    simulator = VerificationNDFTStatePrepSimulator(without_detector, steane_code)
    _, accepted, _, _ = simulator.logical_error_rate(
        make_uniform_error_model(0.0), shots=100, shots_per_batch=100, at_least_min_errors=False
    )
    assert accepted == 0.0  # ruff: ignore[float-equality-comparison]  (every shot measures a 1)


def test_batched_statistics_report_the_sampled_shots(steane_code: CSSCode, non_ft_steane_zero: QuantumCircuit) -> None:
    """Without at_least_min_errors, 3 batches of 100 shots are 300 shots."""
    simulator = VerificationNDFTStatePrepSimulator(non_ft_steane_zero, steane_code)
    batches: list[int] = []

    def sample(_sampler: object, batch: int) -> tuple[int, int]:
        batches.append(batch)
        return 0, 0

    _, _, _, num_shots = simulator._batched_logical_error_rate(  # ruff:ignore[private-member-access]
        None,  # ty: ignore[invalid-argument-type]
        sample,
        shots=300,
        shots_per_batch=100,
        at_least_min_errors=False,
    )
    assert batches == [100, 100, 100]
    assert num_shots == 300


def test_batched_statistics_are_pooled(steane_code: CSSCode, non_ft_steane_zero: QuantumCircuit) -> None:
    """The logical error rate is the number of logical errors over all accepted shots of all batches."""
    simulator = VerificationNDFTStatePrepSimulator(non_ft_steane_zero, steane_code)
    # Batch 1: 1 accepted shot with a logical error. Batch 2: all shots discarded.
    results = iter([(1, 99), (0, 100)])
    p_l, r_a, num_errors, _ = simulator._batched_logical_error_rate(  # ruff:ignore[private-member-access]
        None,  # ty: ignore[invalid-argument-type]
        lambda _sampler, _batch: next(results),
        shots=200,
        shots_per_batch=100,
        at_least_min_errors=False,
    )
    assert num_errors == 1
    assert r_a == pytest.approx(1 / 200)
    assert p_l == pytest.approx(1.0 / steane_code.k)


def test_max_shots_stops_simulation_without_errors(steane_code: CSSCode, non_ft_steane_zero: QuantumCircuit) -> None:
    """Without noise, no logical error occurs, so the simulation stops at max_shots."""
    simulator = VerificationNDFTStatePrepSimulator(non_ft_steane_zero, steane_code)
    p_l, r_a, num_errors, num_shots = simulator.logical_error_rate(
        make_uniform_error_model(0), shots=100, shots_per_batch=100, max_shots=1_000
    )
    assert (p_l, r_a, num_errors, num_shots) == (0.0, 1.0, 0, 1_000)


@pytest.mark.parametrize("max_shots", [0, -1])
def test_max_shots_must_be_positive(steane_code: CSSCode, non_ft_steane_zero: QuantumCircuit, max_shots: int) -> None:
    """A shot limit below 1 allows no batch, so the simulator rejects it."""
    simulator = VerificationNDFTStatePrepSimulator(non_ft_steane_zero, steane_code)
    with pytest.raises(ValueError, match="max_shots must be at least 1"):
        simulator.logical_error_rate(make_uniform_error_model(0), shots=100, max_shots=max_shots)


def test_secondary_gadget_depolarizes_only_its_ancillary_state(
    steane_code: CSSCode, non_ft_steane_zero: QuantumCircuit
) -> None:
    """The depolarizing noise of strength p acts only on the qubits of the gadget."""
    simulator = VerificationNDFTStatePrepSimulator(non_ft_steane_zero, steane_code)
    num_circuit_qubits = simulator.circ.num_qubits
    gadget = simulator._build_noisy_gadget(make_uniform_error_model(0), 0.1)  # ruff:ignore[private-member-access]
    targets = [
        target.value
        for instruction in gadget
        if isinstance(instruction, stim.CircuitInstruction)
        and instruction.name == "DEPOLARIZE1"
        and instruction.gate_args_copy() == [0.1]
        for target in instruction.targets_copy()
    ]
    assert sorted(targets) == list(range(num_circuit_qubits, num_circuit_qubits + steane_code.n))


def test_simulator_rejects_circuit_without_every_data_qubit() -> None:
    """A circuit with fewer unmeasured qubits than the code cannot prepare the code state."""
    code = CSSCode(np.array([[1, 1, 0, 0]], dtype=np.int8), np.array([[1, 1, 0, 0], [0, 0, 0, 1]], dtype=np.int8), 1)
    with pytest.raises(ValueError, match="2 unmeasured qubits, but the code has 4 qubits"):
        VerificationNDFTStatePrepSimulator(stim.Circuit("H 0\nCX 0 1"), code)


def test_idle_last_data_qubits() -> None:
    """Data qubits that no gate acts on stay in the simulation."""
    code = CSSCode(np.array([[1, 1, 0, 0]], dtype=np.int8), np.array([[1, 1, 0, 0], [0, 0, 0, 1]], dtype=np.int8), 1)
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    simulator = VerificationNDFTStatePrepSimulator(qc, code, zero_state=True)
    p_l, r_a, _, _ = simulator.logical_error_rate(make_uniform_error_model(0), shots=100, at_least_min_errors=False)
    assert p_l == pytest.approx(0.0)
    assert r_a == pytest.approx(1.0)


def test_lut_covers_every_syndrome_of_dependent_checks() -> None:
    """With dependent check rows, the table has 2**rank entries and also errors of weight n."""
    checks = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int8)
    lut = LutDecoder._generate_lut(checks)  # ruff:ignore[private-member-access]
    assert len(lut) == 4
    assert np.array_equal(lut[np.array([1, 1, 0], dtype=np.int8).tobytes()], [1, 1])
