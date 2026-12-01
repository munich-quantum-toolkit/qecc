# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test noisy circuit construction."""

from __future__ import annotations

import pytest
import stim
from stim import Circuit, CircuitInstruction

from mqt.qecc.circuit_synthesis.noise import (
    CircuitLevelNoise,
    CircuitLevelNoiseIdlingParallel,
    CircuitLevelNoiseIdlingSequential,
    ComposedNoiseModel,
    NoiseModel,
)


@pytest.mark.parametrize(
    ("noise_free", "expected_noisy"),
    [
        (
            Circuit("RX 0\nR 1\n CX 0 1\n MR 0\n H 1\n MRX 1"),
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nR 1\nDEPOLARIZE1(0.04) 1\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nMR(0.03) 0\nH 1\nDEPOLARIZE1(0.02) 1\nMRX(0.03) 1\n"
            ),
        ),
        (Circuit(), Circuit()),
        (
            Circuit("R 0\nR 1\nCX 0 1\nM 0\nMX 1"),
            Circuit(
                "R 0\nDEPOLARIZE1(0.04) 0\nR 1\nDEPOLARIZE1(0.04) 1\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nM(0.03) 0\nMX(0.03) 1\n"
            ),
        ),
        (
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nR 1\nDEPOLARIZE1(0.04) 1\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nMR(0.03) 0\nH 1\nDEPOLARIZE1(0.02) 1\nMRX(0.03) 1\n"
            ),
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nDEPOLARIZE1(0.04) 0\nR 1\nDEPOLARIZE1(0.04) 1\nDEPOLARIZE1(0.04) 1\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nDEPOLARIZE2(0.01) 0 1\nMR(0.03) 0\nH 1\nDEPOLARIZE1(0.02) 1\nDEPOLARIZE1(0.02) 1\nMRX(0.03) 1\n"
            ),
        ),
    ],
)
def test_circuit_level_noise(noise_free, expected_noisy):
    """Test the circuit-level noise model."""
    noise_model = CircuitLevelNoise(p_tqg=0.01, p_sqg=0.02, p_meas=0.03, p_init=0.04)
    noisy = noise_model.apply(noise_free)

    # Check that the noisy circuit has the expected operations
    assert noisy == expected_noisy, f"Expected: {expected_noisy}, Got: {noisy}"


@pytest.mark.parametrize(
    ("noise_free", "expected_noisy"),
    [
        (
            Circuit("RX 0 1 2\nCX 0 1\nCX 1 2"),
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nRX 1\n\nDEPOLARIZE1(0.04) 1\nRX 2\n\nDEPOLARIZE1(0.04) 2\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nCX 1 2\nDEPOLARIZE2(0.01) 1 2\nDEPOLARIZE1(0.5) 0\n"
            ),
        ),
        (Circuit(), Circuit()),
        (
            Circuit("RX 0 1\nH 0\nH 0\nH 0\nCX 0 1"),
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nRX 1\nDEPOLARIZE1(0.04) 1\nH 0\nDEPOLARIZE1(0.02) 0\nH 0\nDEPOLARIZE1(0.02) 0\nH 0\nDEPOLARIZE1(0.02) 0\nCX 0 1\nDEPOLARIZE2(0.01) 0 1"
            ),
        ),
    ],
)
def test_circuit_level_noise_idling_parallel_alap(noise_free, expected_noisy):
    """Test the circuit-level noise model."""
    noise_model = CircuitLevelNoiseIdlingParallel(
        p_tqg=0.01, p_sqg=0.02, p_meas=0.03, p_init=0.04, p_idle=0.5, resets_alap=True
    )
    noisy = noise_model.apply(noise_free)

    # Check that the noisy circuit has the expected operations
    assert noisy == expected_noisy, f"Expected: {expected_noisy}, Got: {noisy}"


@pytest.mark.parametrize(
    ("noise_free", "expected_noisy"),
    [
        (
            Circuit("RX 0 1 2\nCX 0 1\nCX 1 2"),
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nRX 1\n\nDEPOLARIZE1(0.04) 1\nRX 2\nDEPOLARIZE1(0.04) 2\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nDEPOLARIZE1(0.5) 2\nCX 1 2\nDEPOLARIZE2(0.01) 1 2\nDEPOLARIZE1(0.5) 0\n"
            ),
        ),
        (Circuit(), Circuit()),
        (
            Circuit("RX 0 1\nH 0\nH 0\nH 0\nCX 0 1"),
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nRX 1\nDEPOLARIZE1(0.04) 1\nH 0\nDEPOLARIZE1(0.02) 0\nDEPOLARIZE1(0.5) 1\nH 0\nDEPOLARIZE1(0.02) 0\nDEPOLARIZE1(0.5) 1\nH 0\nDEPOLARIZE1(0.02) 0\nDEPOLARIZE1(0.5) 1\nCX 0 1\nDEPOLARIZE2(0.01) 0 1"
            ),
        ),
    ],
)
def test_circuit_level_noise_idling_parallel_asap(noise_free, expected_noisy):
    """Test the circuit-level noise model."""
    noise_model = CircuitLevelNoiseIdlingParallel(
        p_tqg=0.01, p_sqg=0.02, p_meas=0.03, p_init=0.04, p_idle=0.5, resets_alap=False
    )
    noisy = noise_model.apply(noise_free)

    # Check that the noisy circuit has the expected operations
    assert noisy == expected_noisy, f"Expected: {expected_noisy}, Got: {noisy}"


@pytest.mark.parametrize(
    ("noise_free", "expected_noisy"),
    [
        (
            Circuit("RX 0 1 2\nCX 0 1\nCX 1 2"),
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nRX 1\nDEPOLARIZE1(0.04) 1\nRX 2\nDEPOLARIZE1(0.04) 2\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nCX 1 2\nDEPOLARIZE2(0.01) 1 2\nDEPOLARIZE1(0.5) 0\n"
            ),
        ),
        (Circuit(), Circuit()),
        (
            Circuit("RX 0 1\nH 0\nH 0\nH 0\nCX 0 1"),
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nRX 1\nDEPOLARIZE1(0.04) 1\nH 0\nDEPOLARIZE1(0.02) 0\nH 0\nDEPOLARIZE1(0.02) 0\nH 0\nDEPOLARIZE1(0.02) 0\nCX 0 1\nDEPOLARIZE2(0.01) 0 1"
            ),
        ),
    ],
)
def test_circuit_level_noise_idling_sequential_alap(noise_free, expected_noisy):
    """Test the circuit-level noise model."""
    noise_model = CircuitLevelNoiseIdlingSequential(
        p_tqg=0.01, p_sqg=0.02, p_meas=0.03, p_init=0.04, p_idle=0.5, resets_alap=True
    )
    noisy = noise_model.apply(noise_free)

    # Check that the noisy circuit has the expected operations
    assert noisy == expected_noisy, f"Expected: {expected_noisy}, Got: {noisy}"


@pytest.mark.parametrize(
    ("noise_free", "expected_noisy"),
    [
        (
            Circuit("RX 0 1 2\nCX 0 1\nCX 1 2"),
            Circuit(
                "RX 0\nDEPOLARIZE1(0.04) 0\nRX 1\nDEPOLARIZE1(0.04) 1\nDEPOLARIZE1(0.5) 0\nRX 2\nDEPOLARIZE1(0.04) 2\nDEPOLARIZE1(0.5) 0 1\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nDEPOLARIZE1(0.5) 2\nCX 1 2\nDEPOLARIZE2(0.01) 1 2\nDEPOLARIZE1(0.5) 0\n"
            ),
        ),
        (Circuit(), Circuit()),
    ],
)
def test_circuit_level_noise_idling_sequential_asap(noise_free, expected_noisy):
    """Test the circuit-level noise model."""
    noise_model = CircuitLevelNoiseIdlingSequential(
        p_tqg=0.01, p_sqg=0.02, p_meas=0.03, p_init=0.04, p_idle=0.5, resets_alap=False
    )
    noisy = noise_model.apply(noise_free)

    # Check that the noisy circuit has the expected operations
    assert noisy == expected_noisy, f"Expected: {expected_noisy}, Got: {noisy}"


@pytest.mark.parametrize(
    ("noise_free", "ideal_qubits", "expected_noisy"),
    [
        (
            Circuit("RX 0 1 2\nCX 0 1\nCX 1 2"),
            {0},
            Circuit(
                "RX 0\nRX 1\nDEPOLARIZE1(0.04) 1\nRX 2\nDEPOLARIZE1(0.04) 2\nCX 0 1\nCX 1 2\nDEPOLARIZE2(0.01) 1 2\n"
            ),
        ),
        (Circuit(), {0, 1, 2}, Circuit()),
    ],
)
def test_ideal_qubits(noise_free, ideal_qubits, expected_noisy):
    """Test no noise on ideal qubits."""
    noise_model = CircuitLevelNoise(p_tqg=0.01, p_sqg=0.02, p_meas=0.03, p_init=0.04, ideal_qubits=ideal_qubits)
    noisy = noise_model.apply(noise_free)

    # Check that the noisy circuit has the expected operations
    assert noisy == expected_noisy, f"Expected: {expected_noisy}, Got: {noisy}"


class MockNoiseModel(NoiseModel):
    """Mock noise model for testing purposes."""

    def __init__(self, operation: str, probability: float):
        """Initialize the mock noise model."""
        self.operation = operation
        self.probability = probability

    def apply(self, circ: Circuit) -> Circuit:
        """Apply the mock noise model."""
        noisy_circ = circ.copy()
        for i in range(circ.num_qubits):
            noisy_circ.append_operation(self.operation, [i], self.probability)
        return noisy_circ


@pytest.mark.parametrize(
    ("circ_string", "noise_models", "expected_circ_string"),
    [
        # Test case 1: Single noise model
        (
            "H 0\nCX 0 1",
            [MockNoiseModel("DEPOLARIZE1", 0.01)],
            "H 0\nCX 0 1\nDEPOLARIZE1(0.01) 0 1",
        ),
        # Test case 2: Multiple noise models
        (
            "H 0\nCX 0 1",
            [
                MockNoiseModel("Z_ERROR", 0.01),
                MockNoiseModel("X_ERROR", 0.02),
            ],
            "H 0\nCX 0 1\nZ_ERROR(0.01) 0 1\nX_ERROR(0.02) 0 1",
        ),
        # Test case 3: No noise models
        (
            "H 0\nCX 0 1",
            [],
            "H 0\nCX 0 1",
        ),
    ],
)
def test_composed_noise_model(circ_string, noise_models, expected_circ_string):
    """Parameterized test for ComposedNoiseModel."""
    # Create the circuit from the string
    circ = Circuit(circ_string)

    # Create the composed noise model
    composed_model = ComposedNoiseModel(noise_models)

    # Apply the composed noise model
    noisy_circ = composed_model.apply(circ)

    # Convert the noisy circuit to a string
    actual_circ_string = str(noisy_circ)

    # Check that the resulting circuit matches the expected circuit
    assert actual_circ_string.strip() == expected_circ_string.strip()


def test_circuit_level_noise_on_plain_measurements() -> None:
    """M, MX and MY get the measurement noise like MR."""
    noisy = CircuitLevelNoise(p_tqg=0, p_sqg=0, p_meas=0.1, p_init=0).apply(Circuit("M 0\nMX 1\nMY 2"))
    assert noisy == Circuit("M(0.1) 0\nMX(0.1) 1\nMY(0.1) 2")


def test_circuit_level_noise_keeps_measurement_of_ideal_qubit() -> None:
    """A measurement on an ideal qubit keeps its flip probability."""
    noise = CircuitLevelNoise(p_tqg=0, p_sqg=0, p_meas=0.1, p_init=0, ideal_qubits={0})
    assert noise.apply(Circuit("M(0.2) 0")) == Circuit("M(0.2) 0")


@pytest.mark.parametrize("model", [CircuitLevelNoiseIdlingParallel, CircuitLevelNoiseIdlingSequential])
def test_idle_noise_skips_ideal_qubits(model: type[CircuitLevelNoiseIdlingParallel]) -> None:
    """Ideal qubits get no idle noise."""
    noise = model(p_tqg=0.01, p_sqg=0.02, p_meas=0.03, p_init=0.04, p_idle=0.05, ideal_qubits={2})
    noisy = noise.apply(Circuit("R 0 1 2\nCX 0 1\nCX 0 1"))
    for instr in noisy:
        if isinstance(instr, CircuitInstruction) and instr.name == "DEPOLARIZE1":
            assert 2 not in [target.value for target in instr.targets_copy()]


@pytest.mark.parametrize("model", [CircuitLevelNoiseIdlingParallel, CircuitLevelNoiseIdlingSequential])
def test_idle_noise_keeps_gate_arguments(model: type[CircuitLevelNoiseIdlingParallel]) -> None:
    """Noise channels and measurement flip probabilities of the input stay in the noisy circuit."""
    noise = model(p_tqg=0, p_sqg=0, p_meas=0, p_init=0, p_idle=0)
    noisy = noise.apply(Circuit("R 0\nX_ERROR(0.1) 0\nCX 0 1"))
    assert Circuit("X_ERROR(0.1) 0") == Circuit(str(noisy).split("\n")[2])


@pytest.mark.parametrize("resets_alap", [False, True])
def test_sequential_idle_noise_keeps_annotations(resets_alap: bool) -> None:
    """The sequential model keeps detectors and observables in place, so their record targets stay valid."""
    circ = Circuit("R 0 1\nCX 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    noise = CircuitLevelNoiseIdlingSequential(
        p_tqg=0.01, p_sqg=0.02, p_meas=0.03, p_init=0.04, p_idle=0.05, resets_alap=resets_alap
    )
    noisy = noise.apply(circ)
    assert [instr.name for instr in noisy][-2:] == ["DETECTOR", "OBSERVABLE_INCLUDE"]
    assert noisy.num_detectors == 1
    assert noisy.num_observables == 1
    noisy.detector_error_model()


def test_sequential_idle_noise_ignores_ticks() -> None:
    """The sequential model makes one time step per gate, so a TICK adds no time step and no idle noise."""
    noise = CircuitLevelNoiseIdlingSequential(p_tqg=0, p_sqg=0, p_meas=0, p_init=0, p_idle=0.05)
    assert noise.apply(Circuit("R 0 1\nTICK\nH 0\nTICK\nM 0 1")) == noise.apply(Circuit("R 0 1\nH 0\nM 0 1"))


def test_sequential_idle_noise_rejects_repeat_blocks() -> None:
    """The sequential model cannot split a REPEAT block into time steps."""
    noise = CircuitLevelNoiseIdlingSequential(p_tqg=0, p_sqg=0, p_meas=0, p_init=0, p_idle=0.05)
    with pytest.raises(ValueError, match="REPEAT"):
        noise.apply(Circuit("R 0\nREPEAT 2 {\n    H 0\n}"))


def test_parallel_idle_noise_rejects_annotations() -> None:
    """The parallel model moves instructions, so it rejects annotations with record targets."""
    noise = CircuitLevelNoiseIdlingParallel(p_tqg=0.01, p_sqg=0.02, p_meas=0.03, p_init=0.04, p_idle=0.05)
    with pytest.raises(ValueError, match="does not support DETECTOR"):
        noise.apply(Circuit("R 0\nM 0\nDETECTOR rec[-1]"))


def test_sequential_idle_noise_ignores_coordinate_annotations() -> None:
    """QUBIT_COORDS is metadata, so it is no time step and adds no idle noise."""
    noise = CircuitLevelNoiseIdlingSequential(p_tqg=0, p_sqg=0, p_meas=0, p_init=0, p_idle=0.05)
    with_coords = noise.apply(Circuit("R 0 1\nQUBIT_COORDS(2, 3) 0\nM 1"))
    without_coords = noise.apply(Circuit("R 0 1\nM 1"))
    assert Circuit("\n".join(line for line in str(with_coords).splitlines() if "QUBIT_COORDS" not in line)) == (
        without_coords
    )


@pytest.mark.skipif(not hasattr(stim.CircuitInstruction, "tag"), reason="Stim supports tags from version 1.15.")
@pytest.mark.parametrize(
    "model",
    [
        CircuitLevelNoise(p_tqg=0, p_sqg=0, p_meas=0, p_init=0),
        CircuitLevelNoiseIdlingParallel(p_tqg=0, p_sqg=0, p_meas=0, p_init=0, p_idle=0),
        CircuitLevelNoiseIdlingSequential(p_tqg=0, p_sqg=0, p_meas=0, p_init=0, p_idle=0),
    ],
)
def test_noise_models_keep_tags(model: NoiseModel) -> None:
    """Gates, resets and measurements keep their tags."""
    noisy = model.apply(Circuit("R[init] 0 1\nH[gate] 0\nCX[pair] 0 1\nM[readout] 0 1"))
    tags = {instr.name: instr.tag for instr in noisy if isinstance(instr, CircuitInstruction) and instr.tag}
    assert tags == {"R": "init", "H": "gate", "CX": "pair", "M": "readout"}


@pytest.mark.parametrize(
    ("circ", "product"), [("R 0 1\nMPP Z0\nM 1", "MPP Z0"), ("R 0 1 2\nMPP Z0*Z1\nM 2", "MPP Z0*Z1")]
)
def test_sequential_idle_noise_counts_pauli_product_measurements(circ: str, product: str) -> None:
    """A Pauli product measurement takes a time step, so the other qubits idle during it."""
    noise = CircuitLevelNoiseIdlingSequential(p_tqg=0, p_sqg=0, p_meas=0, p_init=0, p_idle=0.05)
    lines = str(noise.apply(Circuit(circ))).splitlines()
    assert product in lines
    idle_qubit = Circuit(circ).num_qubits - 1
    assert lines[lines.index(product) + 1] == f"DEPOLARIZE1(0.05) {idle_qubit}"
