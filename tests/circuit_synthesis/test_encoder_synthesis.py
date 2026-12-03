# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test synthesis of encoding circuit synthesis."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
import stim

from mqt.qecc.circuit_synthesis import (
    depth_optimal_encoding_circuit,
    depth_optimal_encoding_circuit_non_css,
    gate_optimal_encoding_circuit,
    gottesman_encoding_circuit,
)
from mqt.qecc.circuit_synthesis.circuit_utils import num_two_qubit_gates
from mqt.qecc.circuit_synthesis.circuits import CliffordIsometry, CNOTCircuit
from mqt.qecc.circuit_synthesis.cnot import GreedyCNOTGenerator
from mqt.qecc.circuit_synthesis.encoding import (
    encoder_from_stabilizers_and_logicals,
    resynthesize_stim_circuit,
    synthesize_encoding_circuit,
)
from mqt.qecc.circuit_synthesis.exact import search
from mqt.qecc.circuit_synthesis.synthesis import SynthesisConfig
from mqt.qecc.codes import (
    CSSCode,
    RotatedSurfaceCode,
    SquareOctagonColorCode,
    StabilizerCode,
    construct_quantum_hamming_code,
)
from mqt.qecc.codes.core.pauli import CheckMatrix, Pauli, StabilizerTableau

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal


@pytest.fixture
def steane_code() -> CSSCode:
    """Return the Steane code."""
    return CSSCode.from_code_name("Steane")


@pytest.fixture
def surface_3() -> CSSCode:
    """Return the surface code."""
    return RotatedSurfaceCode(3)


@pytest.fixture
def tetrahedral() -> CSSCode:
    """Return the tetrahedral code."""
    return CSSCode.from_code_name("tetrahedral")


@pytest.fixture
def hamming() -> CSSCode:
    """Return the Hamming code."""
    return construct_quantum_hamming_code(4)


@pytest.fixture
def shor() -> CSSCode:
    """Return the Shor code."""
    return CSSCode.from_code_name("Shor")


@pytest.fixture
def css_4_2_2_code() -> CSSCode:
    """Return the 4,2,2  code."""
    return CSSCode(np.array([[1] * 4]), np.array([[1] * 4]), 2)


@pytest.fixture
def css_6_2_2_code() -> CSSCode:
    """Return the 4,2,2  code."""
    return CSSCode(
        np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]]), np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]]), 2
    )


@pytest.fixture
def non_css_5_qubit() -> StabilizerCode:
    """Return the 5-qubit code."""
    stabs = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    x_logicals = ["XXXXX"]
    z_logicals = ["ZZZZZ"]
    return StabilizerCode(stabs, x_logicals=x_logicals, z_logicals=z_logicals)


@pytest.fixture
def non_css_8_qubit() -> StabilizerCode:  # from https://arxiv.org/abs/quant-ph/9705052
    """Return a non-CSS 8-qubit code."""
    stabs = ["XXXXXXXX", "ZZZZZZZZ", "IXIXYZYZ", "IXZYIXZY", "IYXZXZIY"]
    x_logicals = ["XXIIIZIZ", "XIXZIIZI", "XIIZXZII"]
    z_logicals = ["IZIZIZIZ", "IIZZIIZZ", "IIIIZZZZ"]
    return StabilizerCode(stabs, x_logicals=x_logicals, z_logicals=z_logicals)


@pytest.fixture
def clifford_synthesis_config() -> SynthesisConfig:
    """Fixture to create a Clifford synthesis configuration."""
    return SynthesisConfig(
        optimization_criterion="gates",
        rollout=0,
        num_rollout_candidates=10,
        enable_early_termination=False,
    )


@pytest.mark.parametrize(
    "code_fixture", ["steane_code", "css_4_2_2_code", "css_6_2_2_code", "tetrahedral", "surface_3", "hamming", "shor"]
)
@pytest.mark.parametrize("optimization_criterion", ["gates", "depth"])
@pytest.mark.parametrize("enable_early_termination", [True, False])
def test_css_encoding_consistent(
    code_fixture: str, optimization_criterion: str, enable_early_termination: bool, request: pytest.FixtureRequest
) -> None:
    """Check that heuristic_encoding_circuit returns a valid circuit with the correct stabilizers."""
    code = request.getfixturevalue(code_fixture)

    config = SynthesisConfig(
        optimization_criterion=optimization_criterion,
        rollout=0,
        num_rollout_candidates=10,
        enable_early_termination=enable_early_termination,
    )

    encoder = synthesize_encoding_circuit(code, config=config)
    encoder.get_uninitialized()
    assert encoder.num_qubits() == code.n

    assert isinstance(encoder, CNOTCircuit)

    assert encoder.get_code().is_equivalent(code)


@pytest.mark.parametrize(
    ("hx", "hz"),
    [
        ([[1, 0, 0]], [[0, 1, 0]]),
        ([[1, 1, 0, 0]], [[1, 1, 0, 0]]),
        ([[1, 1, 1, 1, 0]], [[1, 1, 0, 0, 0], [0, 1, 1, 0, 0]]),
        ([[1, 1, 0, 0, 0], [0, 1, 1, 0, 0]], [[1, 1, 1, 1, 0]]),
    ],
)
@pytest.mark.parametrize("use_cnots_if_css", [True, False])
def test_css_encoding_spans_all_qubits(hx: list[list[int]], hz: list[list[int]], use_cnots_if_css: bool) -> None:
    """Check that `synthesize_encoding_circuit` returns an isometry spanning all `n` qubits.

    A qubit outside the support of every check of a CSS code is still an input of the encoder.
    The CNOT path used to drop such a qubit, which cost the encoder a logical qubit and a qubit
    of width (see https://github.com/munich-quantum-toolkit/qecc/issues/893).

    The CNOT path hands `cnot_encoding_circuit` the smaller of the two check matrices. The last
    two codes are each other's X and Z parts, so they cover both the X and the Z branch.
    """
    code = CSSCode(np.array(hx, dtype=np.int8), np.array(hz, dtype=np.int8))
    encoder = synthesize_encoding_circuit(code, use_cnots_if_css=use_cnots_if_css)

    assert encoder.num_qubits() == code.n
    assert encoder.num_inputs() == code.k

    circuit_code = encoder.get_code()
    assert circuit_code.n == code.n
    assert circuit_code.k == code.k
    assert circuit_code.is_equivalent(code)


@pytest.mark.parametrize(
    "generators",
    [
        ["XXI", "XXI"],
        ["IIX", "IXI", "IXX"],
        ["-IIX", "IXI", "-IXX"],
        ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ", "ZZXIX"],
        ["XXXX", "ZZZZ", "YYYY"],
    ],
)
def test_encoding_dependent_generators(generators: list[str]) -> None:
    """Check that the general path of `synthesize_encoding_circuit` accepts dependent generators.

    A code may list a generator that is a product of the others. The general path pairs every
    generator with a destabilizer, which does not exist for a dependent generator.
    """
    code = StabilizerCode(generators)
    encoder = synthesize_encoding_circuit(code, use_cnots_if_css=False)

    assert encoder.num_qubits() == code.n
    assert encoder.num_inputs() == code.k
    assert encoder.get_code().equal_stabilizer_group(code)


@pytest.mark.parametrize("use_cnots_if_css", [True, False])
def test_css_encoding_dependent_checks(use_cnots_if_css: bool) -> None:
    """Check that both paths of `synthesize_encoding_circuit` accept a CSS code with dependent checks."""
    hx = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]], dtype=np.int8)
    hz = np.array([[1, 1, 1, 1], [1, 1, 1, 1]], dtype=np.int8)
    code = CSSCode(hx, hz)
    encoder = synthesize_encoding_circuit(code, use_cnots_if_css=use_cnots_if_css)

    assert encoder.num_qubits() == code.n
    assert encoder.num_inputs() == code.k
    assert encoder.get_code().is_equivalent(code)


def test_css_encoding_zero_check() -> None:
    """Check that a zero row in front of the check matrices does not remove the other checks from the encoder."""
    steane = CSSCode.from_code_name("steane")
    zero = np.zeros((1, steane.n), dtype=np.int8)
    code = CSSCode(np.vstack((zero, steane.Hx)), np.vstack((zero, steane.Hz)), distance=3)
    encoder = synthesize_encoding_circuit(code)

    assert encoder.num_inputs() == code.k
    assert encoder.get_code().equal_stabilizer_group(code)


@pytest.mark.parametrize("synthesize", [gate_optimal_encoding_circuit, depth_optimal_encoding_circuit])
def test_optimal_css_encoding_dependent_checks(synthesize: Callable[..., CNOTCircuit | None]) -> None:
    """Check that the exact CSS encoders give a circuit for the code when the checks are dependent."""
    hx = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    hz = np.array([[1, 1, 1, 1], [1, 1, 1, 1]], dtype=np.int8)
    code = CSSCode(hx, hz)
    encoder = synthesize(code, 0, 8, max_timeout=30)

    assert encoder is not None
    assert encoder.num_inputs() == code.k == 1
    assert encoder.get_code().is_equivalent(code)


def test_depth_optimal_encoding_non_css_dependent_generators() -> None:
    """Check that the exact Clifford encoder gives a circuit for the code when the generators are dependent."""
    code = StabilizerCode(["ZZI", "ZZI", "IZZ"], x_logicals=["XXX"], z_logicals=["ZII"])
    encoder = depth_optimal_encoding_circuit_non_css(code, max_depth=4)

    assert isinstance(encoder, CliffordIsometry)
    assert encoder.get_code().is_equivalent(code)


def test_optimal_encoders_reject_unverified_circuits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the exact encoders do not return a circuit that fails verification."""
    monkeypatch.setattr(search, "verify_css_isometry", lambda *_args: False)
    monkeypatch.setattr(search, "verify_clifford_isometry", lambda *_args: False)
    css_code = CSSCode(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8), np.array([[1, 1, 1]], dtype=np.int8))
    code = StabilizerCode(["ZZI", "IZZ"], x_logicals=["XXX"], z_logicals=["ZII"])

    assert gate_optimal_encoding_circuit(css_code, 0, 8, max_timeout=30) is None
    assert depth_optimal_encoding_circuit(css_code, 0, 8, max_timeout=30) is None
    assert "fails verification" in str(depth_optimal_encoding_circuit_non_css(code, max_depth=4))


def test_encoding_dependent_generators_fixed_logical() -> None:
    """Check that fixing a logical qubit works for a code with dependent generators."""
    code = StabilizerCode(["IIX", "IXI", "IXX"])
    encoder = synthesize_encoding_circuit(code, use_cnots_if_css=False, fixed_logical_qubits={0: "0"})

    assert encoder.num_qubits() == code.n
    assert encoder.num_inputs() == code.k - 1


def test_encoding_partial_logicals_general_path() -> None:
    """Check that the general path rejects a code that lists fewer logical pairs than k.

    `StabilizerCode` accepts fewer logical pairs than k. Here k = 2 and the code lists one pair.
    """
    code = StabilizerCode(["XXII", "ZZII"], x_logicals=["IIXI"], z_logicals=["IIZI"])
    assert code.k == 2

    with pytest.raises(ValueError, match="needs all 2 pairs of logical operators"):
        synthesize_encoding_circuit(code, use_cnots_if_css=False)
    with pytest.raises(ValueError, match="Fixed logical qubit indices"):
        synthesize_encoding_circuit(code, use_cnots_if_css=False, fixed_logical_qubits={1: "0"})


@pytest.mark.parametrize("code_fixture", ["non_css_5_qubit", "non_css_8_qubit"])
@pytest.mark.parametrize("optimization_criterion", ["gates", "depth"])
@pytest.mark.parametrize("enable_early_termination", [True, False])
def test_css_encoding_non_css_consistent(
    code_fixture: str, optimization_criterion: str, enable_early_termination: bool, request: pytest.FixtureRequest
) -> None:
    """Check that heuristic_encoding_circuit returns a valid circuit with the correct stabilizers."""
    code = request.getfixturevalue(code_fixture)

    config = SynthesisConfig(
        optimization_criterion=optimization_criterion,
        rollout=0,
        num_rollout_candidates=10,
        enable_early_termination=enable_early_termination,
    )

    encoder = synthesize_encoding_circuit(code, config=config, use_cnots_if_css=False)
    encoder.get_uninitialized()
    assert encoder.num_qubits() == code.n
    assert isinstance(encoder, CliffordIsometry)

    assert encoder.get_code().is_equivalent(code)


@pytest.mark.skipif(
    os.getenv("CI") is not None and (sys.platform == "win32" or sys.platform == "darwin"),
    reason="Too slow for CI on Windows or MacOS",
)
@pytest.mark.parametrize("code", ["css_4_2_2_code"])
def test_gate_optimal_encoding_consistent(code: CSSCode, request) -> None:  # type: ignore[no-untyped-def]
    """Check that `gate_optimal_encoding_circuit` returns a valid circuit with the correct stabilizers."""
    code = request.getfixturevalue(code)

    encoder = gate_optimal_encoding_circuit(code, max_timeout=1, min_gates=3, max_gates=10)
    assert encoder is not None
    assert encoder.get_code().is_equivalent(code)


@pytest.mark.skipif(
    os.getenv("CI") is not None and (sys.platform == "win32" or sys.platform == "darwin"),
    reason="Too slow for CI on Windows or MacOS",
)
@pytest.mark.parametrize("code", ["css_4_2_2_code"])
def test_depth_optimal_encoding_consistent(code: CSSCode, request) -> None:  # type: ignore[no-untyped-def]
    """Check that `gate_optimal_encoding_circuit` returns a valid circuit with the correct stabilizers."""
    code = request.getfixturevalue(code)

    encoder = depth_optimal_encoding_circuit(code, max_timeout=5)
    assert encoder is not None
    assert encoder.get_code().is_equivalent(code)


@pytest.mark.parametrize("code", ["non_css_5_qubit", "non_css_8_qubit", "steane_code"])
def test_gottesman_encoding(code: StabilizerCode, request) -> None:  # type: ignore[no-untyped-def]
    """Check that `gottesman_encoding_circuit` returns a valid circuit with the correct stabilizers."""
    code = request.getfixturevalue(code)
    tab = code.generators
    encoder = gottesman_encoding_circuit(tab)
    assert encoder is not None

    circuit_code = encoder.get_code()
    assert circuit_code.equal_stabilizer_group(code)


@pytest.mark.parametrize(
    "generators",
    [
        ["XX", "YY"],
        ["XXX", "XYY"],
        ["XYYZ", "ZXYI", "YIZI"],
        ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"],
        ["-XX", "-YY"],
        ["XXX", "-XYY"],
        ["-XYYZ", "ZXYI", "-YIZI"],
        ["YYI", "XXI"],
    ],
)
def test_gottesman_encoding_signs(generators: list[str]) -> None:
    """Check that every given generator holds with its own sign after the circuit.

    The elimination multiplies generators with each other, and such a product can carry a
    minus sign, so a sign-free elimination can encode into the -1 eigenspace of a generator
    that was given with a plus sign.
    """
    code = StabilizerCode(generators)
    encoder = gottesman_encoding_circuit(code.generators)

    simulator = stim.TableauSimulator()
    simulator.set_num_qubits(code.n)
    simulator.do(encoder.to_stim_circuit())
    for generator in generators:
        value = simulator.peek_observable_expectation(stim.PauliString(generator))
        assert value == 1, f"{generator} has the value {value} after the circuit"

    assert encoder.get_code().equal_stabilizer_group(code)


@pytest.mark.parametrize(
    "generators",
    [
        ["IYI", "YII"],
        ["XZI", "YYI"],
        ["YYI", "XXI"],
        ["XI"],
        ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"],
    ],
)
def test_gottesman_encoding_spans_all_qubits(generators: list[str]) -> None:
    """Check that `gottesman_encoding_circuit` returns an isometry spanning all `n` qubits.

    A `stim.Circuit` is only as wide as the highest qubit index it mentions, so a qubit outside
    the support of every generator used to get lost, which cost the isometry a logical qubit
    (see https://github.com/munich-quantum-toolkit/qecc/issues/893).
    """
    code = StabilizerCode(generators)
    encoder = gottesman_encoding_circuit(code.generators)
    assert encoder is not None

    assert encoder.num_qubits() == code.n
    assert encoder.num_inputs() == code.k

    circuit_code = encoder.get_code()
    assert circuit_code.n == code.n
    assert circuit_code.equal_stabilizer_group(code)


def test_gottesman_encoding_invalid() -> None:
    """Check that `gottesman_encoding_circuit` fails for invalid stabilizers."""
    with pytest.raises(ValueError, match=r"Invalid tableau: could not find a valid pivot."):
        gottesman_encoding_circuit(["I"])

    with pytest.raises(ValueError, match=r"Invalid tableau: could not find a valid pivot."):
        gottesman_encoding_circuit(["XX", "XX"])


@pytest.mark.parametrize(
    "generators",
    [
        ["X", "Z"],
        ["IX", "IZ"],
        ["IX", "XY"],
        ["XX", "ZI"],
    ],
)
def test_gottesman_encoding_anticommuting(generators: list[str]) -> None:
    """Check that `gottesman_encoding_circuit` rejects generators that do not commute.

    The elimination does not fail for every such set on its own; for `IX`, `IZ` it used to
    return a circuit.
    """
    with pytest.raises(ValueError, match=r"must commute"):
        gottesman_encoding_circuit(generators)


@pytest.mark.parametrize("code_fixture", ["non_css_5_qubit"])
def test_depth_optimal_encoding_non_css_consistent(code_fixture: str, request) -> None:  # type: ignore[no-untyped-def]
    """Check that `depth_optimal_encoding_circuit_non_css` returns a valid circuit with the correct stabilizers."""
    code = request.getfixturevalue(code_fixture)
    # The optimal depth is 5. Starting at depth 5 skips the costly proofs that depths 1 to 4 are unsatisfiable.
    # `test_depth_optimal_encoding_non_css_edge_cases` covers the unsatisfiable result.
    result = depth_optimal_encoding_circuit_non_css(code, max_depth=8, min_depth=5)
    assert result != "UNSAT"
    assert not isinstance(result, str)
    encoder = result
    assert encoder.to_stim_circuit().num_qubits == code.n

    circuit_code = encoder.get_code()
    assert circuit_code.equal_stabilizer_group(code)


@pytest.mark.parametrize("code", ["non_css_5_qubit"])
def test_depth_optimal_encoding_non_css_edge_cases(code: StabilizerCode, request) -> None:  # type: ignore[no-untyped-def]
    """Check edge cases for `depth_optimal_encoding_circuit_non_css`."""
    code = request.getfixturevalue(code)

    result = depth_optimal_encoding_circuit_non_css(code, max_depth=1)
    assert result == "UNSAT"


@pytest.mark.parametrize(
    "circuit",
    [
        stim.Circuit(),
        stim.Circuit("H 0"),
        stim.Circuit("CX 0 1"),
        stim.Circuit("H 0\nCX 0 1"),
        stim.Circuit("H 0\nCX 0 1\nH 1\nCX 1 2"),
        stim.Circuit("H 0\nCX 0 1\nCX 1 2\nCX 2 3\nH 3"),
        stim.Circuit("H 0\nCX 0 1\nCX 1 2\nH 2\nCX 2 3\nH 3"),
        # circuits with a CSS tableau, which used to be resynthesized into a different operation
        stim.Circuit("X 0"),
        stim.Circuit("CX 0 1\nCX 1 0"),
        stim.Circuit("CX 0 1\nCX 1 0\nCX 0 1"),
    ],
)
@pytest.mark.parametrize("rollout_depth", [0, 1, 2])
def test_resynthesize_stim_circuit(
    circuit: stim.Circuit, rollout_depth: int, clifford_synthesis_config: SynthesisConfig
) -> None:
    """Test that resynthesized circuit has the same tableau and fewer or equal two-qubit gates."""
    original_tableau = circuit.to_tableau()
    original_two_qubit_gates = num_two_qubit_gates(circuit)
    clifford_synthesis_config.rollout = rollout_depth
    clifford_synthesis_config.num_rollout_candidates = 5

    resynthesized_circuit = resynthesize_stim_circuit(circuit, config=clifford_synthesis_config)
    resynthesized_tableau = resynthesized_circuit.to_tableau()
    resynthesized_two_qubit_gates = num_two_qubit_gates(resynthesized_circuit)

    assert original_tableau == resynthesized_tableau

    assert resynthesized_two_qubit_gates <= original_two_qubit_gates


def test_encoder_from_stabilizers_and_logicals(clifford_synthesis_config: SynthesisConfig) -> None:
    """Test encoder_from_stabilizers_and_logicals function."""
    stabilizers = StabilizerTableau.from_pauli_strings(["ZZZZ", "XXXX"])
    logicals = StabilizerTableau.from_pauli_strings(["XXII", "IXXI", "IZZI", "ZZII"])

    iso = encoder_from_stabilizers_and_logicals(stabilizers, logicals, config=clifford_synthesis_config)
    tab = StabilizerTableau.from_stim_circuit(iso.to_stim_circuit(with_resets=False))
    for stab in stabilizers:
        assert tab.is_row(Pauli.from_pauli_string(str(stab)))
    for logical in logicals:
        assert tab.is_row(Pauli.from_pauli_string(str(logical)))


def test_encoder_from_stabilizers_and_logicals_five_qubit(clifford_synthesis_config: SynthesisConfig) -> None:
    """Test encoder_from_stabilizers_and_logicals function."""
    stabilizers = StabilizerTableau.from_pauli_strings(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"])
    x_logicals = ["XXXXX"]
    z_logicals = ["ZZZZZ"]
    logicals = StabilizerTableau.from_pauli_strings(x_logicals + z_logicals)

    iso = encoder_from_stabilizers_and_logicals(stabilizers, logicals, config=clifford_synthesis_config)

    code = iso.get_code()
    for stab in stabilizers:
        assert code.is_stabilizer(stab), f"Expected {stab} to be a stabilizer of the code"

    for expected_log in x_logicals:
        is_expected_logical = False
        for circuit_log in code.x_logicals:
            if code.stabilizer_equivalent(expected_log, circuit_log):
                is_expected_logical = True
                break
        assert is_expected_logical, f"Expected logical {expected_log} not found in code logicals."

    for expected_log in z_logicals:
        is_expected_logical = False
        for circuit_log in code.z_logicals:
            if code.stabilizer_equivalent(expected_log, circuit_log):
                is_expected_logical = True
                break
        assert is_expected_logical, f"Expected logical {expected_log} not found in code logicals."


def test_encoder_from_stabilizers_and_logicals_gottesman() -> None:
    """Test encoder_from_stabilizers_and_logicals function."""
    stabilizers = StabilizerTableau.from_pauli_strings(["XXXXXXXX", "ZZZZZZZZ", "IXIXYZYZ", "IXZYIXZY", "IYXZXZIY"])
    x_logicals = ["XXIIIZIZ", "XIXZIIZI", "XIIZXZII"]
    z_logicals = ["IZIZIZIZ", "IIZZIIZZ", "IIIIZZZZ"]
    logicals_tab = StabilizerTableau.from_pauli_strings(x_logicals + z_logicals)

    iso = encoder_from_stabilizers_and_logicals(stabilizers, logicals_tab)

    code = iso.get_code()
    for stab in stabilizers:
        assert code.is_stabilizer(stab), f"Expected {stab} to be a stabilizer of the code"

    for expected_log in x_logicals:
        is_expected_logical = False
        for circuit_log in code.x_logicals:
            if code.stabilizer_equivalent(expected_log, circuit_log):
                is_expected_logical = True
                break
        assert is_expected_logical, f"Expected logical {expected_log} not found in code logicals."

    for expected_log in z_logicals:
        is_expected_logical = False
        for circuit_log in code.z_logicals:
            if code.stabilizer_equivalent(expected_log, circuit_log):
                is_expected_logical = True
                break
        assert is_expected_logical, f"Expected logical {expected_log} not found in code logicals."


def test_cc_4_8_8():
    """Test encoding circuit synthesis for the 4.8.8 color code."""
    code = SquareOctagonColorCode(5)
    config = SynthesisConfig(
        optimization_criterion="gates",
        rollout=1,
        num_rollout_candidates=3,
        enable_early_termination=False,
    )
    enc = synthesize_encoding_circuit(code, config=config)
    assert isinstance(enc, CNOTCircuit)

    assert enc.get_code().is_equivalent(code)


def test_logical_mapping_non_css() -> None:
    """Test that logical to input mapping is correct for non-CSS codes."""
    stabilizers = StabilizerTableau.from_pauli_strings(["XXXXXXXX", "ZZZZZZZZ", "IXIXYZYZ", "IXZYIXZY", "IYXZXZIY"])
    x_logicals = ["XXIIIZIZ", "XIXZIIZI", "XIIZXZII"]
    z_logicals = ["IZIZIZIZ", "IIZZIIZZ", "IIIIZZZZ"]
    code = StabilizerCode(stabilizers, x_logicals=x_logicals, z_logicals=z_logicals)
    encoder = synthesize_encoding_circuit(code)
    mapping = encoder.logical_to_input_mapping(code)

    assert mapping == [0, 1, 2], f"Expected logical mapping [0, 1, 2], got {mapping}"

    code = StabilizerCode(
        stabilizers,
        z_logicals=x_logicals,
        x_logicals=z_logicals,
    )

    mapping = encoder.logical_to_input_mapping(code)
    assert mapping is None


def test_logical_mapping_css() -> None:
    """Test that logical to input mapping is correct for CSS codes."""
    code = construct_quantum_hamming_code(4)
    encoder = synthesize_encoding_circuit(code)
    mapping = encoder.logical_to_input_mapping(code)

    assert encoder.get_code().is_equivalent(code), "Encoder code is not equivalent to original code."

    assert mapping is not None, "Expected a valid logical to input mapping, got None."
    for i, j in enumerate(mapping):
        xl = code.x_logicals[i]
        zl = code.z_logicals[i]
        for k, (xl_circuit, zl_circuit) in enumerate(encoder.get_all_logicals()):
            if encoder.inputs()[k] != j:
                continue

            assert code.stabilizer_equivalent(xl, xl_circuit), (
                f"X logical {xl} not equivalent to circuit logical {xl_circuit}"
            )
            assert code.stabilizer_equivalent(zl, zl_circuit), (
                f"Z logical {zl} not equivalent to circuit logical {zl_circuit}"
            )


# A tableau in a local minimum: no CNOT lowers its weight. The greedy CNOT synthesis reaches it with rollout on the
# quantum Hamming code with r = 5. Each entry lists the columns of the ones of one row; the first 5 rows are the
# stabilizers.
_STUCK_TABLEAU_ROWS = [
    [22, 24, 25, 27],
    [17, 19, 25, 26, 29],
    [18, 22, 26, 28],
    [30],
    [16, 21, 22, 29],
    [5],
    [3],
    [1, 15],
    [7],
    [4],
    [10],
    [6],
    [11, 12],
    [2, 8, 13],
    [9, 11, 14],
    [13, 14],
    [0, 8, 17],
    [0, 1, 14, 16],
    [16, 17, 18],
    [1, 2, 19],
    [20],
    [17, 19, 21],
    [0, 19, 23],
    [10, 12, 24, 28],
    [10, 13, 14, 23, 25],
    [9, 12, 13, 15, 27],
]


def test_local_minimum() -> None:
    """The greedy CNOT generator escapes a local minimum, in which no CNOT lowers the weight of the tableau.

    No row operation with a stabilizer gives a CNOT that lowers the weight. The generator then brings the stabilizers
    to reduced row echelon form, after which a CNOT lowers the weight.
    """
    matrix = np.zeros((len(_STUCK_TABLEAU_ROWS), 31), dtype=np.int8)
    for row, columns in enumerate(_STUCK_TABLEAU_ROWS):
        matrix[row, columns] = 1
    tableau = CheckMatrix(matrix, "X")
    generator = GreedyCNOTGenerator(n_stabs=5)
    assert not generator.get_candidates(tableau.copy())

    ops = generator.escape_local_minimum(tableau)
    assert ops
    weight = int(tableau.matrix.sum())
    for op in ops:
        op.apply_check_matrix(tableau, inplace=True)
    assert int(tableau.matrix.sum()) < weight


@pytest.mark.parametrize("use_cnots_if_css", [True, False])
@pytest.mark.parametrize(
    "fixed_logical_qubits",
    [
        None,
        {},
        {0: "0"},
        {0: "+"},
        {1: "0", 0: "+"},
        {0: "+", 2: "0"},
        {0: "0", 1: "+", 2: "0"},
    ],
)
def test_encoding_fixed_logical_qubits(
    non_css_8_qubit: StabilizerCode, fixed_logical_qubits: dict[int, Literal["0", "+"]] | None, use_cnots_if_css: bool
) -> None:
    """Check that fixed logical qubits are removed from the encoder inputs."""
    encoder = synthesize_encoding_circuit(
        non_css_8_qubit,
        fixed_logical_qubits=fixed_logical_qubits,
        use_cnots_if_css=use_cnots_if_css,
    )

    expected_inputs = non_css_8_qubit.k - (len(fixed_logical_qubits) if fixed_logical_qubits else 0)
    assert encoder.num_inputs() == expected_inputs

    if fixed_logical_qubits is None or len(fixed_logical_qubits) == 0:
        assert encoder.get_code().is_equivalent(non_css_8_qubit)

    if fixed_logical_qubits is not None and len(fixed_logical_qubits) > 0:
        # Also covers the fully-fixed case (len == k), where the encoder has no free inputs.
        actual_code = encoder.get_code()

        for q, z in fixed_logical_qubits.items():
            if z == "0":
                assert actual_code.is_stabilizer(non_css_8_qubit.z_logicals[q])
            else:
                assert actual_code.is_stabilizer(non_css_8_qubit.x_logicals[q])


@pytest.mark.parametrize("use_cnots_if_css", [True, False])
@pytest.mark.parametrize(
    "fixed_logical_qubits",
    [
        None,
        {},
        {0: "0"},
        {1: "+"},
        {0: "+", 1: "0"},
    ],
)
def test_encoding_fixed_logical_qubits_css(
    css_4_2_2_code: CSSCode, fixed_logical_qubits: dict[int, Literal["0", "+"]] | None, use_cnots_if_css: bool
) -> None:
    """Check fixed logical qubits on a CSS code, exercising the CSS (CNOT) synthesis branch.

    With ``use_cnots_if_css=True`` the CSS-specific branch of ``synthesize_encoding_circuit`` is taken,
    which is not reachable through ``non_css_8_qubit``.
    """
    encoder = synthesize_encoding_circuit(
        css_4_2_2_code,
        fixed_logical_qubits=fixed_logical_qubits,
        use_cnots_if_css=use_cnots_if_css,
    )

    expected_inputs = css_4_2_2_code.k - (len(fixed_logical_qubits) if fixed_logical_qubits else 0)
    assert encoder.num_inputs() == expected_inputs

    if fixed_logical_qubits is None or len(fixed_logical_qubits) == 0:
        assert encoder.get_code().is_equivalent(css_4_2_2_code)

    if fixed_logical_qubits is not None and len(fixed_logical_qubits) > 0:
        actual_code = encoder.get_code()

        for q, z in fixed_logical_qubits.items():
            if z == "0":
                assert actual_code.is_stabilizer(css_4_2_2_code.z_logicals[q])
            else:
                assert actual_code.is_stabilizer(css_4_2_2_code.x_logicals[q])


@pytest.mark.parametrize(
    ("x_logical", "z_logical", "fixed_state", "expected_stabilizer"),
    [
        ("-X", "Z", "+", "-X"),
        ("X", "-Z", "0", "-Z"),
    ],
)
def test_encoding_fixed_logical_qubit_preserves_phase(
    x_logical: str, z_logical: str, fixed_state: Literal["0", "+"], expected_stabilizer: str
) -> None:
    """Check that fixing a logical qubit preserves the logical operator's phase."""
    code = StabilizerCode([], n=1, x_logicals=[x_logical], z_logicals=[z_logical])

    encoder = synthesize_encoding_circuit(code, fixed_logical_qubits={0: fixed_state}, use_cnots_if_css=False)

    assert encoder.get_code().is_stabilizer(expected_stabilizer)


@pytest.mark.parametrize("use_cnots_if_css", [True, False])
@pytest.mark.parametrize("fixed_logical_qubits", [{3: "0"}, {0: "+", 5: "+"}, {1: "A", 0: "+"}])
def test_encoding_invalid_fixed_logical_qubits(
    css_4_2_2_code: CSSCode, fixed_logical_qubits: dict[int, str] | None, use_cnots_if_css: bool
) -> None:
    """Check that invalid inputs for fixed_logical_qubits raise an Error."""
    with pytest.raises(ValueError, match="Fixed logical qubit"):
        synthesize_encoding_circuit(
            css_4_2_2_code,
            fixed_logical_qubits=fixed_logical_qubits,  # ty: ignore[invalid-argument-type]
            use_cnots_if_css=use_cnots_if_css,
        )
