# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for exact synthesis search API."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import stim
import z3

from mqt.qecc.circuit_synthesis.circuits import CliffordIsometry, CNOTCircuit
from mqt.qecc.circuit_synthesis.encoding import depth_optimal_encoding_circuit_non_css
from mqt.qecc.circuit_synthesis.exact import search
from mqt.qecc.circuit_synthesis.exact.encoding_interface import CliffordGateCountEncoding
from mqt.qecc.circuit_synthesis.exact.gate_operations import (
    CNOTGate,
    IdentityGate,
    SymbolicGateOperation,
    get_clifford_extended_gate_set,
    get_standard_clifford_gate_set,
)
from mqt.qecc.circuit_synthesis.exact.search import synthesize_isometry_exact
from mqt.qecc.circuit_synthesis.exact.types import Objective, SynthesisResult, SynthesisStatus, TargetKind
from mqt.qecc.circuit_synthesis.exact.verification import (
    verify_css_isometry,
    verify_css_state,
    verify_stabilizer_state,
)
from mqt.qecc.codes.core.pauli import CheckMatrix, StabilizerTableau
from mqt.qecc.codes.core.stabilizer_code import StabilizerCode

if TYPE_CHECKING:
    from mqt.qecc.circuit_synthesis.exact.encoding_interface import SynthesisEncoding


@pytest.mark.parametrize(
    ("fixture_name", "expected_gates", "expected_depth"),
    [
        ("zero_state", 0, 0),
        ("plus_state", 1, 1),
        ("plus_plus_state", 2, 1),
        ("bell_state", 2, 2),
        ("ghz_state", 3, 3),
    ],
)
def test_stabilizer_state_gate_count(
    fixture_name: str, expected_gates: int, expected_depth: int, request: pytest.FixtureRequest
) -> None:
    """Test stabilizer state preparation with optimal gate count.

    The depth counts single-qubit gates too, as for the depth objective. Gates on different qubits share a layer.
    """
    stabilizers, _x_logicals, _z_logicals = request.getfixturevalue(fixture_name)

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=10,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.gate_count == expected_gates
    assert result.depth == expected_depth
    assert result.verified is True
    assert verify_stabilizer_state(result.circuit, stabilizers)


@pytest.mark.parametrize(
    ("fixture_name", "expected_gates"),
    [
        ("identity_unitary", 0),
        ("hadamard_unitary", 1),
        ("s_gate_unitary", 1),
        ("cnot_unitary", 1),
    ],
)
def test_clifford_unitary_gate_count(fixture_name: str, expected_gates: int, request: pytest.FixtureRequest) -> None:
    """Test Clifford unitary synthesis with optimal gate count."""
    stabilizers, x_logicals, z_logicals = request.getfixturevalue(fixture_name)

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.CLIFFORD_UNITARY,
        objective=Objective.GATE_COUNT,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=0,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.gate_count == expected_gates
    assert result.verified is True


@pytest.mark.parametrize(
    ("fixture_name", "expected_depth"),
    [
        ("zero_state", 0),
        ("plus_state", 1),
        ("bell_state", 2),
        ("ghz_state", 3),
    ],
)
def test_stabilizer_state_depth(fixture_name: str, expected_depth: int, request: pytest.FixtureRequest) -> None:
    """Test stabilizer state preparation with optimal depth."""
    stabilizers, _x_logicals, _z_logicals = request.getfixturevalue(fixture_name)

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.DEPTH,
        lower_bound=0,
        upper_bound=10,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.depth == expected_depth
    assert result.verified is True
    assert verify_stabilizer_state(result.circuit, stabilizers)


@pytest.mark.parametrize(
    ("fixture_name", "expected_depth"),
    [
        ("hadamard_unitary", 1),
        ("s_gate_unitary", 1),
        ("cnot_unitary", 1),
        ("swap_unitary", 3),
    ],
)
def test_clifford_unitary_depth(fixture_name: str, expected_depth: int, request: pytest.FixtureRequest) -> None:
    """Test Clifford unitary synthesis with optimal depth."""
    stabilizers, x_logicals, z_logicals = request.getfixturevalue(fixture_name)

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.CLIFFORD_UNITARY,
        objective=Objective.DEPTH,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=0,
        upper_bound=10,
        allow_qubit_permutation=False,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.depth == expected_depth
    assert result.verified is True


def test_css_state_preparation(repetition_code_check_matrix: CheckMatrix) -> None:
    """Test CSS state preparation."""
    result = synthesize_isometry_exact(
        target=repetition_code_check_matrix,
        target_kind=TargetKind.CSS_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=1,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.gate_count is not None
    assert result.gate_count >= 1
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_state(result.circuit, repetition_code_check_matrix)


def test_css_isometry_synthesis(css_isometry_4q: tuple[CheckMatrix, CheckMatrix, CheckMatrix]) -> None:
    """Test CSS isometry synthesis."""
    checks, x_logicals, z_logicals = css_isometry_4q

    result = synthesize_isometry_exact(
        target=checks,
        target_kind=TargetKind.CSS_ISOMETRY,
        objective=Objective.GATE_COUNT,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=1,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.gate_count is not None
    assert result.gate_count == 4
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_isometry(result.circuit, checks, x_logicals, k=2)


def test_css_state_depth(repetition_code_check_matrix: CheckMatrix) -> None:
    """Test CSS state preparation with depth optimization."""
    result = synthesize_isometry_exact(
        target=repetition_code_check_matrix,
        target_kind=TargetKind.CSS_STATE,
        objective=Objective.DEPTH,
        lower_bound=1,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.depth == 2
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_state(result.circuit, repetition_code_check_matrix)


def test_css_isometry_depth(css_isometry_4q: tuple[CheckMatrix, CheckMatrix, CheckMatrix]) -> None:
    """Test CSS isometry synthesis with depth optimization."""
    checks, x_logicals, z_logicals = css_isometry_4q

    result = synthesize_isometry_exact(
        target=checks,
        target_kind=TargetKind.CSS_ISOMETRY,
        objective=Objective.DEPTH,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=1,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.depth == 2
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_isometry(result.circuit, checks, x_logicals, k=2)


def test_unsat_with_insufficient_bound(
    bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test that synthesis fails when bound is too low."""
    stabilizers, _x_logicals, _z_logicals = bell_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=1,
    )

    assert result.status == SynthesisStatus.UNSAT
    assert result.circuit is None


def test_unsat_depth_zero(bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau]) -> None:
    """Test that Bell state cannot be prepared with depth 0."""
    stabilizers, _x_logicals, _z_logicals = bell_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.DEPTH,
        lower_bound=0,
        upper_bound=0,
    )

    assert result.status == SynthesisStatus.UNSAT
    assert result.circuit is None


@pytest.mark.parametrize("verify_flag", [True, False])
def test_verification_flag(
    plus_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau], verify_flag: bool
) -> None:
    """Test that verification flag is respected."""
    stabilizers, _x_logicals, _z_logicals = plus_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=5,
        verify=verify_flag,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.verified is verify_flag


@pytest.mark.parametrize("use_exponential_backoff", [False, True])
def test_failed_verification_is_an_error(
    plus_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
    use_exponential_backoff: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a circuit that fails verification gives the status ERROR, not SUCCESS."""
    monkeypatch.setattr(search, "verify_stabilizer_state", lambda *_args: False)
    stabilizers, _x_logicals, _z_logicals = plus_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=5,
        use_exponential_backoff=use_exponential_backoff,
    )

    assert result.status == SynthesisStatus.ERROR
    assert result.verified is False
    assert result.circuit is not None
    assert "fails verification" in result.message


def test_descent_stops_at_failed_verification(
    bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test that the descent of the exponential-backoff search returns the error of a smaller failing circuit.

    The descent starts from a verified circuit. It must not keep that circuit when a smaller circuit fails
    verification.
    """
    stabilizers, _x_logicals, _z_logicals = bell_state
    encoding = CliffordGateCountEncoding(get_standard_clifford_gate_set(), allow_qubit_permutation=True)
    verified_result = SynthesisResult(status=SynthesisStatus.SUCCESS, verified=True)

    result = search._descend_to_optimum(  # ruff: ignore[private-member-access]
        encoding,
        stabilizers,
        k=0,
        sat_bound=5,
        lower_bound=0,
        best=verified_result,
        is_depth=False,
        verify=True,
        verify_fn=lambda _circuit: False,
        postprocess=None,
        max_timeout=60,
    )

    assert result.status == SynthesisStatus.ERROR
    assert "fails verification" in result.message


def test_failed_verification_is_ignored_without_verification(
    plus_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that the verifier does not run when verification is turned off."""
    monkeypatch.setattr(search, "verify_stabilizer_state", lambda *_args: False)
    stabilizers, _x_logicals, _z_logicals = plus_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=5,
        verify=False,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.verified is False


def test_lower_bound_respected(bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau]) -> None:
    """Test that search respects lower bound."""
    stabilizers, _x_logicals, _z_logicals = bell_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=2,
        upper_bound=10,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.gate_count == 2


def test_exact_bound_match(bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau]) -> None:
    """Test when optimal solution exactly matches bound."""
    stabilizers, _x_logicals, _z_logicals = bell_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=2,
        upper_bound=2,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.gate_count == 2


def test_qubit_permutation_disabled(
    swap_unitary: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test synthesis with qubit permutation disabled."""
    stabilizers, x_logicals, z_logicals = swap_unitary

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.CLIFFORD_UNITARY,
        objective=Objective.GATE_COUNT,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=0,
        upper_bound=5,
        allow_qubit_permutation=False,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.gate_count == 3


def test_clifford_unitary_keeps_qubit_order_by_default(
    swap_unitary: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test that a Clifford unitary target gives a circuit for the unitary itself, not a permuted unitary."""
    stabilizers, x_logicals, z_logicals = swap_unitary

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.CLIFFORD_UNITARY,
        objective=Objective.GATE_COUNT,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=0,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert isinstance(result.circuit, CliffordIsometry)
    assert result.gate_count == 3
    assert result.circuit.to_stim_circuit().to_tableau() == stim.Tableau.from_named_gate("SWAP")


def test_zero_bound_with_identity_state(
    two_qubit_zero_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test that identity state can be prepared with bound 0."""
    stabilizers, _x_logicals, _z_logicals = two_qubit_zero_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=0,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.gate_count == 0


def test_zero_bound_with_nontrivial_state(
    plus_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test that non-trivial state cannot be prepared with bound 0."""
    stabilizers, _x_logicals, _z_logicals = plus_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=0,
    )

    assert result.status == SynthesisStatus.UNSAT


def test_state_with_minus_sign() -> None:
    """Test synthesis handles phases correctly for |-⟩ state."""
    target = StabilizerTableau.from_pauli_strings(["-X"])

    result = synthesize_isometry_exact(
        target,
        TargetKind.STABILIZER_STATE,
        Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.verified is True


@pytest.mark.parametrize("stabilizers", [["YY", "ZZ"], ["-YY", "ZZ"], ["YYY", "ZZI", "IZZ"]])
def test_non_css_state_signs(stabilizers: list[str]) -> None:
    """Test that stabilizer signs survive synthesis for non-CSS states.

    The circuit's generators may span the target group in a different GF(2) basis, so
    the sign correction has to row-reduce both. Combining Pauli rows is not an XOR of
    their signs (``YY * ZZ == -XX``), which only shows up once a row reduction mixes
    X- and Z-support; on a CSS tableau the reduction never does.
    """
    code = StabilizerCode(stabilizers)

    circuit = depth_optimal_encoding_circuit_non_css(code, max_depth=4)

    assert not isinstance(circuit, str), f"synthesis failed: {circuit}"
    assert circuit.get_code().equal_stabilizer_group(code)


@pytest.mark.parametrize(("x_logical", "z_logical"), [("-XX", "ZI"), ("XX", "-ZI")])
def test_clifford_isometry_logical_signs(x_logical: str, z_logical: str) -> None:
    """Test that logical operator signs survive Clifford isometry synthesis.

    The optimal encoder of the 2-qubit repetition code is one CNOT, which maps the logical operators to +XX and +ZI.
    A negative sign needs a Pauli correction.
    """
    stabilizers = StabilizerTableau.from_pauli_strings(["ZZ"])
    x_logicals = StabilizerTableau.from_pauli_strings([x_logical])
    z_logicals = StabilizerTableau.from_pauli_strings([z_logical])

    result = synthesize_isometry_exact(
        stabilizers, TargetKind.CLIFFORD_ISOMETRY, Objective.GATE_COUNT, 0, 2, x_logicals, z_logicals
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.verified is True
    assert isinstance(result.circuit, CliffordIsometry)
    code = StabilizerCode(["ZZ"], x_logicals=[x_logical], z_logicals=[z_logical])
    assert result.circuit.get_code().is_equivalent(code)


def test_css_single_check() -> None:
    """Test CSS state with single check."""
    check_matrix = CheckMatrix(np.array([[1, 1]], dtype=np.int8), pauli_type="X")

    result = synthesize_isometry_exact(
        check_matrix,
        TargetKind.CSS_STATE,
        Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS


def test_css_fully_connected_check() -> None:
    """Test CSS state with all-ones check (GHZ-like state)."""
    check_matrix = CheckMatrix(np.array([[1, 1, 1, 1]], dtype=np.int8), pauli_type="X")

    result = synthesize_isometry_exact(
        check_matrix,
        TargetKind.CSS_STATE,
        Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=10,
    )

    assert result.status == SynthesisStatus.SUCCESS


def test_four_qubit_ghz_state() -> None:
    """Test synthesis on 4-qubit system."""
    target = StabilizerTableau.from_pauli_strings(["XXXX", "ZZII", "IZZI", "IIZZ"])

    result = synthesize_isometry_exact(
        target,
        TargetKind.STABILIZER_STATE,
        Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=10,
    )

    assert result.status == SynthesisStatus.SUCCESS


def test_invalid_bounds(plus_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau]) -> None:
    """Test that invalid bounds are rejected."""
    stabilizers, _x_logicals, _z_logicals = plus_state

    with pytest.raises(ValueError, match="Invalid bounds"):
        synthesize_isometry_exact(
            target=stabilizers,
            target_kind=TargetKind.STABILIZER_STATE,
            objective=Objective.GATE_COUNT,
            lower_bound=10,
            upper_bound=5,
        )


def test_clifford_isometry_missing_logicals(
    bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test that Clifford isometry requires logical operators."""
    stabilizers, _x_logicals, _z_logicals = bell_state

    with pytest.raises(ValueError, match="x_logicals and z_logicals must be provided"):
        synthesize_isometry_exact(
            target=stabilizers,
            target_kind=TargetKind.CLIFFORD_ISOMETRY,
            objective=Objective.GATE_COUNT,
            lower_bound=0,
            upper_bound=5,
        )


def test_mismatched_logical_count(bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau]) -> None:
    """Test that mismatched logical operator counts are rejected."""
    stabilizers, _x_logicals, _z_logicals = bell_state
    x_logicals = StabilizerTableau.from_pauli_strings(["XI", "IX"])
    z_logicals = StabilizerTableau.from_pauli_strings(["ZI"])

    with pytest.raises(ValueError, match=r"Expected.*logical"):
        synthesize_isometry_exact(
            target=stabilizers,
            target_kind=TargetKind.CLIFFORD_ISOMETRY,
            objective=Objective.GATE_COUNT,
            x_logicals=x_logicals,
            z_logicals=z_logicals,
            lower_bound=0,
            upper_bound=5,
        )


def test_clifford_isometry_synthesis(
    clifford_isometry_422: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test Clifford isometry synthesis for the CSS [[4,2,2]] code."""
    stabilizers, x_logicals, z_logicals = clifford_isometry_422

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.CLIFFORD_ISOMETRY,
        objective=Objective.GATE_COUNT,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=3,
        upper_bound=6,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.gate_count == 5
    assert result.circuit is not None
    assert result.verified is True


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
def test_symmetry_breaking_clifford_unitary(
    objective: Objective,
    cnot_unitary: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Symmetry breaking produces correct results for Clifford unitary synthesis."""
    stabilizers, x_logicals, z_logicals = cnot_unitary

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.CLIFFORD_UNITARY,
        objective=objective,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=0,
        upper_bound=5,
        allow_qubit_permutation=False,
        use_symmetry_breaking=True,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.verified is True


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
def test_symmetry_breaking_clifford_isometry(
    objective: Objective,
    clifford_isometry_422: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Symmetry breaking produces correct results for Clifford isometry synthesis."""
    stabilizers, x_logicals, z_logicals = clifford_isometry_422

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.CLIFFORD_ISOMETRY,
        objective=objective,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=3,
        upper_bound=6,
        use_symmetry_breaking=True,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.verified is True


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
def test_symmetry_breaking_css(
    objective: Objective,
    repetition_code_check_matrix: CheckMatrix,
) -> None:
    """Symmetry breaking produces correct results for CSS synthesis."""
    result = synthesize_isometry_exact(
        target=repetition_code_check_matrix,
        target_kind=TargetKind.CSS_STATE,
        objective=objective,
        lower_bound=1,
        upper_bound=5,
        use_symmetry_breaking=True,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.verified is True


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
def test_symmetry_breaking_stabilizer_state(
    objective: Objective,
    bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Symmetry breaking produces correct results for stabilizer state synthesis."""
    stabilizers, _x_logicals, _z_logicals = bell_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=objective,
        lower_bound=0,
        upper_bound=5,
        use_symmetry_breaking=True,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.verified is True


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
def test_symmetry_breaking_css_isometry(
    objective: Objective,
    css_isometry_4q: tuple[CheckMatrix, CheckMatrix, CheckMatrix],
) -> None:
    """Symmetry breaking produces correct results for CSS isometry synthesis."""
    checks, x_logicals, _z_logicals = css_isometry_4q

    result = synthesize_isometry_exact(
        target=checks,
        target_kind=TargetKind.CSS_ISOMETRY,
        objective=objective,
        x_logicals=x_logicals,
        lower_bound=1,
        upper_bound=5,
        use_symmetry_breaking=True,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.verified is True


def test_stabilizer_state_requires_stabilizer_tableau(repetition_code_check_matrix: CheckMatrix) -> None:
    """Test that Clifford target kinds require StabilizerTableau."""
    with pytest.raises(ValueError, match="stabilizer_state requires StabilizerTableau"):
        synthesize_isometry_exact(
            target=repetition_code_check_matrix,
            target_kind=TargetKind.STABILIZER_STATE,
            objective=Objective.GATE_COUNT,
            lower_bound=0,
            upper_bound=5,
        )


def test_css_state_requires_check_matrix(
    plus_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test that CSS target kinds require CheckMatrix."""
    stabilizers, _x_logicals, _z_logicals = plus_state

    with pytest.raises(ValueError, match="css_state requires CheckMatrix"):
        synthesize_isometry_exact(
            target=stabilizers,
            target_kind=TargetKind.CSS_STATE,
            objective=Objective.GATE_COUNT,
            lower_bound=0,
            upper_bound=5,
        )


def test_css_z_state_gate_count(repetition_code_z_check_matrix: CheckMatrix) -> None:
    """Test Z-type CSS state preparation with gate-count optimization."""
    result = synthesize_isometry_exact(
        target=repetition_code_z_check_matrix,
        target_kind=TargetKind.CSS_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=1,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.gate_count is not None
    assert result.gate_count >= 1
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_state(result.circuit, repetition_code_z_check_matrix)


def test_css_z_state_depth(repetition_code_z_check_matrix: CheckMatrix) -> None:
    """Test Z-type CSS state preparation with depth optimization."""
    result = synthesize_isometry_exact(
        target=repetition_code_z_check_matrix,
        target_kind=TargetKind.CSS_STATE,
        objective=Objective.DEPTH,
        lower_bound=1,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.depth == 2
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_state(result.circuit, repetition_code_z_check_matrix)


def test_css_z_isometry_gate_count(css_isometry_4q_z_type: tuple[CheckMatrix, CheckMatrix]) -> None:
    """Test Z-type CSS isometry synthesis with gate-count optimization."""
    checks, z_logicals = css_isometry_4q_z_type

    result = synthesize_isometry_exact(
        target=checks,
        target_kind=TargetKind.CSS_ISOMETRY,
        objective=Objective.GATE_COUNT,
        z_logicals=z_logicals,
        lower_bound=1,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.gate_count is not None
    assert result.gate_count >= 1
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_isometry(result.circuit, checks, z_logicals, k=2)


def test_css_z_isometry_depth(css_isometry_4q_z_type: tuple[CheckMatrix, CheckMatrix]) -> None:
    """Test Z-type CSS isometry synthesis with depth optimization."""
    checks, z_logicals = css_isometry_4q_z_type

    result = synthesize_isometry_exact(
        target=checks,
        target_kind=TargetKind.CSS_ISOMETRY,
        objective=Objective.DEPTH,
        z_logicals=z_logicals,
        lower_bound=1,
        upper_bound=5,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.depth == 2
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_isometry(result.circuit, checks, z_logicals, k=2)


def test_clifford_isometry_five_qubit(
    five_qubit_code: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Test Clifford isometry synthesis for the non-CSS [[5,1,3]] code."""
    stabilizers, x_logicals, z_logicals = five_qubit_code

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.CLIFFORD_ISOMETRY,
        objective=Objective.DEPTH,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        lower_bound=3,
        upper_bound=6,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.circuit is not None
    assert result.depth == 5
    assert result.verified is True


def test_result_contains_metadata(plus_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau]) -> None:
    """Test that result contains all expected metadata."""
    stabilizers, _x_logicals, _z_logicals = plus_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=5,
    )

    assert result.status is not None
    assert result.gate_count is not None
    assert result.verified is not None
    assert result.message is not None
    assert result.gate_set is not None


# ---------------------------------------------------------------------------
# Dependent stabilizer generators and checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
def test_css_state_dependent_checks(objective: Objective) -> None:
    """Test that a redundant check does not change the prepared CSS state."""
    checks = CheckMatrix(np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.int8), pauli_type="X")
    independent_checks = CheckMatrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8), pauli_type="X")

    result = synthesize_isometry_exact(checks, TargetKind.CSS_STATE, objective, 0, 6)
    independent_result = synthesize_isometry_exact(independent_checks, TargetKind.CSS_STATE, objective, 0, 6)

    assert result.status == SynthesisStatus.SUCCESS
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_state(result.circuit, checks)
    assert (result.gate_count, result.depth) == (independent_result.gate_count, independent_result.depth)


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
def test_css_isometry_dependent_checks(objective: Objective) -> None:
    """Test that a duplicated check row does not make a CSS isometry unsatisfiable."""
    checks = CheckMatrix(np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1]], dtype=np.int8), pauli_type="X")
    x_logicals = CheckMatrix(np.array([[1, 0, 0]], dtype=np.int8), pauli_type="X")

    result = synthesize_isometry_exact(checks, TargetKind.CSS_ISOMETRY, objective, 0, 6, x_logicals=x_logicals)

    assert result.status == SynthesisStatus.SUCCESS
    assert result.verified is True
    assert result.gate_count == 2
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_isometry(result.circuit, checks, x_logicals, k=1)


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
def test_stabilizer_state_dependent_generators(objective: Objective) -> None:
    """Test the Bell state given by XX, ZZ and their product -YY."""
    stabilizers = StabilizerTableau.from_pauli_strings(["XX", "ZZ", "-YY"])

    result = synthesize_isometry_exact(stabilizers, TargetKind.STABILIZER_STATE, objective, 0, 4)

    assert result.status == SynthesisStatus.SUCCESS
    assert result.verified is True
    assert isinstance(result.circuit, CliffordIsometry)
    assert verify_stabilizer_state(result.circuit, stabilizers)


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
@pytest.mark.parametrize("generators", [["ZZI", "IZZ", "ZIZ"], ["ZZI", "ZZI", "IZZ"], ["ZZI", "-ZIZ", "-IZZ"]])
def test_clifford_isometry_dependent_generators(generators: list[str], objective: Objective) -> None:
    """Test the 3-qubit bit-flip code given by dependent Z checks."""
    stabilizers = StabilizerTableau.from_pauli_strings(generators)
    x_logicals = StabilizerTableau.from_pauli_strings(["XXX"])
    z_logicals = StabilizerTableau.from_pauli_strings(["ZII"])

    result = synthesize_isometry_exact(
        stabilizers, TargetKind.CLIFFORD_ISOMETRY, objective, 0, 4, x_logicals, z_logicals
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.verified is True
    assert isinstance(result.circuit, CliffordIsometry)
    code = StabilizerCode(generators, x_logicals=["XXX"], z_logicals=["ZII"])
    assert result.circuit.get_code().is_equivalent(code)


def test_stabilizer_generators_generate_minus_identity() -> None:
    """Test that generators whose product is -I are rejected."""
    stabilizers = StabilizerTableau.from_pauli_strings(["XX", "ZZ", "YY"])

    with pytest.raises(ValueError, match="do not generate a stabilizer group"):
        synthesize_isometry_exact(stabilizers, TargetKind.STABILIZER_STATE, Objective.GATE_COUNT, 0, 4)


def test_clifford_isometry_too_few_independent_generators() -> None:
    """Test that a generator set with too small a rank for the number of logical qubits is rejected."""
    stabilizers = StabilizerTableau.from_pauli_strings(["ZZI", "ZZI"])
    x_logicals = StabilizerTableau.from_pauli_strings(["XXX"])
    z_logicals = StabilizerTableau.from_pauli_strings(["ZII"])

    with pytest.raises(ValueError, match="Expected 2 independent stabilizer generators"):
        synthesize_isometry_exact(
            stabilizers, TargetKind.CLIFFORD_ISOMETRY, Objective.GATE_COUNT, 0, 4, x_logicals, z_logicals
        )


def test_stabilizer_state_too_few_generators() -> None:
    """Test that two generators on three qubits are rejected, because they do not define a state."""
    stabilizers = StabilizerTableau.from_pauli_strings(["ZZI", "IZZ"])

    with pytest.raises(ValueError, match="Expected 3 independent stabilizer generators"):
        synthesize_isometry_exact(stabilizers, TargetKind.STABILIZER_STATE, Objective.GATE_COUNT, 0, 4)


@pytest.mark.parametrize("target_kind", [TargetKind.STABILIZER_STATE, TargetKind.CLIFFORD_ISOMETRY])
def test_anticommuting_stabilizer_generators(target_kind: TargetKind) -> None:
    """Test that stabilizer generators that do not commute are rejected."""
    stabilizers = StabilizerTableau.from_pauli_strings(["XI", "ZI"])
    x_logicals = StabilizerTableau.from_pauli_strings(["IX"])
    z_logicals = StabilizerTableau.from_pauli_strings(["IZ"])

    with pytest.raises(ValueError, match="must commute"):
        synthesize_isometry_exact(stabilizers, target_kind, Objective.GATE_COUNT, 0, 4, x_logicals, z_logicals)


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
@pytest.mark.parametrize("target_kind", [TargetKind.CSS_STATE, TargetKind.CSS_ISOMETRY])
def test_css_synthesis_rejects_non_cnot_gates(
    css_isometry_4q: tuple[CheckMatrix, CheckMatrix, CheckMatrix], target_kind: TargetKind, objective: Objective
) -> None:
    """Test that CSS synthesis rejects a gate set with gates other than CNOT and identity gates."""
    checks, x_logicals, _z_logicals = css_isometry_4q

    with pytest.raises(ValueError, match="unsupported gates: CZ, H, S, SX"):
        synthesize_isometry_exact(
            checks, target_kind, objective, 0, 4, x_logicals, gate_set=get_clifford_extended_gate_set()
        )


@pytest.mark.parametrize("objective", [Objective.GATE_COUNT, Objective.DEPTH])
@pytest.mark.parametrize("gate_set", [{"ID": IdentityGate}, {"CX": CNOTGate}])
def test_css_synthesis_uses_fixed_basis(
    repetition_code_check_matrix: CheckMatrix,
    gate_set: dict[str, type[SymbolicGateOperation]],
    objective: Objective,
) -> None:
    """Test that CSS synthesis accepts any subset of the CNOT and identity basis and still uses CNOT gates."""
    result = synthesize_isometry_exact(
        repetition_code_check_matrix, TargetKind.CSS_STATE, objective, 0, 4, gate_set=gate_set
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert isinstance(result.circuit, CNOTCircuit)
    assert result.circuit.num_cnots() > 0
    assert verify_css_state(result.circuit, repetition_code_check_matrix)


# ---------------------------------------------------------------------------
# Exponential-backoff search (min_timeout)
# ---------------------------------------------------------------------------


def test_min_timeout_stabilizer_state_gate_count(
    bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Exponential-backoff finds optimal gate count for a Clifford state.

    lower_bound=0 forces Phase A to prove UNSAT at bounds 0 and 1 before
    finding SAT at 2, then Phase B descends and confirms 2 is optimal.
    """
    stabilizers, _x_logicals, _z_logicals = bell_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=5,
        timeout=10,
        use_exponential_backoff=True,
        min_timeout=1,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.gate_count == 2
    assert result.verified is True


def test_min_timeout_stabilizer_state_depth(
    bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Exponential-backoff finds optimal depth for a Clifford state."""
    stabilizers, _x_logicals, _z_logicals = bell_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.DEPTH,
        lower_bound=0,
        upper_bound=5,
        timeout=10,
        use_exponential_backoff=True,
        min_timeout=1,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.depth == 2
    assert result.verified is True


def test_min_timeout_css_state_gate_count(
    repetition_code_check_matrix: CheckMatrix,
) -> None:
    """Exponential-backoff finds optimal gate count for a CSS state."""
    result = synthesize_isometry_exact(
        target=repetition_code_check_matrix,
        target_kind=TargetKind.CSS_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=10,
        timeout=10,
        use_exponential_backoff=True,
        min_timeout=1,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert isinstance(result.circuit, CNOTCircuit)
    assert result.verified is True
    assert verify_css_state(result.circuit, repetition_code_check_matrix)


def test_min_timeout_css_isometry_gate_count(
    css_isometry_4q: tuple[CheckMatrix, CheckMatrix, CheckMatrix],
) -> None:
    """Exponential-backoff finds a valid circuit for a CSS isometry."""
    checks, x_logicals, _z_logicals = css_isometry_4q

    result = synthesize_isometry_exact(
        target=checks,
        target_kind=TargetKind.CSS_ISOMETRY,
        objective=Objective.GATE_COUNT,
        x_logicals=x_logicals,
        lower_bound=0,
        upper_bound=10,
        timeout=10,
        use_exponential_backoff=True,
        min_timeout=1,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.verified is True
    assert isinstance(result.circuit, CNOTCircuit)
    assert verify_css_isometry(result.circuit, checks, x_logicals, k=2)


def test_min_timeout_unsat_when_bounds_insufficient(
    bell_state: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
) -> None:
    """Exponential-backoff returns UNSAT when upper_bound is too small."""
    stabilizers, _x_logicals, _z_logicals = bell_state

    result = synthesize_isometry_exact(
        target=stabilizers,
        target_kind=TargetKind.STABILIZER_STATE,
        objective=Objective.GATE_COUNT,
        lower_bound=0,
        upper_bound=1,
        timeout=10,
        use_exponential_backoff=True,
        min_timeout=1,
    )

    assert result.status == SynthesisStatus.UNSAT
    assert result.circuit is None


class _TimedOutSolver:
    """Stand-in for a solver whose check ran into its timeout."""

    @staticmethod
    def reason_unknown() -> str:
        return "timeout"


def _time_out_bound_one(monkeypatch: pytest.MonkeyPatch, max_timeout_for_timeout: int) -> None:
    """Let the solver time out at bound 1 for every per-bound budget below ``max_timeout_for_timeout`` seconds."""
    solve_bound = search._solve_bound  # ruff: ignore[private-member-access]

    def fake_solve_bound(
        encoding: SynthesisEncoding, target: StabilizerTableau | CheckMatrix, k: int, bound: int, timeout_s: int
    ) -> tuple[z3.CheckSatResult, z3.Solver | _TimedOutSolver]:
        if bound == 1 and timeout_s < max_timeout_for_timeout:
            return z3.unknown, _TimedOutSolver()
        return solve_bound(encoding, target, k, bound, timeout_s)

    monkeypatch.setattr(search, "_solve_bound", fake_solve_bound)


@pytest.mark.parametrize(
    ("max_timeout_for_timeout", "expected_gate_count", "expected_proven_optimal"),
    [
        # Bound 1 times out in the ascending phase only, so the descent finds the 1-gate circuit.
        (8, 1, True),
        # Bound 1 always times out, so nothing proves the 3-gate circuit optimal.
        (9, 3, False),
    ],
)
def test_backoff_optimality_with_gate_count_parity_gap(
    hadamard_unitary: tuple[StabilizerTableau, StabilizerTableau, StabilizerTableau],
    monkeypatch: pytest.MonkeyPatch,
    max_timeout_for_timeout: int,
    expected_gate_count: int,
    expected_proven_optimal: bool,
) -> None:
    """Test the descent of the exponential-backoff search when the gate-count encoding is not monotone.

    The gate-count encoding puts a gate in every slot. A Hadamard gate on one qubit therefore has a
    solution at bounds 1 and 3, but not at bound 2. A proof that bound 2 is UNSAT does not prove that
    bound 1 is UNSAT.
    """
    _time_out_bound_one(monkeypatch, max_timeout_for_timeout)
    stabilizers, x_logicals, z_logicals = hadamard_unitary

    result = synthesize_isometry_exact(
        stabilizers,
        TargetKind.CLIFFORD_UNITARY,
        Objective.GATE_COUNT,
        lower_bound=1,
        upper_bound=3,
        x_logicals=x_logicals,
        z_logicals=z_logicals,
        use_exponential_backoff=True,
        min_timeout=1,
        timeout=8,
    )

    assert result.status == SynthesisStatus.SUCCESS
    assert result.gate_count == expected_gate_count
    assert result.proven_optimal is expected_proven_optimal
