# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test synthesis and simulation of deterministic FT state preparation circuits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import stim

from mqt.qecc import CSSCode
from mqt.qecc.circuit_synthesis import (
    CNOTCircuit,
    DeterministicVerification,
    DeterministicVerificationHelper,
    FaultyStatePrepCircuit,
    heuristic_prep_circuit,
    state_prep_det,
)
from mqt.qecc.circuit_synthesis.faults import PureFaultSet
from mqt.qecc.codes import RotatedSurfaceCode, SquareOctagonColorCode

from .utils import in_span

try:
    from qsample import noise  # ty: ignore[import-not-found]

    from mqt.qecc.circuit_synthesis.simulation_det import NoisyDFTStatePrepSimulator

    HAS_QSAMPLE = True
except ImportError:
    HAS_QSAMPLE = False

if TYPE_CHECKING:
    import numpy.typing as npt


# Simulation parameters

if HAS_QSAMPLE:
    err_params = {"q": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1]}
    err_model = noise.E1_1
    shots_dss = 4000
    p_max = {"q": 0.01}
    L = 3


@pytest.fixture(scope="module")
def steane_code_sp_plus() -> FaultyStatePrepCircuit:
    """Return a non-ft state preparation circuit for the Steane code."""
    steane_code = CSSCode.from_code_name("Steane")
    sp_circ = FaultyStatePrepCircuit(
        CNOTCircuit.from_stim_circuit(
            stim.Circuit(
                """R 0 1 3
        RX 2 4 5 6
        CX 5 3 2 0 6 5 4 3 0 1 6 2 5 1 4 0"""
            )
        ),
        steane_code.x_distance // 2,
        steane_code.z_distance // 2,
    )
    sp_circ.compute_fault_sets()
    return sp_circ


@pytest.fixture(scope="module")
def verified_steane_data(
    steane_code_sp_plus: FaultyStatePrepCircuit,
) -> tuple[DeterministicVerification, DeterministicVerification, DeterministicVerification, DeterministicVerification]:
    """Prepare the solutions once, but make no assertions here."""
    verify_helper = DeterministicVerificationHelper(steane_code_sp_plus)
    verify_z_opt, verify_x_opt = verify_helper.get_solution()
    verify_z_global, verify_x_global = verify_helper.get_global_solution()
    return verify_z_opt, verify_x_opt, verify_z_global, verify_x_global


@pytest.fixture(scope="module")
def surface_code_sp_zero() -> FaultyStatePrepCircuit:
    """Return a non-ft state preparation circuit for the d=3 rotated surface code."""
    surface_code = RotatedSurfaceCode(3)
    sp_circ = FaultyStatePrepCircuit(
        CNOTCircuit.from_stim_circuit(
            stim.Circuit(
                """R 1 3 4 7 8
                RX 0 2 5 6
                CX 5 8 0 4 5 7 0 3 7 4 6 3 2 5 0 1"""
            )
        ),
        surface_code.x_distance // 2,
        surface_code.z_distance // 2,
    )
    sp_circ.compute_fault_sets()
    return sp_circ


@pytest.fixture(scope="module")
def verified_surface_data(
    surface_code_sp_zero: FaultyStatePrepCircuit,
) -> tuple[DeterministicVerification, DeterministicVerification, DeterministicVerification, DeterministicVerification]:
    """Prepare the solutions once, but make no assertions here."""
    verify_helper = DeterministicVerificationHelper(surface_code_sp_zero)
    verify_x_opt, verify_z_opt = verify_helper.get_solution()
    verify_x_global, verify_z_global = verify_helper.get_global_solution()
    return verify_x_opt, verify_z_opt, verify_x_global, verify_z_global


@pytest.fixture(scope="module")
def css_11_1_3_code_sp() -> FaultyStatePrepCircuit:
    """Return a non-ft state preparation circuit for the 11_1_3 code."""
    check_matrix = np.array([
        [1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0],
        [0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        [0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0],
        [0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1],
    ])
    code = CSSCode(Hx=check_matrix, Hz=check_matrix, distance=3)
    sp_circ = FaultyStatePrepCircuit(
        CNOTCircuit.from_stim_circuit(
            stim.Circuit(
                """R 5 6 7 8 9 10
                RX 0 1 2 3 4
                CX 4 10 3 8 4 7 1 8 4 6 2 8 1 7 3 6 2 9 1 10 0 8 7 5 1 6 0 7 10 9 8 5"""
            )
        ),
        code.x_distance // 2,
        code.z_distance // 2,
    )
    sp_circ.compute_fault_sets()
    return sp_circ


@pytest.fixture(scope="module")
def verified_11_1_3_data(
    css_11_1_3_code_sp: FaultyStatePrepCircuit,
) -> tuple[DeterministicVerification, DeterministicVerification]:
    """Run deterministic verification once, return X/Z verification circuits."""
    verify_helper = DeterministicVerificationHelper(css_11_1_3_code_sp)
    verify_x, verify_z = verify_helper.get_solution(min_timeout=3)
    return verify_x, verify_z


def assert_statistics(
    verify: DeterministicVerification,
    num_ancillas_verification: int,
    num_cnots_verification: int,
    num_ancillas_correction: int,
    num_cnots_correction: int,
    num_ancillas_hooks: int = 0,
    num_cnots_hooks: int = 0,
    num_ancillas_hook_corrections: int = 0,
    num_cnots_hook_corrections: int | list[int] = 0,
) -> None:
    """Assert that the statistics of a deterministic verification are correct."""
    assert verify.num_ancillas_verification() <= num_ancillas_verification
    assert verify.num_cnots_verification() <= num_cnots_verification
    assert verify.num_ancillas_correction() <= num_ancillas_correction
    assert verify.num_cnots_correction() <= num_cnots_correction
    assert verify.num_ancillas_hooks() <= num_ancillas_hooks
    assert verify.num_cnots_hooks() <= num_cnots_hooks
    assert verify.num_ancillas_hook_corrections() <= num_ancillas_hook_corrections
    if isinstance(num_cnots_hook_corrections, list):
        assert verify.num_cnots_hook_corrections() in num_cnots_hook_corrections
    else:
        assert verify.num_cnots_hook_corrections() == num_cnots_hook_corrections


def assert_stabs(verify: DeterministicVerification, code: CSSCode, z_stabs: bool) -> None:
    """Assert that the measurement stabs of a deterministic verification are correct."""
    checks = np.vstack((code.Hz, code.Lz))
    checks_other = np.vstack((code.Hx, code.Lx))
    if not z_stabs:
        checks, checks_other = checks_other, checks

    for stab in verify.stabs:
        assert in_span(checks, stab)
    for correction in verify.det_correction.values():
        stabs, _ = correction
        for stab in stabs:
            assert in_span(checks, stab)
    for hook in verify.hook_corrections:
        if not hook:
            continue
        for correction in hook.values():
            stabs, _ = correction
            for stab in stabs:
                assert in_span(checks_other, stab)


def assert_scaling(simulation_results: list[npt.NDArray[np.float64]]) -> None:
    """Assert that the logical error rates scales approximately quadratically."""
    dss_upper_bound = simulation_results[-2]
    x = np.log10(err_params["q"])
    y = np.log10(dss_upper_bound)
    m = np.diff(y) / np.diff(x)
    assert np.average(m[:3]) > 1.3


# def test_11_1_3_det_verification_correctness(
#     verified_11_1_3_data: tuple[DeterministicVerification, DeterministicVerification],
#     css_11_1_3_code_sp: FaultyStatePrepCircuit,
# ) -> None:
#     """Test correctness of deterministic verification circuit for 11_1_3 code."""
#     verify_x, verify_z = verified_11_1_3_data

#     # Check X-verification
#     assert_statistics(verify_x, 2, 9, 4, 14, 1, 2, 1, [0, 4])
#     assert_stabs(verify_x, css_11_1_3_code_sp.circ.get_code(), z_stabs=True)

#     # Check Z-verification
#     assert_statistics(verify_z, 2, 8, 3, 4, 3, 4, 2, [0, 4])
#     assert_stabs(verify_z, css_11_1_3_code_sp.circ.get_code(), z_stabs=False)


# @pytest.mark.skipif(not HAS_QSAMPLE, reason="Requires 'qsample' to be installed.")
# def test_11_1_3_det_simulation(
#     verified_11_1_3_data: tuple[DeterministicVerification, DeterministicVerification],
#     css_11_1_3_code_sp: FaultyStatePrepCircuit,
# ) -> None:
#     """Test simulated logical error rate for deterministic 11_1_3 state preparation."""
#     verify_x, verify_z = verified_11_1_3_data
#     check_matrix = np.array([
#         [1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0],
#         [0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1],
#         [0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0],
#         [0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0],
#         [0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1],
#     ])
#     code = CSSCode(check_matrix, check_matrix, 3)
#     simulator = NoisyDFTStatePrepSimulator(
#         css_11_1_3_code_sp.circ.to_qiskit_circuit(remove_resets=True), (verify_x, verify_z), code, err_model
#     )
#     simulation_results = simulator.dss_logical_error_rates(err_params, p_max, L, shots_dss)
#     assert_scaling(simulation_results)


def test_steane_det_verification(
    verified_steane_data: tuple[
        DeterministicVerification, DeterministicVerification, DeterministicVerification, DeterministicVerification
    ],
    steane_code_sp_plus: FaultyStatePrepCircuit,
) -> None:
    """Test correctness of deterministic verification circuit for the Steane code."""
    verify_x_opt, verify_z_opt, verify_x_global, verify_z_global = verified_steane_data

    for verify_x, verify_z in zip((verify_x_opt, verify_x_global), (verify_z_opt, verify_z_global), strict=False):
        assert_statistics(verify_z, 1, 3, 1, 3, 0, 0)
        assert_stabs(verify_z, steane_code_sp_plus.circ.get_code(), z_stabs=False)
        assert verify_x.num_ancillas_total() == 0
        assert verify_x.num_cnots_total() == 0


@pytest.mark.skipif(not HAS_QSAMPLE, reason="Requires 'qsample' to be installed.")
def test_steane_det_simulation(
    verified_steane_data: tuple[
        DeterministicVerification, DeterministicVerification, DeterministicVerification, DeterministicVerification
    ],
    steane_code_sp_plus: FaultyStatePrepCircuit,
) -> None:
    """Test simulated logical error rate for deterministic Steane state preparation."""
    verify_x_opt, verify_z_opt, verify_x_global, verify_z_global = verified_steane_data

    code = CSSCode.from_code_name("Steane")
    for verify_x, verify_z in zip((verify_x_opt, verify_x_global), (verify_z_opt, verify_z_global), strict=False):
        simulator = NoisyDFTStatePrepSimulator(
            steane_code_sp_plus.circ.to_qiskit_circuit(), (verify_z, verify_x), code, err_model, False
        )
        simulation_results = simulator.dss_logical_error_rates(err_params, p_max, L, shots_dss)
        assert_scaling(simulation_results)


def test_surface_det_verification(
    verified_surface_data: tuple[
        DeterministicVerification, DeterministicVerification, DeterministicVerification, DeterministicVerification
    ],
    surface_code_sp_zero: FaultyStatePrepCircuit,
) -> None:
    """Test correctness of deterministic verification circuit for the d=3 rotated surface code."""
    verify_x_opt, verify_z_opt, verify_x_global, verify_z_global = verified_surface_data

    for verify_x, verify_z in zip((verify_x_opt, verify_x_global), (verify_z_opt, verify_z_global), strict=False):
        assert_statistics(verify_x, 1, 3, 1, 3)
        assert_stabs(verify_x, surface_code_sp_zero.circ.get_code(), z_stabs=True)
        assert verify_z.num_ancillas_total() == 0
        assert verify_z.num_cnots_total() == 0


@pytest.mark.skipif(not HAS_QSAMPLE, reason="Requires 'qsample' to be installed.")
def test_surface_det_simulation(
    verified_surface_data: tuple[
        DeterministicVerification, DeterministicVerification, DeterministicVerification, DeterministicVerification
    ],
    surface_code_sp_zero: FaultyStatePrepCircuit,
) -> None:
    """Test simulated logical error rate for deterministic Steane state preparation."""
    verify_x_opt, verify_z_opt, verify_x_global, verify_z_global = verified_surface_data

    code = RotatedSurfaceCode(3)
    for verify_x, verify_z in zip((verify_x_opt, verify_x_global), (verify_z_opt, verify_z_global), strict=False):
        simulator = NoisyDFTStatePrepSimulator(
            surface_code_sp_zero.circ.to_qiskit_circuit(), (verify_x, verify_z), code, err_model, True
        )
        simulation_results = simulator.dss_logical_error_rates(err_params, p_max, L, shots_dss)
        assert_scaling(simulation_results)


def test_use_optimal_verification_false_does_not_run_the_gate_optimal_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """With use_optimal_verification=False, the helper uses only heuristic verification stabilizers."""
    sp_circ = heuristic_prep_circuit(CSSCode.from_code_name("Steane"))

    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "gate-optimal search was used"
        raise AssertionError(msg)

    monkeypatch.setattr(state_prep_det, "all_gate_optimal_verification_stabilizers", fail)
    helper = DeterministicVerificationHelper(sp_circ, use_optimal_verification=False)
    layer_1, _ = helper.get_solution(max_timeout=5)
    assert layer_1.stabs


@pytest.mark.parametrize(("max_x_errors", "max_z_errors"), [(3, 1), (1, 3), (3, 3)])
def test_helper_rejects_codes_with_distance_six_or_more(max_x_errors: int, max_z_errors: int) -> None:
    """The helper verifies only single faults, so it rejects circuits for codes with distance 6 or more."""
    sp_circ = heuristic_prep_circuit(CSSCode.from_code_name("Steane"))
    sp_circ.set_max_errors(max_x_errors, max_z_errors)
    with pytest.raises(ValueError, match="distance 3 or 4"):
        DeterministicVerificationHelper(sp_circ)


@pytest.mark.parametrize("prep", ["prep_function", "explicit_distances"])
def test_helper_rejects_distance_five_code(prep: str) -> None:
    """A distance-5 code also gives max_x_errors = max_z_errors = 2, so the helper checks the stored distance."""
    code = SquareOctagonColorCode(5)
    if prep == "prep_function":
        sp_circ = heuristic_prep_circuit(code)
    else:
        sp_circ = FaultyStatePrepCircuit(
            heuristic_prep_circuit(code).circ, 2, 2, x_distance=code.x_distance, z_distance=code.z_distance
        )
    assert (sp_circ.x_distance, sp_circ.z_distance) == (5, 5)
    with pytest.raises(ValueError, match="distance 3 or 4"):
        DeterministicVerificationHelper(sp_circ)


def test_helper_accepts_distance_four_code() -> None:
    """The state preparation of a distance-4 code sets max_x_errors and max_z_errors to 2, which the helper accepts."""
    sp_circ = heuristic_prep_circuit(CSSCode.from_code_name("Carbon"))
    assert (sp_circ.max_x_errors, sp_circ.max_z_errors) == (2, 2)
    DeterministicVerificationHelper(sp_circ)


def test_get_solution_uses_constructor_mode_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit mode applies to one call. Later calls without a mode use the constructor value again."""
    sp_circ = heuristic_prep_circuit(CSSCode.from_code_name("Steane"))
    helper = DeterministicVerificationHelper(sp_circ, use_optimal_verification=False)
    helper.get_solution(max_timeout=60, use_optimal_verification=True)

    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "gate-optimal search was used"
        raise AssertionError(msg)

    monkeypatch.setattr(state_prep_det, "all_gate_optimal_verification_stabilizers", fail)
    helper.get_solution(max_timeout=5)


def test_hook_propagation_solutions_are_recomputed() -> None:
    """Each computation of hook propagation solutions drops the solutions of an earlier computation."""
    helper = DeterministicVerificationHelper(heuristic_prep_circuit(CSSCode.from_code_name("Steane")))
    sentinel = (DeterministicVerification([], {}), DeterministicVerification([], {}))
    helper._hook_propagation_solutions.append(sentinel)  # ruff:ignore[private-member-access]
    helper._compute_hook_propagation_solutions(max_timeout=5)  # ruff:ignore[private-member-access]
    assert sentinel not in helper._hook_propagation_solutions  # ruff:ignore[private-member-access]


@pytest.mark.parametrize(
    "error",
    [
        [1, 1, 1, 1, 0, 0, 0],  # stabilizer
        [1, 1, 1, 0, 0, 0, 0],  # stabilizer times a single-qubit error
        [0, 0, 0, 0, 0, 0, 1],  # single-qubit error
    ],
)
def test_hook_errors_equivalent_to_weight_at_most_one_are_trivial(error: list[int]) -> None:
    """A hook error that is a stabilizer times an error of weight at most 1 is trivial."""
    stabs = np.array([[1, 1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
    hook_errors = PureFaultSet.from_fault_array(np.array([error], dtype=np.int8))
    assert DeterministicVerificationHelper._trivial_hook_errors(hook_errors, stabs)  # ruff:ignore[private-member-access]


def test_hook_error_of_weight_two_is_not_trivial() -> None:
    """A hook error that is not equivalent to an error of weight at most 1 is not trivial."""
    stabs = np.array([[1, 1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
    hook_errors = PureFaultSet.from_fault_array(np.array([[0, 0, 0, 0, 0, 1, 1]], dtype=np.int8))
    assert not DeterministicVerificationHelper._trivial_hook_errors(hook_errors, stabs)  # ruff:ignore[private-member-access]
