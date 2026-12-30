# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test single shot simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.special import expit

from mqt.qecc import CSSCode
from mqt.qecc.analog_information_decoding.simulators import simulation
from mqt.qecc.analog_information_decoding.simulators.simulation import SingleShotSimulator
from mqt.qecc.analog_information_decoding.utils.simulation_utils import (
    build_single_stage_pcm,
    error_channel_setup,
    get_sigma_from_syndr_er,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

from mqt.qecc.analog_information_decoding.utils.data_utils import BpParams


@pytest.fixture
def code_params() -> dict[str, int]:
    """Fixture for code params."""
    return {"n": 7, "k": 1, "d": 3}


@pytest.fixture
def mcm() -> NDArray[np.int32]:
    """Fixture for meta check matrix."""
    return np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]]).astype(np.int32)


@pytest.fixture
def pcm() -> NDArray[np.int32]:
    """Fixture for parity check matrix."""
    return np.array([[1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 1, 1, 1]]).astype(np.int32)


@pytest.fixture
def bias() -> NDArray[np.float64]:
    """Fixture for x,y,z bias vector."""
    return np.array([1.0, 1.0, 1.0])


@pytest.fixture
def error_rate() -> float:
    """Fixture for error rate."""
    return 0.1


@pytest.fixture
def single_stage_analog_simulator(
    error_rate: float,
    pcm: NDArray[np.int32],
    mcm: NDArray[np.int32],
    code_params: dict[str, int],
    bias: NDArray[np.float64],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> SingleShotSimulator:
    """Fixture for single stage analog single shot simulator.

    The simulator writes its results below the current directory, so the fixture changes to a temporary directory.
    """
    monkeypatch.chdir(tmp_path)
    return SingleShotSimulator(
        codename="test",
        per=error_rate,
        ser=error_rate,
        single_stage=True,
        seed=666,
        bias=bias,
        x_meta=True,
        z_meta=False,
        sus_th_depth=1,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        analog_info=False,
        analog_tg=True,
        hx=pcm,
        hz=pcm,
        mx=mcm,
        mz=None,
        lx=None,
        lz=None,
        code_params=code_params,
    )


@pytest.fixture
def two_stage_simulator(
    error_rate: float,
    pcm: NDArray[np.int32],
    mcm: NDArray[np.int32],
    code_params: dict[str, int],
    bias: NDArray[np.float64],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> SingleShotSimulator:
    """Fixture for hard syndrome two stage simulator.

    The simulator writes its results below the current directory, so the fixture changes to a temporary directory.
    """
    monkeypatch.chdir(tmp_path)
    return SingleShotSimulator(
        codename="test",
        per=error_rate,
        ser=error_rate,
        single_stage=False,
        seed=666,
        bias=bias,
        x_meta=True,
        z_meta=False,
        sus_th_depth=1,
        bp_params=BpParams(
            osd_order=0, osd_method="osd0", schedule="serial", serial_schedule_order=[6, 5, 4, 3, 2, 1, 0]
        ),
        analog_info=False,
        analog_tg=False,
        hx=pcm,
        hz=pcm,
        mx=mcm,
        mz=None,
        lx=None,
        lz=None,
        code_params=code_params,
    )


def test_analog_ss_simulator_setup(
    error_rate: float,
    bias: NDArray[np.float64],
    pcm: NDArray[np.int32],
    mcm: NDArray[np.int32],
    single_stage_analog_simulator: SingleShotSimulator,
) -> None:
    """Test the initialization of error channels the simulator."""
    chnl = error_channel_setup(error_rate, bias, pcm.shape[0])
    expected_x_syndr_chnl = chnl[0] + chnl[1]
    expected_z_syndr_chnl = chnl[2] + chnl[1]
    assert np.allclose(expected_x_syndr_chnl, single_stage_analog_simulator.x_syndr_error_channel)
    assert np.allclose(expected_z_syndr_chnl, single_stage_analog_simulator.z_syndr_error_channel)
    assert single_stage_analog_simulator.sigma_x == get_sigma_from_syndr_er(expected_x_syndr_chnl[0])
    assert single_stage_analog_simulator.sigma_z == get_sigma_from_syndr_er(expected_z_syndr_chnl[0])
    assert np.array_equal(
        single_stage_analog_simulator.x_apcm, np.hstack([pcm, np.identity(pcm.shape[0], dtype=np.int32)])
    )
    assert single_stage_analog_simulator.x_meta is True
    assert single_stage_analog_simulator.ss_x_pcm is not None
    assert np.array_equal(single_stage_analog_simulator.ss_x_pcm, build_single_stage_pcm(pcm, mcm))


def test_single_stage_initialization(single_stage_analog_simulator: SingleShotSimulator) -> None:
    """Test single stage single shot simulation initialization."""
    res = single_stage_analog_simulator._single_sample()  # ruff:ignore[private-member-access]
    assert res[0] is not None
    assert res[1] is not None


def test_two_stage_initialization_with_serial_order(two_stage_simulator: SingleShotSimulator) -> None:
    """A serial order over the data qubits works with both syndrome and meta checks."""
    res = two_stage_simulator._two_stage_decoding(  # ruff:ignore[private-member-access]
        z_syndrome_w_err=np.array([0, 0, 0]), x_syndrome_w_err=np.array([0, 0, 0])
    )
    assert np.array_equal(res[0], np.array([0, 0, 0, 0, 0, 0, 0]))
    assert np.array_equal(res[1], np.array([0, 0, 0, 0, 0, 0, 0]))


def test_single_sample(single_stage_analog_simulator: SingleShotSimulator) -> None:
    """Test single sample overall."""
    res = single_stage_analog_simulator.run(1)
    assert res is not None
    assert res["pers"] == pytest.approx(0.1)
    assert res["code_N"] == 7
    assert res["x_ler"] is not None
    assert res["x_wer"] is not None
    assert res["z_wer"] is not None
    assert res["z_ler"] is not None
    assert res["x_success_cnt"] is not None
    assert res["z_success_cnt"] is not None


@pytest.fixture
def toric_code_checks() -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Check matrices of the distance-3 toric code, a hypergraph product of two cyclic repetition codes.

    Hx differs from Hz, so a check that swaps them gives wrong results.
    """
    h = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.int32)
    eye = np.eye(3, dtype=np.int32)
    hx = np.hstack([np.kron(h, eye), np.kron(eye, h.T)]) % 2
    hz = np.hstack([np.kron(eye, h), np.kron(h.T, eye)]) % 2
    return hx, hz


def _two_stage_simulator_without_logicals(
    hx: NDArray[np.int32], hz: NDArray[np.int32], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> SingleShotSimulator:
    monkeypatch.chdir(tmp_path)
    return SingleShotSimulator(
        codename="toric3",
        per=0.05,
        ser=0.0,
        single_stage=False,
        seed=1,
        bias=np.array([1.0, 1.0, 1.0]),
        x_meta=False,
        z_meta=False,
        sus_th_depth=0,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        hx=hx,
        hz=hz,
        mx=None,
        mz=None,
        lx=None,
        lz=None,
        code_params={"n": hx.shape[1], "k": 2},
    )


def _fixed_errors(monkeypatch: pytest.MonkeyPatch, x_err: NDArray[np.int32], z_err: NDArray[np.int32]) -> None:
    """Make every sampled data error equal to X_ERR and Z_ERR."""
    monkeypatch.setattr(
        simulation,
        "generate_err",
        lambda nr_qubits, channel_probs, residual_err, rng: (x_err.copy(), z_err.copy()),  # ruff: ignore[unused-lambda-parameter]
    )


@pytest.mark.parametrize("pauli", ["X", "Z"])
def test_corrected_error_is_not_logical_without_logicals(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]],
    pauli: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without logical operators, a single-qubit error that the decoder corrects is not a logical error."""
    hx, hz = toric_code_checks
    sim = _two_stage_simulator_without_logicals(hx, hz, tmp_path, monkeypatch)
    single = np.zeros(hx.shape[1], dtype=np.int32)
    single[0] = 1
    none = np.zeros(hx.shape[1], dtype=np.int32)
    _fixed_errors(monkeypatch, *((single, none) if pauli == "X" else (none, single)))

    assert sim._single_sample() == (False, False)  # ruff: ignore[private-member-access]


@pytest.mark.parametrize("pauli", ["X", "Z"])
def test_logical_error_is_detected_without_logicals(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]],
    pauli: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without logical operators, an error equal to a logical operator counts as a logical error of its type."""
    hx, hz = toric_code_checks
    sim = _two_stage_simulator_without_logicals(hx, hz, tmp_path, monkeypatch)
    code = CSSCode(hx.astype(np.int8), hz.astype(np.int8))
    none = np.zeros(hx.shape[1], dtype=np.int32)
    if pauli == "X":
        _fixed_errors(monkeypatch, code.Lx[0].astype(np.int32), none)
        expected = (True, False)
    else:
        _fixed_errors(monkeypatch, none, code.Lz[0].astype(np.int32))
        expected = (False, True)

    assert sim._single_sample() == expected  # ruff: ignore[private-member-access]


@pytest.mark.parametrize("pauli", ["X", "Z"])
def test_stabilizer_error_is_not_logical_without_logicals(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]],
    pauli: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without logical operators, an error equal to a stabilizer of its own type is not a logical error.

    An X stabilizer lies in the row space of Hx but not of Hz, so this test fails if the check uses the wrong matrix.
    """
    hx, hz = toric_code_checks
    sim = _two_stage_simulator_without_logicals(hx, hz, tmp_path, monkeypatch)
    none = np.zeros(hx.shape[1], dtype=np.int32)
    _fixed_errors(monkeypatch, *((hx[0].copy(), none) if pauli == "X" else (none, hz[0].copy())))

    assert sim._single_sample() == (False, False)  # ruff: ignore[private-member-access]


def test_two_stage_analog_tg_uses_channel_of_error_type(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-stage analog Tanner graph decoding uses the X+Y channel for X errors and the Z+Y channel for Z errors.

    The noise is biased towards X errors, so the two channels differ. The decoder thresholds the analog syndrome, so a
    syndrome with only positive values gives no correction.
    """
    monkeypatch.chdir(tmp_path)
    hx, hz = toric_code_checks
    n = hx.shape[1]
    sim = SingleShotSimulator(
        codename="toric3",
        per=0.05,
        ser=0.05,
        single_stage=False,
        seed=1,
        bias=np.array([10.0, 1.0, 1.0]),
        x_meta=False,
        z_meta=False,
        sus_th_depth=1,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        code_params={"n": n, "k": 2},
        hx=hx,
        hz=hz,
        mx=None,
        mz=None,
        lx=None,
        lz=None,
        analog_tg=True,
    )
    x_channel = sim.x_bit_err_channel + sim.y_bit_err_channel
    z_channel = sim.z_bit_err_channel + sim.y_bit_err_channel
    assert not np.allclose(x_channel, z_channel)

    # All checks are satisfied, in the {-1, +1} notation of the analog syndrome with Gaussian noise.
    noisy_satisfied = [1.0, 0.4, 1.3]
    x_decoded, z_decoded = sim._two_stage_decoding(  # ruff:ignore[private-member-access]
        x_syndrome_w_err=np.resize(noisy_satisfied, hz.shape[0]),
        z_syndrome_w_err=np.resize(noisy_satisfied, hx.shape[0]),
    )

    assert not np.any(x_decoded)
    assert not np.any(z_decoded)

    assert sim.x_abpd is not None
    assert sim.z_abpd is not None
    assert np.allclose(expit(-sim.x_abpd.log_prob_ratios[:n]), x_channel)
    assert np.allclose(expit(-sim.z_abpd.log_prob_ratios[:n]), z_channel)


@pytest.mark.parametrize("single_stage", [True, False])
def test_analog_tg_without_syndrome_noise(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]],
    single_stage: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Analog Tanner graph decoding without syndrome noise gives no correction for a zero syndrome."""
    monkeypatch.chdir(tmp_path)
    hx, hz = toric_code_checks
    sim = SingleShotSimulator(
        codename="toric3",
        per=0.05,
        ser=0.0,
        single_stage=single_stage,
        seed=1,
        bias=np.array([1.0, 1.0, 1.0]),
        x_meta=False,
        z_meta=False,
        sus_th_depth=1,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        code_params={"n": hx.shape[1], "k": 2},
        hx=hx,
        hz=hz,
        mx=None,
        mz=None,
        lx=None,
        lz=None,
        analog_tg=True,
    )
    x_syndrome_w_err, z_syndrome_w_err = sim._get_noisy_syndrome(  # ruff:ignore[private-member-access]
        x_syndrome=np.zeros(hz.shape[0], dtype=np.int32), z_syndrome=np.zeros(hx.shape[0], dtype=np.int32)
    )
    decode = sim._single_stage_decoding if single_stage else sim._two_stage_decoding  # ruff:ignore[private-member-access]
    x_decoded, z_decoded = decode(x_syndrome_w_err, z_syndrome_w_err)

    assert not np.any(x_decoded)
    assert not np.any(z_decoded)


def test_analog_info_is_rejected(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The simulator rejects analog_info, because MQT QECC has no soft-information decoder for it."""
    monkeypatch.chdir(tmp_path)
    hx, hz = toric_code_checks
    with pytest.raises(NotImplementedError, match="analog_tg=True"):
        SingleShotSimulator(
            codename="toric3",
            per=0.05,
            ser=0.05,
            single_stage=True,
            seed=1,
            bias=np.array([1.0, 1.0, 1.0]),
            x_meta=False,
            z_meta=False,
            sus_th_depth=1,
            bp_params=BpParams(osd_order=0, osd_method="osd0"),
            code_params={"n": hx.shape[1], "k": 2},
            hx=hx,
            hz=hz,
            mx=None,
            mz=None,
            lx=None,
            lz=None,
            analog_info=True,
        )
    assert not any(tmp_path.iterdir())


def test_run_writes_result_file(single_stage_analog_simulator: SingleShotSimulator) -> None:
    """The simulator writes its results, with the error bias as a list, to a JSON file."""
    single_stage_analog_simulator.run(2)
    assert single_stage_analog_simulator.outfile is not None
    data = json.loads(Path(single_stage_analog_simulator.outfile).read_text(encoding="utf-8"))
    assert data["nr_runs"] == 2
    assert data["bias"] == [1.0, 1.0, 1.0]


def test_constructor_writes_no_file(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The simulator creates its result file at the first save, not on construction."""
    hx, hz = toric_code_checks
    sim = _two_stage_simulator_without_logicals(hx, hz, tmp_path, monkeypatch)
    assert sim.outfile is None
    assert not any(tmp_path.iterdir())


def _hard_syndrome_simulator(
    hx: NDArray[np.int32],
    hz: NDArray[np.int32],
    single_stage: bool,
    seed: int = 1,
    with_meta: bool = False,
    per: float = 0.05,
) -> SingleShotSimulator:
    # Each qubit belongs to two X checks, so the product of all X checks is the identity.
    mx = np.ones((1, hx.shape[0]), dtype=np.int32) if with_meta else None
    return SingleShotSimulator(
        codename="toric3",
        per=per,
        ser=0.05,
        single_stage=single_stage,
        seed=seed,
        bias=np.array([1.0, 1.0, 1.0]),
        x_meta=with_meta,
        z_meta=False,
        sus_th_depth=2,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        hx=hx,
        hz=hz,
        mx=mx,
        mz=None,
        lx=None,
        lz=None,
        code_params={"n": hx.shape[1], "k": 2},
    )


@pytest.mark.parametrize("single_stage", [True, False])
@pytest.mark.parametrize("with_meta", [True, False])
def test_hard_syndrome_sample(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]],
    single_stage: bool,
    with_meta: bool,
) -> None:
    """Decoding with hard syndrome noise needs no standard deviation of analog syndrome noise."""
    sim = _hard_syndrome_simulator(*toric_code_checks, single_stage=single_stage, with_meta=with_meta)
    x_fail, z_fail = sim._single_sample()  # ruff:ignore[private-member-access]
    assert isinstance(x_fail, bool)
    assert isinstance(z_fail, bool)


@pytest.mark.parametrize("single_stage", [True, False])
@pytest.mark.parametrize(("per", "weight", "with_meta"), [(0.05, 1, False), (0.0, 3, False), (0.0, 3, True)])
def test_hard_syndrome_error_gives_no_data_correction(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]],
    single_stage: bool,
    per: float,
    weight: int,
    with_meta: bool,
) -> None:
    """A lone violated toric check or three violations without data noise require no data correction."""
    hx, hz = toric_code_checks
    sim = _hard_syndrome_simulator(hx, hz, single_stage=single_stage, per=per, with_meta=with_meta)
    decode = sim._single_stage_decoding if single_stage else sim._two_stage_decoding  # ruff:ignore[private-member-access]
    for start in range(hx.shape[0] - weight + 1):
        syndrome = np.zeros(hx.shape[0], dtype=np.int32)
        syndrome[start : start + weight] = 1
        x_decoded, z_decoded = decode(syndrome, syndrome)
        assert not x_decoded.any()
        assert not z_decoded.any()


def test_same_seed_gives_same_samples(
    toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two simulators with the same seed sample the same data errors."""
    sampled: list[NDArray[np.int32]] = []
    generate_err = simulation.generate_err

    def record(*args: object, **kwargs: object) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
        x_err, z_err = generate_err(*args, **kwargs)  # ty: ignore[invalid-argument-type]
        sampled.append(np.concatenate([x_err, z_err]))
        return x_err, z_err

    monkeypatch.setattr(simulation, "generate_err", record)
    samples = []
    for _ in range(2):
        sampled.clear()
        sim = _hard_syndrome_simulator(*toric_code_checks, single_stage=False, seed=7)
        for _ in range(10):
            sim._single_sample()  # ruff:ignore[private-member-access]
        samples.append(np.array(sampled))
    assert samples[0].any()
    assert np.array_equal(samples[0], samples[1])


def test_rejects_code_without_logical_qubits(toric_code_checks: tuple[NDArray[np.int32], NDArray[np.int32]]) -> None:
    """The word error rate divides by the number of logical qubits, so k=0 is rejected."""
    hx, hz = toric_code_checks
    with pytest.raises(ValueError, match="must be positive"):
        SingleShotSimulator(
            codename="toric3",
            per=0.05,
            ser=0.05,
            single_stage=False,
            seed=1,
            bias=np.array([1.0, 1.0, 1.0]),
            x_meta=False,
            z_meta=False,
            sus_th_depth=1,
            bp_params=BpParams(osd_order=0, osd_method="osd0"),
            hx=hx,
            hz=hz,
            mx=None,
            mz=None,
            lx=None,
            lz=None,
            code_params={"n": hx.shape[1], "k": 0},
        )
