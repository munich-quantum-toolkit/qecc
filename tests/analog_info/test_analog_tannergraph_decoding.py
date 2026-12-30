# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for analog Tannergraph decoder and simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy.special import expit

from mqt.qecc.analog_information_decoding.simulators import analog_tannergraph_decoding
from mqt.qecc.analog_information_decoding.simulators.analog_tannergraph_decoding import (
    AnalogTannergraphDecoder,
    AtdSimulator,
)
from mqt.qecc.analog_information_decoding.utils import simulation_utils
from mqt.qecc.analog_information_decoding.utils.data_utils import BpParams

if TYPE_CHECKING:
    from numpy.typing import NDArray


@pytest.fixture
def code_params() -> dict[str, int]:
    """Return code parameters."""
    return {"n": 7, "k": 3, "d": 2}


@pytest.fixture
def error_channel() -> NDArray[np.float64]:
    """Return error channel."""
    return np.full(7, 0.1)


@pytest.fixture
def pcm() -> NDArray[np.int32]:
    """Return parity check matrix."""
    return np.array([[1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 1, 1], [0, 0, 1, 0, 1, 0, 1]]).astype(np.int32)


@pytest.fixture
def atd(error_channel: NDArray[np.float64], pcm: NDArray[np.int32]) -> AnalogTannergraphDecoder:
    """Return distance of the hexagonal color code."""
    return AnalogTannergraphDecoder(
        pcm=pcm,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        error_channel=error_channel,
        sigma=0.1,
        ser=None,
    )


@pytest.fixture
def atd_simulator_sigma(pcm: NDArray[np.int32], code_params: dict[str, int]) -> AtdSimulator:
    """Return AtdSimulator using sigma to initialize syndrome channel."""
    return AtdSimulator(
        hx=pcm,
        hz=pcm,
        lx=np.array([1, 1, 1, 1, 1, 1, 1]),
        lz=np.array([1, 1, 1, 1, 1, 1, 1]),
        codename="test",
        data_err_rate=0.1,
        sigma=0.1,
        seed=666,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        decoding_method="atd",
        code_params=code_params,
    )


@pytest.fixture
def atd_simulator_ser(pcm: NDArray[np.int32], code_params: dict[str, int], tmp_path: Path) -> AtdSimulator:
    """Return AtdSimulator using error rate to initialize syndrome channel."""
    per = 0.1
    ser = 0.1
    return AtdSimulator(
        hx=pcm,
        hz=pcm,
        lx=np.array([1, 1, 1, 1, 1, 1, 1]),
        lz=np.array([1, 1, 1, 1, 1, 1, 1]),
        codename="test",
        data_err_rate=per,
        syndr_err_rate=ser,
        seed=666,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        decoding_method="atd",
        output_path=str(tmp_path / "results.json"),
        code_params=code_params,
    )


def test_set_analog_syndrome(atd: AnalogTannergraphDecoder, error_channel: NDArray[np.float64]) -> None:
    """Test initialization of decoder channel probs with analog syndrome."""
    analog_syndr = np.array([0.1, 0.1, 0.1])
    expected_virtual_inits = np.array([2.0611536181902108e-09, 2.0611536181902108e-09, 2.0611536181902108e-09])
    expected = np.hstack([error_channel, expected_virtual_inits])

    res = atd.decode(analog_syndr)
    # All checks are satisfied, so BP returns the prior log-likelihood ratios without an iteration.
    assert atd.bposd_decoder.iter == 0
    assert np.allclose(expit(-atd.bposd_decoder.log_prob_ratios), expected, atol=0)
    assert np.array_equal(res, np.zeros(10))


@pytest.mark.parametrize(
    "params",
    [
        BpParams(),
        BpParams(bp_method="0", schedule="0", osd_method="0", osd_order=0),
        BpParams(bp_method="1", schedule="1", osd_method="1", osd_order=1),
        BpParams(bp_method="ps", max_bp_iter=0, schedule="serial", serial_schedule_order=[4, 3, 2, 1, 0]),
        BpParams(max_bp_iter=1, osd_method="exhaustive", osd_order=1),
        BpParams(max_bp_iter=1, osd_method="combination_sweep", osd_order=1),
    ],
)
def test_analog_reliability_changes_correction(params: BpParams) -> None:
    """A weak signal favors a measurement error, while a strong signal favors a data error."""
    pcm = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int32)
    decoder = AnalogTannergraphDecoder(pcm, params, np.full(3, 0.1), sigma=0.5)
    assert decoder.bposd_decoder.max_iterations == (params.max_bp_iter or 5)
    assert np.array_equal(decoder.decode(np.array([-0.02, 1.0])), [0, 0, 0, 1, 0])
    assert np.array_equal(decoder.decode(np.array([-1.0, 1.0])), [1, 0, 0, 0, 0])


def test_atd_simulator_data_error_channels_setup(pcm: NDArray[np.int32], code_params: dict[str, int]) -> None:
    """Test simulator data error channel computation and initialization."""
    per = 0.1
    sigma = 0.1
    sim = AtdSimulator(
        hx=pcm,
        hz=pcm,
        lx=np.array([]),
        lz=np.array([]),
        codename="test",
        data_err_rate=per,
        sigma=sigma,
        seed=666,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        decoding_method="atd",
        code_params=code_params,
    )
    expected_err_chnl = simulation_utils.error_channel_setup(
        error_rate=per,
        xyz_error_bias=np.array([0.1, 0.1, 0.1]).astype(np.float64),
        nr_qubits=pcm.shape[1],
    )
    assert np.array_equal(sim.x_decoder.error_channel, expected_err_chnl[0] + expected_err_chnl[1])
    assert np.array_equal(sim.z_decoder.error_channel, expected_err_chnl[2] + expected_err_chnl[1])


def test_atd_simulator_syndrome_error_channels_setup(atd_simulator_sigma: AtdSimulator) -> None:
    """Test AtdSimulator syndrome channel computation and initialization."""
    sigma = 0.1
    ser = simulation_utils.get_error_rate_from_sigma(sigma)
    expect_chnl = simulation_utils.error_channel_setup(
        error_rate=ser,
        xyz_error_bias=np.array([0.1, 0.1, 0.1]).astype(np.float64),
        nr_qubits=1,
    )
    assert atd_simulator_sigma.syndr_err_rate == simulation_utils.get_error_rate_from_sigma(sigma=sigma)
    assert atd_simulator_sigma.x_sigma == simulation_utils.get_sigma_from_syndr_er(
        expect_chnl[0][0] + expect_chnl[1][0]
    )
    assert atd_simulator_sigma.z_sigma == simulation_utils.get_sigma_from_syndr_er(
        expect_chnl[2][0] + expect_chnl[1][0]
    )


def test_atd_simulator_syndrome_error_channels_setup_ser(atd_simulator_ser: AtdSimulator) -> None:
    """Test AtdSimulator syndrome error computattion and initialization using error rate."""
    ser = 0.1
    expect_chnl = simulation_utils.error_channel_setup(
        error_rate=ser,
        xyz_error_bias=np.array([0.1, 0.1, 0.1]).astype(np.float64),
        nr_qubits=1,
    )
    assert atd_simulator_ser.x_sigma == simulation_utils.get_sigma_from_syndr_er(expect_chnl[0][0] + expect_chnl[1][0])
    assert atd_simulator_ser.z_sigma == simulation_utils.get_sigma_from_syndr_er(expect_chnl[2][0] + expect_chnl[1][0])


def test_single_sample(atd_simulator_ser: AtdSimulator) -> None:
    """Test single sample overall."""
    assert atd_simulator_ser.single_sample() is not None
    assert atd_simulator_ser.x_bp_iterations is not None
    assert atd_simulator_ser.z_bp_iterations is not None


def test_safe_results(atd_simulator_ser: AtdSimulator) -> None:
    """The simulator writes its results, with the error bias as a list, to the output file."""
    res = atd_simulator_ser.save_results(1, 1, 1)
    assert res["code_K"] == 3
    assert res["code_N"] == 7
    assert atd_simulator_ser.outfile is not None
    data = json.loads(Path(atd_simulator_ser.outfile).read_text(encoding="utf-8"))
    assert data["nr_runs"] == 1
    assert data["bias"] == [1.0, 1.0, 1.0]


def test_run(atd_simulator_ser: AtdSimulator) -> None:
    """Test run method."""
    res = atd_simulator_ser.run(1)
    assert res["code_K"] == 3
    assert res["code_N"] == 7
    assert atd_simulator_ser.outfile is not None
    assert json.loads(Path(atd_simulator_ser.outfile).read_text(encoding="utf-8"))["nr_runs"] == 1


def _atd_simulator(
    pcm: NDArray[np.int32],
    code_params: dict[str, int],
    seed: int = 666,
    sigma: float | None = 0.3,
    **kwargs: Any,
) -> AtdSimulator:
    return AtdSimulator(
        hx=pcm,
        hz=pcm,
        lx=np.array([1, 1, 1, 1, 1, 1, 1]),
        lz=np.array([1, 1, 1, 1, 1, 1, 1]),
        codename="test",
        data_err_rate=0.1,
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        code_params=code_params,
        seed=seed,
        sigma=sigma,
        **kwargs,
    )


def test_default_output_path_writes_no_file(
    pcm: NDArray[np.int32], code_params: dict[str, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an output path, the simulator returns its results and writes no file."""
    monkeypatch.chdir(tmp_path)
    res = _atd_simulator(pcm, code_params).run(2)
    assert res["nr_runs"] == 2
    assert not any(tmp_path.iterdir())


def test_noiseless_syndrome(pcm: NDArray[np.int32], code_params: dict[str, int]) -> None:
    """A syndrome error rate of zero gives a noiseless syndrome."""
    sim = _atd_simulator(pcm, code_params, sigma=None, syndr_err_rate=0.0)
    assert sim.x_sigma == pytest.approx(0.0)
    assert sim.z_sigma == pytest.approx(0.0)
    assert sim.x_decoder.sigma == pytest.approx(0.0)
    sim.single_sample()


def test_decoder_accepts_zero_sigma(atd: AnalogTannergraphDecoder, error_channel: NDArray[np.float64]) -> None:
    """Sigma zero means a noiseless syndrome, not a missing value."""
    decoder = AnalogTannergraphDecoder(pcm=atd.H, bp_params=atd.bp_params, error_channel=error_channel, sigma=0.0)
    assert decoder.sigma == pytest.approx(0.0)


def test_rejects_unknown_decoding_method(pcm: NDArray[np.int32], code_params: dict[str, int]) -> None:
    """Only analog Tanner graph decoding is implemented."""
    with pytest.raises(ValueError, match="decoding_method"):
        _atd_simulator(pcm, code_params, decoding_method="bposd")


def test_rejects_code_without_logical_qubits(pcm: NDArray[np.int32]) -> None:
    """The word error rate divides by the number of logical qubits, so k=0 is rejected."""
    with pytest.raises(ValueError, match="must be positive"):
        _atd_simulator(pcm, {"n": 7, "k": 0})


def test_same_seed_gives_same_results(pcm: NDArray[np.int32], code_params: dict[str, int]) -> None:
    """Two simulators with the same seed give the same results."""
    first = _atd_simulator(pcm, code_params, seed=3)
    second = _atd_simulator(pcm, code_params, seed=3)
    first_samples = [first.single_sample() for _ in range(20)]
    assert first_samples == [second.single_sample() for _ in range(20)]
    assert first.x_bp_iterations == second.x_bp_iterations
    assert first.rng.random() == second.rng.random()


def test_save_interval_one_checks_convergence(
    pcm: NDArray[np.int32], code_params: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With save_interval=1, the simulator saves and checks convergence after every sample."""
    checks: list[int] = []

    def not_converged(_x: int, _z: int, runs: int, *_args: object) -> bool:
        checks.append(runs)
        return False

    monkeypatch.setattr(analog_tannergraph_decoding, "is_converged", not_converged)
    _atd_simulator(pcm, code_params, save_interval=1).run(3)
    assert checks == [1, 2, 3]


def test_decoder_rejects_negative_sigma(atd: AnalogTannergraphDecoder, error_channel: NDArray[np.float64]) -> None:
    """A standard deviation cannot be negative."""
    with pytest.raises(ValueError, match="must not be negative"):
        AnalogTannergraphDecoder(pcm=atd.H, bp_params=atd.bp_params, error_channel=error_channel, sigma=-0.1)
