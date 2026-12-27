# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test quasi singleshot simulator."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from ldpc import BpOsdDecoder
from scipy.special import expit

from mqt.qecc import QssSimulator
from mqt.qecc.analog_information_decoding.utils import simulation_utils
from mqt.qecc.analog_information_decoding.utils.data_utils import BpParams

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


@pytest.fixture
def pcm() -> NDArray[np.int32]:
    """Return parity check matrix."""
    return np.array([[1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 1, 1], [0, 0, 1, 0, 1, 0, 1]]).astype(np.int32)


@pytest.fixture
def code_params() -> dict[str, int]:
    """Return code parameters."""
    return {"n": 7, "k": 3, "d": 2}


def _qss_simulator(
    pcm: NDArray[np.int32],
    code_params: dict[str, int],
    repetitions: int,
    rounds: int,
    analog_tg: bool = True,
    **kwargs: Any,
) -> QssSimulator:
    return QssSimulator(
        pcm=pcm,
        per=0.1,
        ser=0.1,
        logicals=np.array([1, 1, 1, 1, 1, 1, 1]),
        bias=np.array([1.0, 1.0, 1.0]),
        codename="test",
        bp_params=BpParams(osd_order=0, osd_method="osd0"),
        repetitions=repetitions,
        code_params=code_params,
        rounds=rounds,
        analog_tg=analog_tg,
        **kwargs,
    )


@pytest.fixture
def qss_simulator(pcm: NDArray[np.int32], code_params: dict[str, int]) -> QssSimulator:
    """Return QSS simulator object."""
    return _qss_simulator(pcm, code_params, repetitions=2, rounds=2)


def test_err_channel_setup(qss_simulator: QssSimulator) -> None:
    """Test computation of error channels."""
    data_chnl = simulation_utils.error_channel_setup(
        error_rate=0.1, xyz_error_bias=np.array([1.0, 1.0, 1.0]), nr_qubits=7
    )
    syndr_chnl = simulation_utils.error_channel_setup(
        error_rate=0.1, xyz_error_bias=np.array([1.0, 1.0, 1.0]), nr_qubits=3
    )
    expected_syndr_chnl: NDArray[np.float64] = np.array(1.0 * (syndr_chnl[2] + syndr_chnl[1])).astype(np.float64)
    expected_data_chnl: NDArray[np.float64] = np.array(1.0 * (data_chnl[2] + data_chnl[1])).astype(np.float64)
    assert qss_simulator.err_idx == 1
    assert np.allclose(qss_simulator.data_err_channel, expected_data_chnl)
    assert np.allclose(qss_simulator.syndr_err_channel, expected_syndr_chnl)


def test_decoder_error_channel_setup(qss_simulator: QssSimulator) -> None:
    """Test simulator decoder error channel initialization."""
    expected = np.full(20, 0.06666667)
    assert isinstance(qss_simulator.decoder, BpOsdDecoder)
    qss_simulator.decoder.decode(np.zeros(qss_simulator.H3D.shape[0], dtype=np.int32))
    assert qss_simulator.decoder.iter == 0
    assert np.allclose(expit(-qss_simulator.decoder.log_prob_ratios), expected)


def test_single_sample(qss_simulator: QssSimulator) -> None:
    """Test single sample overall."""
    res = qss_simulator.run(1)
    assert res is not None
    assert res["pers"] == pytest.approx(0.1)
    assert res["code_N"] == 7


@pytest.mark.parametrize(
    ("repetitions", "rounds"),
    [(0, 0), (3, 3), (2, 1), (4, 3), (4, 5), (4, 7)],
)
def test_rejects_rounds_without_final_decoding(
    pcm: NDArray[np.int32], code_params: dict[str, int], repetitions: int, rounds: int
) -> None:
    """Test that the simulator rejects window sizes and round counts for which the last round is not decoded."""
    with pytest.raises(ValueError, match="repetitions"):
        _qss_simulator(pcm, code_params, repetitions=repetitions, rounds=rounds)


@pytest.mark.parametrize(("repetitions", "rounds"), [(2, 2), (2, 5), (4, 4), (4, 6), (4, 10)])
def test_last_round_is_decoded(
    pcm: NDArray[np.int32],
    code_params: dict[str, int],
    repetitions: int,
    rounds: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that the simulator decodes the last, perfect round exactly once, in its last decoding run."""
    simulator = _qss_simulator(pcm, code_params, repetitions=repetitions, rounds=rounds)
    calls: list[bool] = []
    decode = simulator._decode_multiround  # ruff:ignore[private-member-access]

    def record_decoding(
        syndrome_mat: NDArray[np.int32], analog_syndr_mat: NDArray[np.float64] | None, last_round: bool = False
    ) -> tuple[Any, NDArray[np.int32], NDArray[np.float64] | None, int]:
        calls.append(last_round)
        return decode(syndrome_mat, analog_syndr_mat, last_round=last_round)

    monkeypatch.setattr(simulator, "_decode_multiround", record_decoding)
    simulator._single_sample()  # ruff:ignore[private-member-access]

    assert calls == [False] * ((rounds - repetitions) // (repetitions // 2)) + [True]


@pytest.mark.parametrize("analog_tg", [False, True])
def test_decodes_after_window_moves(pcm: NDArray[np.int32], code_params: dict[str, int], analog_tg: bool) -> None:
    """The simulator decodes with hard and analog syndrome noise when the window moves before the last round."""
    simulator = _qss_simulator(pcm, code_params, repetitions=2, rounds=3, analog_tg=analog_tg)
    assert simulator._single_sample() in {0, 1}  # ruff:ignore[private-member-access]


def test_run_writes_result_file(pcm: NDArray[np.int32], code_params: dict[str, int], tmp_path: Path) -> None:
    """The simulator writes its results, with the error bias as a list, to the output file."""
    outpath = tmp_path / "qss.json"
    _qss_simulator(pcm, code_params, repetitions=2, rounds=2, outpath=str(outpath)).run(2)
    data = json.loads(outpath.read_text(encoding="utf-8"))
    assert data["nr_runs"] == 2
    assert data["bias"] == [1.0, 1.0, 1.0]


def test_default_outpath_writes_no_file(
    pcm: NDArray[np.int32], code_params: dict[str, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an output path, the simulator returns its results and writes no file."""
    monkeypatch.chdir(tmp_path)
    assert _qss_simulator(pcm, code_params, repetitions=2, rounds=2).run(2)["nr_runs"] == 2
    assert not any(tmp_path.iterdir())


def test_same_seed_gives_same_results(pcm: NDArray[np.int32], code_params: dict[str, int]) -> None:
    """Two simulators with the same seed give the same results."""
    first = _qss_simulator(pcm, code_params, repetitions=2, rounds=4, analog_tg=False, seed=5)
    second = _qss_simulator(pcm, code_params, repetitions=2, rounds=4, analog_tg=False, seed=5)
    assert [first._single_sample() for _ in range(20)] == [second._single_sample() for _ in range(20)]  # ruff:ignore[private-member-access]
    assert first.rng.random() == second.rng.random()


def test_save_interval_one_saves_every_sample(
    pcm: NDArray[np.int32], code_params: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With save_interval=1, the simulator saves after every sample and once more at the end."""
    simulator = _qss_simulator(pcm, code_params, repetitions=2, rounds=2, save_interval=1, eb_precision=0.0)
    saves: list[int] = []
    save_results = simulator._save_results  # ruff:ignore[private-member-access]

    def record(success_cnt: int, samples: int) -> dict[str, Any]:
        saves.append(samples)
        return save_results(success_cnt, samples)

    monkeypatch.setattr(simulator, "_save_results", record)
    simulator.run(3)
    assert saves == [1, 2, 3, 3]


def test_rejects_code_without_logical_qubits(pcm: NDArray[np.int32]) -> None:
    """The word error rate divides by the number of logical qubits, so k=0 is rejected."""
    with pytest.raises(ValueError, match="must be positive"):
        _qss_simulator(pcm, {"n": 7, "k": 0}, repetitions=2, rounds=2)
