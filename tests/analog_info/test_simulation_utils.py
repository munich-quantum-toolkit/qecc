# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the simulation_utils module."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from mqt.qecc.analog_information_decoding.utils.simulation_utils import (
    build_single_stage_pcm,
    check_logical_err_h,
    error_channel_setup,
    generate_err,
    generate_syndr_err,
    get_analog_llr,
    get_binary_from_analog,
    get_error_rate_from_sigma,
    get_noisy_analog_syndrome,
    get_sigma_from_syndr_er,
    get_signed_from_binary,
    get_virtual_check_init_vals,
    is_logical_err,
    save_results,
    write_results,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def test_check_logical_err_h() -> None:
    """Test check_logical_err_h function."""
    h = np.array([[1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 1, 1, 1]])
    # check with logical
    estimate = np.array([1, 0, 0, 0, 0, 0, 1])
    assert check_logical_err_h(h, np.array([0, 0, 0, 0, 1, 1, 0]), estimate) is True
    #
    # check with stabilizer
    estimate2 = np.array([0, 0, 0, 0, 0, 0, 1])
    assert check_logical_err_h(h, np.array([1, 1, 1, 0, 0, 0, 0]), estimate2) is False

    # check with all zeros
    estimate3 = np.array([0, 0, 0, 0, 0, 0, 0])
    assert check_logical_err_h(h, np.array([0, 0, 0, 0, 0, 0, 0]), estimate3) is False


def test_is_logical_err() -> None:
    """Test is_logical_err function."""
    # check with logical
    l_sc = np.array([
        [
            1,
            0,
            0,
            1,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
    ])
    residual = np.array([
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ])

    assert is_logical_err(l_sc, residual) is True

    # check with stabilizer
    residual2 = np.array([
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ])
    assert is_logical_err(l_sc, residual2) is False

    # check with all zeros
    residual2 = np.array([
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ])
    assert is_logical_err(l_sc, residual2) is False

    # check with non-min weight logical
    residual3 = np.array([
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ])
    assert is_logical_err(l_sc, residual3) is True


def test_get_analog_llr() -> None:
    """Test get_analog_llr function."""
    analog_syndr = np.array([0.5, 0, 0, -1, 0, 1])
    sigma = 0.8

    assert np.allclose(get_analog_llr(analog_syndr, sigma), np.array([1.5625, 0.0, 0.0, -3.125, 0.0, 3.125]))

    sigma = 0.1
    assert np.allclose(get_analog_llr(analog_syndr, sigma), np.array([100, 0.0, 0.0, -200.0, 0.0, 200.0]))


def test_generate_err() -> None:
    """Test generate_err function."""
    # no errors
    p = 0.0
    n = 10
    ch = np.ones(n) * p
    channel = np.copy(ch), np.copy(ch), np.copy(ch)
    residual: list[NDArray[np.int32]] = [np.zeros(n).astype(np.int32), np.zeros(n).astype(np.int32)]

    expected = np.array([np.zeros(n).astype(np.float64), np.zeros(n).astype(np.float64)])
    assert np.array_equal(generate_err(n, channel, residual), expected)

    residual[0][0] = 1
    residual[1][0] = 1

    expected = np.array([np.copy(residual[0]), np.copy(residual[1])])
    res = generate_err(n, channel, residual)
    assert np.array_equal(res[0], expected[0])
    assert np.array_equal(res[1], expected[1])

    # a certain X, Y or Z error flips the matching parts of the residual error
    for pauli, (flips_x, flips_z) in enumerate([(1, 0), (1, 1), (0, 1)]):
        channel = np.eye(3)[pauli][:, None] * np.ones(n)
        res = generate_err(n, (channel[0], channel[1], channel[2]), residual)
        assert np.array_equal(res[0], residual[0] ^ flips_x)
        assert np.array_equal(res[1], residual[1] ^ flips_z)


def test_get_sigma_from_syndr_er() -> None:
    """Test get_sigma_from_syndr_er function."""
    ser = 0.1

    assert math.ceil(get_sigma_from_syndr_er(ser)) == math.ceil(0.780304146072379)
    ser = 1.0
    assert math.ceil(get_sigma_from_syndr_er(ser)) == pytest.approx(0.0, abs=1e-8)
    ser = 0.0
    assert math.ceil(get_sigma_from_syndr_er(ser)) == pytest.approx(0.0, abs=1e-8)


def test_get_error_rate_from_sigma() -> None:
    """Test get_error_rate_from_sigma function."""
    sigma = 0.3
    assert np.isclose([get_error_rate_from_sigma(sigma)], [0.00042906])
    sigma = 0.5
    assert np.isclose([get_error_rate_from_sigma(sigma)], [0.02275])
    sigma = 0.0
    assert get_error_rate_from_sigma(sigma) == pytest.approx(0.0, abs=1e-8)


def test_get_virtual_check_init_vals() -> None:
    """Test get_virtual_check_init_vals function."""
    noisy_syndr = np.array([0.5, 0, 0, -1, 0, 10])
    sigma = 0.8

    assert np.allclose(
        get_virtual_check_init_vals(noisy_syndr, sigma),
        np.array([
            1.73288206e-001,
            5.00000000e-001,
            5.00000000e-001,
            4.20877279e-002,
            5.00000000e-001,
            1.91855567e-136,
        ]),
    )

    sigma = 0.2
    assert np.allclose(
        get_virtual_check_init_vals(noisy_syndr, sigma),
        np.array([3.72007598e-44, 5.00000000e-01, 5.00000000e-01, 1.38389653e-87, 5.00000000e-01, 0.00000000e00]),
    )
    sigma = 0.0
    res = get_virtual_check_init_vals(noisy_syndr, sigma)

    assert res[0] == pytest.approx(0.0, abs=1e-8)


def test_generate_syndr_err() -> None:
    """Test generate_syndr_err function."""
    channel = np.array([0.0, 1.0])

    assert np.array_equal(generate_syndr_err(channel), np.array([0.0, 1.0]))

    channel = np.array([0.0, 0.0, 0.0])
    assert np.array_equal(generate_syndr_err(channel), np.zeros_like(channel).astype(float))

    channel = np.array([1.0, 1.0, 1.0])
    assert np.array_equal(generate_syndr_err(channel), np.ones_like(channel).astype(float))


def test_get_noisy_analog_syndr() -> None:
    """Test get_noisy_analog_syndr function."""
    perfect_s = np.array([1, 0])
    sigma = 0.0

    assert np.array_equal(get_noisy_analog_syndrome(perfect_s, sigma), np.array([-1.0, 1.0]))


def test_err_chnl_setup() -> None:
    """Test error_channel_setup function."""
    p = 0.1
    bias = np.array([1.0, 1.0, 1.0])
    n = 10
    ar = np.ones(n) * p / 3
    exp = np.array([np.copy(ar), np.copy(ar), np.copy(ar)])
    res = error_channel_setup(p, bias, n)

    assert np.array_equal(res, exp)

    bias = np.array([1.0, 0.0, 0.0])
    ar = np.ones(n) * p
    exp = np.array([np.copy(ar), np.zeros(n), np.zeros(n)])
    res = error_channel_setup(p, bias, n)

    assert np.array_equal(res, exp)

    bias = np.array([1.0, 1.0, 0.0])
    ar = np.ones(n) * p / 2
    exp = np.array([np.copy(ar), np.copy(ar), np.zeros(n)])
    res = error_channel_setup(p, bias, n)

    assert np.array_equal(res, exp)

    bias = np.array([np.inf, 0.0, 0.0])
    ar = np.ones(n) * p
    exp = np.array([np.copy(ar), np.zeros(n), np.zeros(n)])
    res = error_channel_setup(p, bias, n)

    assert np.array_equal(res, exp)

    bias = np.array([0.0, np.inf, 0.0])
    ar = np.ones(n) * p
    exp = np.array([np.zeros(n), np.copy(ar), np.zeros(n)])
    res = error_channel_setup(p, bias, n)

    assert np.array_equal(res, exp)


def test_build_ss_pcm() -> None:
    """Test build_single_stage_pcm function."""
    h = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]])
    m = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]])
    id_r = np.identity(m.shape[1])
    zeros = np.zeros((m.shape[0], h.shape[1]))
    exp = np.block([[h, id_r], [zeros, m]])
    assert np.array_equal(build_single_stage_pcm(h, m), exp)


def test_get_signed_from_binary() -> None:
    """Test get_signed_from_binary function."""
    binary = np.array([1, 0, 0, 1, 0, 1])
    exp = np.array([-1, 1, 1, -1, 1, -1])

    assert np.array_equal(get_signed_from_binary(binary), exp)


def test_get_binary_from_analog() -> None:
    """Test get_binary_from_analog function."""
    exp = np.array([1, 0, 0, 1, 0, 1])
    analog = np.array([-1.0, 3.0, 1.0, -1.0, 1.0, -2])

    assert np.array_equal(get_binary_from_analog(analog), exp)


def test_generate_err_keeps_residual_error() -> None:
    """generate_err returns new arrays and does not change the residual error of the caller."""
    n = 50
    residual = [np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)]
    x_err, z_err = generate_err(
        nr_qubits=n, channel_probs=(np.zeros(n), np.zeros(n), np.ones(n)), residual_err=residual
    )
    assert not residual[0].any()
    assert not residual[1].any()
    assert not x_err.any()
    assert z_err.all()


def test_sampling_is_reproducible_with_generator() -> None:
    """The sampling functions draw from the given random number generator."""
    n = 50
    channel = (np.full(n, 0.2), np.full(n, 0.2), np.full(n, 0.2))
    residual = [np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)]
    samples = []
    for _ in range(2):
        rng = np.random.default_rng(11)
        samples.append((
            np.concatenate(generate_err(n, channel, residual, rng=rng)),
            generate_syndr_err(np.full(n, 0.3), rng=rng),
            get_noisy_analog_syndrome(np.zeros(n, dtype=np.int32), 0.5, rng=rng),
        ))
    for first, second in zip(samples[0], samples[1], strict=True):
        assert np.array_equal(first, second)
    assert samples[0][0].any()
    assert samples[0][1].any()


def test_save_results_without_outfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an output file, save_results returns the results and writes no file."""
    monkeypatch.chdir(tmp_path)
    res = save_results(
        success_cnt=9,
        nr_runs=10,
        p=0.1,
        s=0.1,
        input_vals={"bias": np.array([1.0, np.inf, 1.0])},
        outfile=None,
        code_params={"n": 7, "k": 1},
        bp_params=None,
    )
    assert res["X_success_cnt"] == 9
    assert not any(tmp_path.iterdir())


def test_write_results_serializes_numpy_values(tmp_path: Path) -> None:
    """write_results writes arrays and NumPy scalars as JSON values and an infinite bias entry as "i"."""
    outfile = tmp_path / "out.json"
    write_results(
        {"bias": np.array([1.0, np.inf, 1.0]), "channel": np.array([0.1, 0.2]), "sigma": np.float64(0.5)},
        str(outfile),
    )
    assert json.loads(outfile.read_text(encoding="utf-8")) == {
        "bias": [1.0, "i", 1.0],
        "channel": [0.1, 0.2],
        "sigma": 0.5,
    }
