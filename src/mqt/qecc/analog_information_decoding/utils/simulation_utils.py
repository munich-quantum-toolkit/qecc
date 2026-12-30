# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Simulation utilities for analog information decoding."""

from __future__ import annotations

import json
import locale
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ldpc import BpOsdDecoder, mod2
from scipy.special import erfc, erfcinv

from .data_utils import calculate_error_rates, replace_inf

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray
    from scipy.sparse import csr_matrix

    from .data_utils import BpParams


# The numeric aliases in BpParams have a different meaning for each option.
_BP_METHODS = {
    **dict.fromkeys(("minimum_sum", "minimum sum", "min sum", "ms", "1"), "MinSum"),
    **dict.fromkeys(("prod_sum", "prod sum", "ps", "0"), "ProductSum"),
}
_SCHEDULES = {
    **dict.fromkeys(("parallel", "p", "0"), "SingleScanFlooding"),
    **dict.fromkeys(("serial", "s", "1"), "SerialVerticalBitwise"),
}
_OSD_METHODS = {
    **dict.fromkeys(("osd0", "0"), "OSD_0"),
    **dict.fromkeys(("exhaustive", "e"), "OSD_E"),
    **dict.fromkeys(("combination_sweep", "cs", "1"), "OSD_CS"),
}


def make_bposd_decoder(
    pcm: NDArray[np.int32] | csr_matrix,
    channel_probs: NDArray[np.float64],
    params: BpParams,
) -> BpOsdDecoder:
    """Build a BP+OSD decoder from the simulator settings.

    A zero iteration limit allows one iteration per column of the check matrix.
    OSD uses the log-likelihood ratios from the last BP iteration.
    """
    order = params.serial_schedule_order
    return BpOsdDecoder(
        cast("ArrayLike", pcm),
        channel_probs=channel_probs,
        max_iterations=params.max_bp_iter or pcm.shape[1],
        check_update=_BP_METHODS.get(params.bp_method.lower(), params.bp_method),
        min_sum_normalization=params.ms_scaling_factor,
        schedule=_SCHEDULES.get(params.schedule.lower(), params.schedule),
        layers=[[i] for i in order] if order is not None else None,
        osd_method=_OSD_METHODS.get(params.osd_method.lower(), params.osd_method),
        osd_order=params.osd_order,
        llr_history="final",
        precision="f64",
    )


def alist2numpy(fname: str) -> NDArray[np.int32]:  # current original implementation is buggy
    """Converts an alist file to a numpy array."""
    alist_file: NDArray[np.str_] = np.loadtxt(fname, delimiter=",", dtype=str)
    matrix_dimensions = alist_file[0].split()
    m = int(matrix_dimensions[0])
    n = int(matrix_dimensions[1])

    mat: NDArray[np.int32] = np.zeros((m, n), dtype=np.int32)

    for i in range(m):
        columns = [item for item in alist_file[i + 4].split() if item.isdigit()]
        columns_two: NDArray[np.int32] = np.array(columns, dtype=np.int32)
        columns_two -= 1  # convert to zero indexing
        mat[i, columns_two] = 1

    return mat


def check_logical_err_h(
    check_matrix: NDArray[np.int32] | csr_matrix,
    original_err: NDArray[np.int32],
    decoded_estimate: NDArray[np.integer],
) -> bool:
    """Checks if the residual error is a logical error, i.e., not in the row space of the check matrix."""
    return not mod2.solve(check_matrix.T, original_err ^ decoded_estimate)[1]


# L is a numpy array, residual_err is vector s.t. dimensions match
# residual_err is a logical iff it commutes with logicals of other side
# i.e., an X residal is a logical iff it commutes with at least one Z logical and
# an Z residual is a logical iff it commutes with at least one Z logical
# Hence, L must be of same type as H and of different type than residual_err
def is_logical_err(logicals: NDArray[np.int32], residual_err: NDArray[np.int32]) -> bool:
    """Checks if the residual error is a logical error.

    :returns: True if its logical error, False otherwise (is a stabilizer).
    """
    l_check = (logicals @ residual_err) % 2
    return bool(l_check.any())  # check all zeros


# adapted from https://github.com/quantumgizmos/bp_osd/blob/a179e6e86237f4b9cc2c952103fce919da2777c8/src/bposd/css_decode_sim.py#L430
# and https://github.com/MikeVasmer/single_shot_3D_HGP/blob/bdfb437b2abcfa514997f26be97a711b878448cb/sim_scripts/single_shot_hgp3d.cpp#L207
# channel_probs = [x,y,z], residual_err = [x,z]
def generate_err(
    nr_qubits: int,
    channel_probs: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    residual_err: list[NDArray[np.int32]],
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Computes error vector with X and Z part given channel probabilities and residual error.

    Assumes that residual error has two equally sized parts. The function does not change ``residual_err``.

    Args:
        nr_qubits: Number of qubits.
        channel_probs: Probabilities of X, Y and Z errors for each qubit.
        residual_err: X and Z parts of the residual error.
        rng: Random number generator. If None, a generator with a random seed is used.
    """
    if rng is None:
        rng = np.random.default_rng()
    p_x, p_y, p_z = channel_probs
    rand = rng.random(nr_qubits)
    # Split [0, 1) into consecutive intervals for Z, X and Y errors, followed by no error.
    err = rand < p_x + p_y + p_z
    x_err = err & (rand >= p_z)
    z_err = err & ((rand < p_z) | (rand >= p_z + p_x))
    return residual_err[0] ^ x_err, residual_err[1] ^ z_err


def get_analog_llr(analog_syndrome: NDArray[np.float64], sigma: float) -> NDArray[np.float64]:
    """Computes analog LLRs given analog syndrome and sigma."""
    if sigma <= 0.0:
        return np.zeros_like(analog_syndrome).astype(np.float64)
    return (2 * analog_syndrome) / (sigma**2)


def get_sigma_from_syndr_er(ser: float) -> float:
    """For analog Cat syndrome noise we need to convert the syndrome error model as described in the paper."""
    if math.isclose(ser, 0.0):
        return 0.0
    return float(1 / np.sqrt(2) / (erfcinv(2 * ser)))  # see Eq. cref{eq:perr-to-sigma} in our paper


def get_error_rate_from_sigma(sigma: float) -> float:
    """For analog Cat syndrome noise we need to convert the syndrome error model as described in the paper."""
    if math.isclose(sigma, 0.0):
        return 0.0
    return float(0.5 * erfc(1 / np.sqrt(2 * sigma**2)))  # see Eq. cref{eq:perr-to-sigma} in our paper


def get_virtual_check_init_vals(noisy_syndr: NDArray[np.float64], sigma: float) -> NDArray[np.float64]:
    """Computes a vector of values v_i from the noisy syndrome bits y_i s.t.

    BP initializes the LLRs l_i of the analog nodes with the analog info values (see paper section). v_i := 1/(e^{y_i}+1).
    """
    if sigma <= 0.0:
        return np.zeros_like(noisy_syndr).astype(np.float64)
    llrs = get_analog_llr(noisy_syndr, sigma)
    return np.array(1 / (np.exp(np.abs(llrs)) + 1))


def generate_syndr_err(channel_probs: NDArray[np.float64], rng: np.random.Generator | None = None) -> NDArray[np.int32]:
    """Generates a random error vector given the error channel probabilities.

    Args:
        channel_probs: Error probability of each bit.
        rng: Random number generator. If None, a generator with a random seed is used.
    """
    if rng is None:
        rng = np.random.default_rng()
    return (rng.random(channel_probs.shape) < channel_probs).astype(np.int32)


def get_noisy_analog_syndrome(
    perfect_syndr: NDArray[np.int32], sigma: float, rng: np.random.Generator | None = None
) -> NDArray[np.float64]:
    """Generate noisy analog syndrome vector given the perfect syndrome and standard deviation sigma (~ noise strength).

    Assumes perfect_syndr has entries in {0,1}.

    Args:
        perfect_syndr: Syndrome without noise.
        sigma: Standard deviation of the Gaussian noise.
        rng: Random number generator. If None, a generator with a random seed is used.
    """
    if rng is None:
        rng = np.random.default_rng()
    # signed syndrome: 1 = check satisfied, -1 = check violated
    return rng.normal(loc=1.0 - 2.0 * perfect_syndr, scale=sigma)


def error_channel_setup(
    error_rate: float, xyz_error_bias: NDArray[np.float64], nr_qubits: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Set up an error_channel given the physical error rate, bias, and number of bits."""
    xyz_error_bias = np.array(xyz_error_bias)
    if xyz_error_bias[0] == np.inf:
        px = error_rate
        py = 0.0
        pz = 0.0
    elif xyz_error_bias[1] == np.inf:
        px = 0.0
        py = error_rate
        pz = 0.0
    elif xyz_error_bias[2] == np.inf:
        px = 0.0
        py = 0.0
        pz = error_rate
    else:
        px, py, pz = (
            error_rate * xyz_error_bias / np.sum(xyz_error_bias)
        )  # Oscar only considers X or Z errors. For reproducibility remove normalization

    channel_probs_x = np.ones(nr_qubits) * px
    channel_probs_z = np.ones(nr_qubits) * pz
    channel_probs_y = np.ones(nr_qubits) * py

    return channel_probs_x, channel_probs_y, channel_probs_z


def build_single_stage_pcm(pcm: NDArray[np.int32], meta: NDArray[np.int32]) -> NDArray[np.int32]:
    """Build the single statge parity check matrix."""
    id_r = np.identity(meta.shape[1])
    zeros = np.zeros((meta.shape[0], pcm.shape[1]))
    return np.block([[pcm, id_r], [zeros, meta]])


def get_signed_from_binary(binary_syndrome: NDArray[np.int_]) -> NDArray[np.int_]:
    """Maps the binary vector with {0,1} entries to a vector with {-1,1} entries."""
    return np.where(
        binary_syndrome == 0,
        np.full(shape=binary_syndrome.shape, fill_value=1),
        np.full(shape=binary_syndrome.shape, fill_value=-1),
    )


def get_binary_from_analog(analog_syndrome: NDArray[np.float64]) -> NDArray[np.int32]:
    """Returns the thresholded binary vector.

    Since in {-1,+1} notation -1 indicates a check violation, we map values <= 0 to 1 and values > 0 to 0.
    """
    return np.where(analog_syndrome <= 0.0, 1, 0).astype(np.int32)


def save_results(
    success_cnt: int,
    nr_runs: int,
    p: float,
    s: float,
    input_vals: dict[str, Any],
    outfile: str | None,
    code_params: dict[str, int],
    bp_params: BpParams | None,
    err_side: str = "X",
    bp_iterations: int | None = None,
) -> dict[str, Any]:
    """Compute the error rates of a simulation run and save them to a JSON file.

    If ``outfile`` is None, the function writes no file and only returns the results.
    """
    ler, ler_eb, wer, wer_eb = calculate_error_rates(success_cnt, nr_runs, code_params)

    output: dict[str, Any] = {
        "code_K": code_params["k"],
        "code_N": code_params["n"],
        "nr_runs": nr_runs,
        "pers": p,
        "sers": s,
        f"{err_side}_ler": ler,
        f"{err_side}_ler_eb": ler_eb,
        f"{err_side}_wer": wer,
        f"{err_side}_wer_eb": wer_eb,
        f"{err_side}_success_cnt": success_cnt,
        "avg_bp_iterations": bp_iterations / nr_runs if bp_iterations is not None else 0,
        "bp_params": bp_params,
    }

    output.update(input_vals)
    write_results(output, outfile)
    return output


def _to_json(obj: Any) -> Any:  # ruff:ignore[any-type]
    """Convert the objects in a result dictionary that the json module cannot serialize."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj.__dict__


def write_results(output: dict[str, Any], outfile: str | None) -> None:
    """Write the result dictionary of a simulation to a JSON file.

    The function writes infinite entries of the error bias as ``"i"``.

    Args:
        output: Result dictionary.
        outfile: Path of the JSON file. If None, the function writes no file.
    """
    if outfile is None:
        return
    serializable = dict(output)
    if serializable.get("bias") is not None:
        serializable["bias"] = replace_inf(list(serializable["bias"]))
    with Path(outfile).open(mode="w", encoding=locale.getpreferredencoding(False)) as out:
        json.dump(serializable, out, ensure_ascii=False, indent=4, default=_to_json)
