# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Quasi single shot simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from ldpc.bposd_decoder import BpOsdDecoder
from pymatching import Matching

from ..utils.data_utils import _check_convergence, check_code_params
from ..utils.simulation_utils import (
    error_channel_setup,
    generate_err,
    generate_syndr_err,
    get_binary_from_analog,
    get_noisy_analog_syndrome,
    get_sigma_from_syndr_er,
    get_signed_from_binary,
    is_logical_err,
    save_results,
)
from .memory_experiment_v2 import (
    build_multiround_pcm,
    decode_multiround,
    move_syndrome,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ..utils.data_utils import BpParams


class QssSimulator:
    """Quasi single shot simulator."""

    def __init__(
        self,
        pcm: NDArray[np.int32],
        per: float,
        ser: float,
        logicals: NDArray[np.int32],
        bias: NDArray[np.float64],
        codename: str,
        bp_params: BpParams,
        code_params: dict[str, int],
        decoding_method: str = "bposd",  # bposd or matching
        check_side: str = "X",
        seed: int = 666,
        analog_tg: bool = False,
        repetitions: int = 0,
        rounds: int = 0,
        experiment: str = "qss",
        outpath: str | None = None,
        **kwargs: Any,  # ruff:ignore[any-type]
    ) -> None:
        """Initialize QSS Simulator.

        :param pcm: parity-check matrix of code.

        :param per: physical data error rate
        :param ser: syndrome error rate
        :param logicals: logical matrix
        :param bias: bias array
        :param codename: name of the code
        :param bp_params: BP decoder parameters
        :param check_side: side of the check (X or Z)
        :param seed: seed of the random number generator that samples the data and syndrome errors
        :param analog_tg: switch analog decoding on/off
        :param repetitions: number of syndrome measurements in the decoding window. Must be even and positive.
        :param rounds: number of syndrome measurements in the simulation. The last measurement is perfect. The decoder
            runs when the window is full, first after ``repetitions`` measurements and then after every
            ``repetitions / 2`` further measurements. The last run must contain the last measurement, so ``rounds``
            must equal ``repetitions + j * repetitions / 2`` for an integer ``j >= 0``.
        :param experiment: name of experiment
        :param outpath: path of the JSON result file. If None, the simulator writes no file.
        :param kwargs: ``save_interval`` (number of samples between two saves and convergence checks) and
            ``eb_precision`` (relative error bar at which the simulation stops)
        :raises ValueError: if ``code_params["k"]`` is not positive.
        """
        check_code_params(code_params)
        self.H = pcm
        self.data_err_rate = per
        self.syndr_err_rate = ser
        self.check_side = check_side
        self.L = logicals
        self.bias = bias
        self.codename = codename
        self.bp_params = bp_params
        self.decoding_method = decoding_method
        self.save_interval = kwargs.get("save_interval", 50)
        self.eb_precision = kwargs.get("eb_precision", 1e-2)
        self.analog_tg = analog_tg
        self.repetitions = repetitions
        if repetitions <= 0 or repetitions % 2 != 0:
            msg = f"repetitions must be even and positive, got {repetitions}"
            raise ValueError(msg)

        if rounds < repetitions or (rounds - repetitions) % (repetitions // 2) != 0:
            msg = (
                f"rounds must equal repetitions + j * repetitions / 2 for an integer j >= 0, so that the decoder "
                f"decodes the last syndrome measurement. Got rounds={rounds} and repetitions={repetitions}."
            )
            raise ValueError(msg)

        if self.decoding_method not in {"bposd", "matching"}:
            msg = "Decoding method must be either bposd or matching"
            raise ValueError(msg)

        self.rounds = rounds
        self.experiment = experiment
        self.code_params = code_params
        self.input_values = self.__dict__.copy()

        self.outfile = outpath

        self.rng = np.random.default_rng(seed)

        # Remove Arrays
        del self.input_values["H"]
        del self.input_values["L"]

        self.num_checks, self.num_qubits = self.H.shape

        self.x_bit_chnl, self.y_bit_chnl, self.z_bit_chnl = error_channel_setup(
            error_rate=self.data_err_rate,
            xyz_error_bias=bias,
            nr_qubits=self.num_qubits,
        )
        self.x_syndr_err_chnl, self.y_syndr_err_chnl, self.z_syndr_err_chnl = error_channel_setup(
            error_rate=self.syndr_err_rate,
            xyz_error_bias=bias,
            nr_qubits=self.num_checks,
        )
        if self.check_side == "X":
            self.err_idx = 1
            # Z bit/syndrome errors
            self.data_err_channel = self.y_bit_chnl + self.z_bit_chnl
            self.syndr_err_channel = 1.0 * (self.z_syndr_err_chnl + self.y_syndr_err_chnl)
        else:
            # we have X errors on qubits
            self.err_idx = 0
            # X bit/syndrome errors
            self.data_err_channel = self.x_bit_chnl + self.y_bit_chnl
            self.syndr_err_channel = 1.0 * (self.x_syndr_err_chnl + self.y_syndr_err_chnl)

        # initialize the multiround parity-check matrix as described in the paper
        self.H3D = build_multiround_pcm(
            self.H,
            self.repetitions - 1,
        )

        # the number of columns of the diagonal check matrix of the H3D matrix
        self.check_block_size = self.num_qubits * (self.repetitions)

        channel_probs: NDArray[np.float64] = np.zeros(self.H3D.shape[1]).astype(np.float64)
        # The bits corresponding to the columns of the diagonal H-block of H3D are initialized with the bit channel
        channel_probs[: self.check_block_size] = np.array(self.data_err_channel.tolist() * (self.repetitions))

        # The remaining bits (corresponding to the identity block of H3D)
        # are initialized with the syndrome error channel
        channel_probs[self.check_block_size :] = np.array(self.syndr_err_channel.tolist() * (self.repetitions))

        # If we do ATG decoding, initialize sigma (syndrome noise strength). Hard syndrome noise has no sigma.
        self.sigma = 0.0
        if self.analog_tg:
            self.sigma = get_sigma_from_syndr_er(
                self.syndr_err_channel[0]  # x/z + y
            )  # assumes all sigmas are the same
        self.bp_iterations = 0
        if self.decoding_method == "bposd":
            self.decoder = BpOsdDecoder(
                pcm=self.H3D.astype(np.int_),
                channel_probs=channel_probs,
                max_iter=self.bp_params.max_bp_iter,
                bp_method=self.bp_params.bp_method,
                osd_order=self.bp_params.osd_order,
                osd_method=self.bp_params.osd_method,
                ms_scaling_factor=self.bp_params.ms_scaling_factor,
            )
        elif self.decoding_method == "matching":
            weights = np.log((1 - channel_probs) / channel_probs)
            self.decoder = Matching(self.H3D, weights=weights)
        self.channel_probs = channel_probs

    def _decode_multiround(
        self,
        syndrome_mat: NDArray[np.int32],
        analog_syndr_mat: NDArray[np.float64] | None,
        last_round: bool = False,
    ) -> tuple[Any, NDArray[np.int32], NDArray[np.float64] | None, int]:
        decoded, syndrome, analog_syndr, bp_iter = decode_multiround(
            syndrome=syndrome_mat,
            pcm=self.H,
            decoder=self.decoder,
            repetitions=self.repetitions,
            last_round=last_round,
            analog_syndr=analog_syndr_mat,
            check_block_size=self.check_block_size,
            sigma=self.sigma,
            h3d=self.H3D if self.decoding_method == "matching" else None,  # avoid passing matrix in case not needed
            channel_probs=self.channel_probs,
            decoding_method=self.decoding_method,
        )
        return decoded, syndrome, analog_syndr, bp_iter

    def _single_sample(self) -> int:
        # prepare fresh syndrome matrix and error vector
        # each column == measurement result of a single timestep
        syndrome_mat: NDArray[np.int32] = np.zeros((self.num_checks, self.repetitions), dtype=np.int32)

        # The analog syndrome matrix exists only for analog Tanner graph decoding.
        analog_syndr_mat: NDArray[np.float64] | None = None
        if self.analog_tg:
            analog_syndr_mat = np.zeros((self.num_checks, self.repetitions), dtype=np.float64)

        err: NDArray[np.int32] = np.zeros(self.num_qubits, dtype=np.int32)
        cnt = 0  # counter for syndrome_mat

        for rnd in range(self.rounds):
            residual_err = [np.copy(err), np.copy(err)]
            err = generate_err(
                nr_qubits=self.num_qubits,
                channel_probs=(
                    self.x_bit_chnl,
                    self.y_bit_chnl,
                    self.z_bit_chnl,
                ),
                residual_err=residual_err,
                rng=self.rng,
            )[self.err_idx]  # only first or last vector needed, depending on side (X or Z)
            noiseless_syndrome = (self.H @ err) % 2

            # add syndrome error
            if rnd != (self.rounds - 1):
                if self.analog_tg:
                    analog_syndrome = get_noisy_analog_syndrome(noiseless_syndrome, self.sigma, rng=self.rng)
                    syndrome = get_binary_from_analog(analog_syndrome)
                else:
                    syndrome_error = generate_syndr_err(self.syndr_err_channel, rng=self.rng)
                    syndrome = (noiseless_syndrome + syndrome_error) % 2
            else:  # last round is perfect
                syndrome = np.copy(noiseless_syndrome)
                analog_syndrome = get_signed_from_binary(noiseless_syndrome).astype(np.float64)  # no noise

            # fill the corresponding column of the syndrome/analog syndrome matrix
            syndrome_mat[:, cnt] += syndrome
            if analog_syndr_mat is not None:
                analog_syndr_mat[:, cnt] += analog_syndrome

            cnt += 1  # move to next column of syndrome matrix

            if cnt == self.repetitions:  # if we have filled the syndrome matrix, decode
                if rnd != (self.rounds - 1):  # if not last round, decode and move syndrome
                    cnt = self.repetitions // 2  # reset counter to start of tentative region

                    # the correction is only the correction of the commit region
                    (corr, syndrome_mat, analog_syndr_mat, bp_iters) = self._decode_multiround(
                        syndrome_mat,
                        analog_syndr_mat,
                        last_round=False,
                    )
                    # we compute the average for all rounds since this equals a single sample
                    self.bp_iterations += int(bp_iters / self.rounds)
                    err = (err + corr) % 2
                    syndrome_mat = move_syndrome(syndrome_mat)
                    if analog_syndr_mat is not None:
                        analog_syndr_mat = move_syndrome(analog_syndr_mat, data_type=np.float64)

                else:  # if we are in the last round, decode and stop
                    # the correction is the correction of the commit and tentative region
                    (corr, syndrome_mat, analog_syndr_mat, bp_iters) = self._decode_multiround(
                        syndrome_mat,
                        analog_syndr_mat,
                        last_round=True,
                    )
                    self.bp_iterations += int(bp_iters / self.rounds)
                    err = (err + corr) % 2
        return int(not is_logical_err(self.L, err))

    def _save_results(self, success_cnt: int, samples: int) -> dict[str, Any]:
        return save_results(
            success_cnt=success_cnt,
            nr_runs=samples,
            p=self.data_err_rate,
            s=self.syndr_err_rate,
            input_vals=self.input_values,
            outfile=self.outfile,
            code_params=self.code_params,
            err_side="z" if self.check_side == "X" else "x",
            bp_iterations=self.bp_iterations,
            bp_params=self.bp_params,
        )

    def run(self, samples: int = 1) -> dict[str, Any]:
        """Returns single data point."""
        success_cnt = 0
        for run in range(1, samples + 1):
            success_cnt += self._single_sample()
            if run % self.save_interval == 0:
                self._save_results(success_cnt, run)
                if _check_convergence(success_cnt, run, self.code_params, self.eb_precision):
                    print("Converged")  # ruff:ignore[print]
                    break
        return self._save_results(success_cnt, run)
