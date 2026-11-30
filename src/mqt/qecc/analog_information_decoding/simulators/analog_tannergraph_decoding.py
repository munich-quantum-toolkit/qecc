# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Analog Tannergraph Decoding Simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from ldpc.bposd_decoder import BpOsdDecoder

from ..utils import simulation_utils
from ..utils.data_utils import calculate_error_rates, check_code_params, is_converged

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ..utils.data_utils import BpParams


class AnalogTannergraphDecoder:
    """Analog Tannergraph decoder.

    Builds the analog tanner graph and uses this as decoding graph.
    """

    def __init__(
        self,
        pcm: NDArray[np.int32],
        bp_params: BpParams,
        error_channel: NDArray[np.float64],
        sigma: float | None = None,
        ser: float | None = None,
    ) -> None:
        """Initialize the decoder.

        Args:
            pcm: Check matrix.
            bp_params: Parameters of the BP+OSD decoder.
            error_channel: Error probability of each bit.
            sigma: Standard deviation of the analog syndrome noise. Zero means a noiseless syndrome.
            ser: Syndrome error rate. The decoder computes ``sigma`` from it.

        Raises:
            ValueError: If neither or both of ``sigma`` and ``ser`` are given, or if ``sigma`` is negative.
        """
        self.m, self.n = pcm.shape
        self.H = pcm
        self.bp_params = bp_params
        self.atg = get_analog_pcm(pcm)
        self.syndr_err_rate = ser
        self.error_channel = error_channel

        if sigma is None:
            if ser is None:
                msg = "Either sigma or ser must be specified"
                raise ValueError(msg)
            sigma = simulation_utils.get_sigma_from_syndr_er(ser)
        elif ser is not None:
            msg = "Only one of sigma or ser must be specified"
            raise ValueError(msg)
        if sigma < 0.0:
            msg = f"sigma must not be negative, got {sigma}"
            raise ValueError(msg)
        self.sigma: float = sigma

        self.bposd_decoder = BpOsdDecoder(
            pcm=self.atg.astype(np.int_),
            channel_probs=np.hstack((self.error_channel, np.zeros(self.m))),  # initd as dummy for now
            max_iter=self.bp_params.max_bp_iter,
            bp_method=self.bp_params.bp_method,
            osd_order=self.bp_params.osd_order,
            osd_method=self.bp_params.osd_method,
            ms_scaling_factor=self.bp_params.ms_scaling_factor,
            schedule=self.bp_params.schedule,
            omp_thread_count=self.bp_params.omp_thread_count,
            serial_schedule_order=self.bp_params.serial_schedule_order,
        )

        # self.bp_decoder = bp_decoder(
        #     parity_check_matrix=self.atg,
        #     channel_probs=np.hstack((self.error_channel, np.zeros(self.m))),  # initd as dummy for now
        #     max_iter=self.bp_params.max_bp_iter,
        #     bp_method=self.bp_params.bp_method,
        #     ms_scaling_factor=self.bp_params.ms_scaling_factor,
        # )

    def _set_analog_syndrome(self, analog_syndrome: NDArray[np.float64]) -> None:
        """Initializes the error channel of the BP decoder.

        Ensures that the virtual nodes are initialized with the analog syndrome LLRs on decoding initialization.
        :param analog_syndrome: the analog syndrome values to initialize the virtual nodes with.
        """
        new_channel = np.hstack((
            self.bposd_decoder.channel_probs[: self.n],
            simulation_utils.get_virtual_check_init_vals(analog_syndrome, self.sigma),
        ))
        self.bposd_decoder.update_channel_probs(new_channel)

    def decode(self, analog_syndrome: NDArray[np.float64]) -> NDArray[np.int32]:
        """Decode a given analog syndrome.

        Returns:
            The decoding estimate on the analog Tanner graph. The first ``n`` bits are the estimate of the data error.
            The last ``m`` bits are the estimate of the syndrome error.
        """
        self._set_analog_syndrome(analog_syndrome)
        return np.asarray(
            self.bposd_decoder.decode(simulation_utils.get_binary_from_analog(analog_syndrome)), dtype=np.int32
        )


class AtdSimulator:
    """Analog Tanner graph Decoding Simulator."""

    def __init__(
        self,
        hx: NDArray[np.int32],
        lx: NDArray[np.int32],
        hz: NDArray[np.int32],
        lz: NDArray[np.int32],
        codename: str,
        seed: int,
        bp_params: BpParams,
        data_err_rate: float,
        code_params: dict[str, Any],
        syndr_err_rate: float | None = None,
        sigma: float | None = None,
        bias: NDArray[np.float64] | None = None,
        experiment: str = "atd",
        decoding_method: str = "atd",
        output_path: str | None = None,
        **kwargs: Any,  # ruff:ignore[any-type]
    ) -> None:
        """Initialize the simulator.

        Args:
            hx: X check matrix.
            lx: X logical operators.
            hz: Z check matrix.
            lz: Z logical operators.
            codename: Name of the code.
            seed: Seed of the random number generator that samples the errors.
            bp_params: Parameters of the BP+OSD decoder.
            data_err_rate: Physical error rate of the data qubits.
            code_params: Code parameters. ``code_params["k"]`` must be positive.
            syndr_err_rate: Syndrome error rate. Give either this or ``sigma``.
            sigma: Standard deviation of the analog syndrome noise. Give either this or ``syndr_err_rate``.
            bias: Relative probabilities of X, Y and Z errors. The default is ``[1, 1, 1]``.
            experiment: Name of the experiment.
            decoding_method: Decoding method. Only ``"atd"`` (analog Tanner graph decoding) is supported.
            output_path: Path of the JSON result file. If None, the simulator writes no file.
            kwargs: ``save_interval`` (number of samples between two saves and convergence checks) and
                ``eb_precision`` (relative error bar at which the simulation stops).

        Raises:
            ValueError: If ``decoding_method`` is not ``"atd"``, if neither or both of ``sigma`` and
                ``syndr_err_rate`` are given, or if ``code_params["k"]`` is not positive.
        """
        if decoding_method != "atd":
            msg = f"decoding_method must be 'atd', got {decoding_method!r}"
            raise ValueError(msg)
        check_code_params(code_params)
        if bias is None:
            bias = np.array([1.0, 1.0, 1.0])
        self.rng = np.random.default_rng(seed)
        self.Hx = hx
        self.Lx = lx
        self.Hz = hz
        self.Lz = lz
        self.codename = codename
        self.data_err_rate = data_err_rate
        self.bias = bias
        self.experiment = experiment
        self.decoding_method = decoding_method
        self.sigma = sigma
        self.outfile = output_path
        if sigma is None:
            if syndr_err_rate is None:
                msg = "Either sigma or ser must be specified"
                raise ValueError(msg)

            self.syndr_err_rate = syndr_err_rate
            synd_err_channel = simulation_utils.error_channel_setup(
                error_rate=self.syndr_err_rate,
                xyz_error_bias=self.bias,
                nr_qubits=1,
            )

        else:
            if syndr_err_rate is not None:
                msg = "Only one of sigma or ser must be specified"
                raise ValueError(msg)

            self.syndr_err_rate = simulation_utils.get_error_rate_from_sigma(sigma)
            synd_err_channel = simulation_utils.error_channel_setup(
                error_rate=self.syndr_err_rate,
                xyz_error_bias=self.bias,
                nr_qubits=1,
            )

        x_synd_err_rate = synd_err_channel[0][0] + synd_err_channel[1][0]  # x + y errors, 1st bit only
        z_synd_err_rate = synd_err_channel[2][0] + synd_err_channel[1][0]  # z + y errors, 1st bit only
        self.x_sigma = simulation_utils.get_sigma_from_syndr_er(x_synd_err_rate)
        self.z_sigma = simulation_utils.get_sigma_from_syndr_er(z_synd_err_rate)

        self.bp_params = bp_params
        self.save_interval = kwargs.get("save_interval", 1_000)
        self.eb_precision = kwargs.get("eb_precision", 1e-1)
        self.input_values = self.__dict__.copy()

        self.n = hx.shape[1]
        self.code_params = code_params
        del self.input_values["Hx"]
        del self.input_values["Lx"]
        del self.input_values["Hz"]
        del self.input_values["Lz"]
        del self.input_values["rng"]

        # single-sided error only, no bias
        self.full_error_channel = simulation_utils.error_channel_setup(
            error_rate=self.data_err_rate,
            xyz_error_bias=self.bias,
            nr_qubits=self.n,
        )
        self.x_decoder = AnalogTannergraphDecoder(
            error_channel=self.full_error_channel[0] + self.full_error_channel[1],  # x + y errors
            pcm=self.Hz,
            sigma=self.x_sigma,
            bp_params=self.bp_params,
        )
        self.z_decoder = AnalogTannergraphDecoder(
            error_channel=self.full_error_channel[2] + self.full_error_channel[1],  # z + y errors
            pcm=self.Hx,
            sigma=self.z_sigma,
            bp_params=self.bp_params,
        )
        self.x_bp_iterations = 0
        self.z_bp_iterations = 0

    def single_sample(self) -> tuple[bool, bool]:
        """Samples and error and decodes once. Returns if the decoding round was successful separately for each side."""
        residual_err: list[NDArray[np.int32]] = [
            np.zeros(self.n).astype(np.int32),
            np.zeros(self.n).astype(np.int32),
        ]  # no residual error
        (
            x_err,
            z_err,
        ) = simulation_utils.generate_err(  # no residual error, only one side needed
            nr_qubits=self.n,
            channel_probs=self.full_error_channel,
            residual_err=residual_err,
            rng=self.rng,
        )

        x_perf_syndr = (self.Hz @ x_err) % 2
        x_noisy_syndr = simulation_utils.get_noisy_analog_syndrome(
            sigma=self.x_sigma, perfect_syndr=x_perf_syndr, rng=self.rng
        )
        x_decoding = self.x_decoder.decode(x_noisy_syndr)[: self.n]
        self.x_bp_iterations += self.x_decoder.bposd_decoder.iter
        x_residual = (x_err + x_decoding) % 2

        z_perf_syndr = (self.Hx @ z_err) % 2
        z_noisy_syndr = simulation_utils.get_noisy_analog_syndrome(
            sigma=self.z_sigma, perfect_syndr=z_perf_syndr, rng=self.rng
        )
        z_decoding = self.z_decoder.decode(z_noisy_syndr)[: self.n]
        self.z_bp_iterations += self.z_decoder.bposd_decoder.iter
        z_residual = (z_err + z_decoding) % 2

        return not simulation_utils.is_logical_err(self.Lz, x_residual), not simulation_utils.is_logical_err(
            self.Lx, z_residual
        )

    def run(self, samples: int) -> dict[str, Any]:
        """Run the simulation."""
        x_success_cnt = 0
        z_success_cnt = 0
        for runs in range(1, samples + 1):
            out = self.single_sample()

            x_success_cnt += int(out[0])
            z_success_cnt += int(out[1])
            if runs % self.save_interval == 0:
                self.save_results(x_success_cnt, z_success_cnt, runs)

                # check convergence only once during each save interval
                if is_converged(
                    x_success_cnt,
                    z_success_cnt,
                    runs,
                    self.code_params,
                    self.eb_precision,
                ):
                    print("Result has converged.")  # ruff:ignore[print]
                    break

        return self.save_results(x_success_cnt, z_success_cnt, runs)  # save final results

    def save_results(self, x_success_cnt: int, z_success_cnt: int, runs: int) -> dict[str, Any]:
        """Compute error rates and error bars, save them to the output file and return them.

        If the output path is None, the method writes no file.
        """
        x_ler, x_ler_eb, x_wer, x_wer_eb = calculate_error_rates(x_success_cnt, runs, self.code_params)
        z_ler, z_ler_eb, z_wer, z_wer_eb = calculate_error_rates(z_success_cnt, runs, self.code_params)
        output = {
            "code_K": self.code_params["k"],
            "code_N": self.code_params["n"],
            "nr_runs": runs,
            "pers": self.data_err_rate,
            "x_sigma": self.x_sigma,
            "z_sigma": self.z_sigma,
            "x_ler": x_ler,
            "x_ler_eb": x_ler_eb,
            "x_wer": x_wer,
            "x_wer_eb": x_wer_eb,
            "x_success_cnt": x_success_cnt,
            "z_ler": z_ler,
            "z_ler_eb": z_ler_eb,
            "z_wer": z_wer,
            "z_wer_eb": z_wer_eb,
            "z_success_cnt": z_success_cnt,
            "bp_params": self.bp_params,
            "x_bp_iterations": self.x_bp_iterations / runs,
            "z_bp_iterations": self.z_bp_iterations / runs,
        }

        output.update(self.input_values)
        simulation_utils.write_results(output, self.outfile)
        return output


def get_analog_pcm(pcm: NDArray[np.int32]) -> NDArray[np.int32]:
    """Constructs apcm = [H | I_m] where I_m is the m x m identity matrix."""
    return np.hstack((pcm, np.identity(pcm.shape[0], dtype=np.int32)))
