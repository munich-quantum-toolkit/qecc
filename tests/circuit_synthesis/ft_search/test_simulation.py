# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Noisy simulation of a found circuit with MQT QECC's simulator (``simulation``)."""

from __future__ import annotations

import csv
import functools
import json
from pathlib import Path

import numpy as np
import pytest
import stim

from mqt.qecc import CSSCode
from mqt.qecc.circuit_synthesis.ft_search._core.blocks import dual
from mqt.qecc.circuit_synthesis.ft_search._core.verify import CSSState, check_noiseless
from mqt.qecc.circuit_synthesis.ft_search.simulation import logical_error_rate
from mqt.qecc.circuit_synthesis.ft_search.synth import candidates
from mqt.qecc.circuit_synthesis.simulation import LutDecoder, VerificationNDFTStatePrepSimulator

STORED = Path(__file__).resolve().parents[3] / "scripts" / "ft_stateprep" / "front_search"


def _steane_zero() -> tuple:
    code = CSSCode.from_code_name("Steane")
    hx = np.asarray(code.Hx, dtype=np.uint8)
    state = CSSState(hx, dual(hx))  # logical zero: the uniform superposition over the X checks
    circ = candidates(hx, "greedy", 1)[0]
    check_noiseless(circ, state)
    return code, circ.to_stim()


def test_noiseless_prep_has_no_logical_errors() -> None:
    """A noiseless prep has no logical errors and keeps every shot."""
    code, circ = _steane_zero()
    ler, acc, errors, _ = logical_error_rate(circ, code, 0.0, shots=2000, min_errors=0)
    assert (ler, acc, errors) == (0.0, 1.0, 0)


def test_unverified_prep_has_logical_errors() -> None:
    """Without checks every shot is kept, and a single fault can cause a logical error."""
    code, circ = _steane_zero()
    ler, acc, errors, _ = logical_error_rate(circ, code, 0.01, shots=20000, min_errors=0)
    assert acc == 1.0  # ruff: ignore[float-equality-comparison]  (every shot is kept)
    assert errors > 0
    assert 0 < ler < 0.2


def test_max_shots_caps_the_sampling() -> None:
    """Sampling stops at ``max_shots`` when the requested errors do not occur."""
    code, circ = _steane_zero()
    *_, errors, shots = logical_error_rate(circ, code, 0.0, shots=1000, min_errors=5, max_shots=3000)
    assert (errors, shots) == (0, 3000)


def test_detectors_read_their_own_measurements() -> None:
    """A detector reads its own measurement when an as-soon-as-possible schedule could measure a later qubit first."""
    code, circ = _steane_zero()
    # qubit 8 is ready for its measurement before qubit 7; the detector checks qubit 7 only
    circ += stim.Circuit("R 7 8\nH 7\nH 7\nM 7\nX 8\nM 8\nDETECTOR rec[-2]")
    ler, acc, errors, _ = logical_error_rate(circ, code, 0.0, shots=1000, min_errors=0)
    assert (ler, acc, errors) == (0.0, 1.0, 0)


@functools.cache
def _stored_code(name: str) -> CSSCode:
    c = json.loads((STORED / "codes" / f"{name}.json").read_text(encoding="utf-8"))
    m = {key: np.array(c[key], dtype=np.int8) for key in ("Hx", "Hz", "Lx", "Lz")}
    return CSSCode(Hx=m["Hx"], Hz=m["Hz"], Lx=m["Lx"], Lz=m["Lz"], distance=c["d"])


@pytest.mark.parametrize(
    "row",
    list(csv.DictReader((STORED / "index.csv").read_text(encoding="utf-8").splitlines())),
    ids=lambda row: row["file"].removeprefix("circuits/"),
)
def test_stored_circuit_fits_the_simulator(row: dict[str, str]) -> None:
    """Every stored circuit of the front search uses each of its qubit indices: the simulator finds the code's qubits."""
    code = _stored_code(row["code"])
    circ = stim.Circuit.from_file(STORED / row["file"])
    assert circ.num_qubits == int(row["qubits"])
    sim = VerificationNDFTStatePrepSimulator(circ, code, decoder=LutDecoder(code, init_luts=False))
    assert sim.data_qubits == list(range(code.n))
