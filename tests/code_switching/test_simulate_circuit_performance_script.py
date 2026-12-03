# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the code-switching evaluation script in scripts/cs_compiler."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from qiskit import QuantumCircuit

if TYPE_CHECKING:
    from types import ModuleType

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "cs_compiler" / "simulate_circuit_performance.py"


@pytest.fixture
def script() -> ModuleType:
    """Load the evaluation script as a module."""
    spec = importlib.util.spec_from_file_location("simulate_circuit_performance", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_trial_compares_naive_and_min_cut_switches(script: ModuleType) -> None:
    """Test that a trial counts the switches of the naive and the min-cut method."""
    qc = QuantumCircuit(2)
    qc.t(0)
    qc.h(1)
    qc.id(1)
    qc.cx(0, 1)

    result = script.run_trial(qc, n_qubits=2, depth=4, seed=0, probs_type="even")

    assert result["naive"] == 1
    # The one-way CX from the sink code to the source code needs no switch.
    assert result["mincut"] == 0
    assert result["abs_saving"] == 1
