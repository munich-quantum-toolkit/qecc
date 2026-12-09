# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""The entry point ``synthesize_ft_prep`` on the Steane code: a short search returns a front of FT circuits."""

from __future__ import annotations

import itertools
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import stim

from mqt.qecc import CSSCode
from mqt.qecc.circuit_synthesis import heuristic_prep_circuit
from mqt.qecc.circuit_synthesis.ft_search import synthesize_ft_prep
from mqt.qecc.circuit_synthesis.ft_search._core import moves, search
from mqt.qecc.circuit_synthesis.ft_search._core.circuit import Circuit
from mqt.qecc.circuit_synthesis.ft_search._core.verify import check_ft, check_noiseless, state_of_code

if TYPE_CHECKING:
    from mqt.qecc.circuit_synthesis.ft_search._core.config import Profile


def stop_after(monkeypatch: pytest.MonkeyPatch, jobs: int) -> None:
    """End the search's time budget once ``jobs`` jobs have finished, however slow the machine is.

    The search's clock jumps past every deadline after the wait that brings the count of finished jobs to ``jobs``.
    The restart group and the re-scoring run at each step of the search loop.
    """
    real_wait = search.wait
    finished = [0]
    offset = [0.0]

    def wait(*args: object, **kwargs: object) -> tuple[set, set]:
        done, not_done = real_wait(*args, **kwargs)  # ty: ignore[invalid-argument-type]  (passed through)
        finished[0] += len(done)
        if finished[0] >= jobs:
            offset[0] = 1e9
        return done, not_done

    clock = SimpleNamespace(time=lambda: time.time() + offset[0], sleep=time.sleep)
    monkeypatch.setattr(search, "wait", wait)
    monkeypatch.setattr(search, "time", clock)
    monkeypatch.setattr(search, "RESTART_EVERY", 0.0)
    monkeypatch.setattr(search, "RESCORE_EVERY", 0.0)


def without_criger_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave out the Criger moves, which take seconds each without numba's compiler.

    The tests of the moves and solvers cover the Criger moves.
    """
    real_families = moves.families

    def families(prof: Profile) -> dict:
        return {k: v for k, v in real_families(prof).items() if k != "criger"}

    monkeypatch.setattr(moves, "families", families)


@pytest.mark.parametrize(("zero_state", "jobs"), [(True, 50), (False, 30)])
def test_short_search(zero_state: bool, jobs: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A short search with two workers finds a front of FT Steane circuits, also without numba's compiler.

    The front has one circuit per depth, each deeper one with fewer operations. The search ends after ``jobs`` jobs and
    makes no Criger moves.
    """
    stop_after(monkeypatch, jobs)
    without_criger_moves(monkeypatch)
    code = CSSCode.from_code_name("Steane")
    front = synthesize_ft_prep(code, zero_state=zero_state, seconds=60, workers=2)
    assert front
    assert [f.depth for f in front] == sorted({f.depth for f in front})  # one circuit per depth, by depth
    assert all(a.ops > b.ops for a, b in itertools.pairwise(front))  # deeper only if fewer operations
    state = state_of_code(code, zero_state=zero_state)
    for f in front:
        insts = [x for x in f.circuit.flattened() if isinstance(x, stim.CircuitInstruction)]
        used = {t.value for inst in insts for t in inst.targets_copy() if t.is_qubit_target}
        assert used == set(range(f.circuit.num_qubits)) == set(range(f.qubits))  # ancillas numbered after the data
        assert f.cnots + f.measurements == f.ops
        c = Circuit.from_stim(f.circuit, data=list(range(code.n)))
        check_noiseless(c, state)
        assert check_ft(c, state, 1).ok


def test_t_needs_a_distance() -> None:
    """Without t, a code without a distance raises a ValueError that asks for t or a distance."""
    steane = CSSCode.from_code_name("Steane")
    code = CSSCode(Hx=steane.Hx, Hz=steane.Hz)
    with pytest.raises(ValueError, match="give t or a code of distance 3 or more"):
        synthesize_ft_prep(code)


@pytest.mark.parametrize("t", [0, 4])
def test_t_outside_the_supported_range(t: int) -> None:
    """The search supports 1 to 3 faults."""
    with pytest.raises(ValueError, match="1 to 3"):
        synthesize_ft_prep(CSSCode.from_code_name("Steane"), t=t)


def test_unknown_synthesis_mode() -> None:
    """An unknown mode is reported before the search starts, also when start circuits are given."""
    code = CSSCode.from_code_name("Steane")
    prep = heuristic_prep_circuit(code).circ.to_stim_circuit()
    with pytest.raises(ValueError, match="unknown synthesis mode 'no_such_tool'"):
        synthesize_ft_prep(code, preps=[prep], synth=[("no_such_tool", 1)])


def test_start_circuit_must_prepare_the_state() -> None:
    """A start circuit for the wrong state is a ValueError that names the circuit."""
    code = CSSCode.from_code_name("Steane")
    with pytest.raises(ValueError, match="start circuit 0"):
        synthesize_ft_prep(code, preps=[stim.Circuit("R 0 1 2 3 4 5 6")])


def test_not_a_css_code() -> None:
    """Only CSS codes are accepted."""
    with pytest.raises(TypeError, match="CSSCode"):
        synthesize_ft_prep("Steane")  # ty: ignore[invalid-argument-type]  (a wrong type on purpose)


def test_ctrl_c_returns_the_front_so_far(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl-C while the search waits for its workers ends the search; nothing found yet gives an empty front."""

    def interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(search, "wait", interrupt)
    with pytest.warns(UserWarning, match="no fault-tolerant circuit"):
        assert synthesize_ft_prep(CSSCode.from_code_name("Steane"), synth=[("greedy", 1)], seconds=60, workers=1) == []
