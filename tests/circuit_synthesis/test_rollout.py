# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the rollout candidate generator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mqt.qecc.circuit_synthesis.cnot import GreedyCNOTGenerator
from mqt.qecc.circuit_synthesis.elimination import EliminationStrategy, ParallelFilter
from mqt.qecc.circuit_synthesis.operations import CNOT
from mqt.qecc.circuit_synthesis.rollout import RolloutCandidateGenerator

if TYPE_CHECKING:
    from mqt.qecc.circuit_synthesis.elimination import EliminationSequence


def _num_operations(ops: EliminationSequence) -> tuple[int]:
    return (len(ops.operations),)


def test_last_rollout_layer_generator_skips_qubits_of_the_prefix() -> None:
    """In the last rollout layer, the candidate generator skips the qubits of the last layer of the prefix."""
    filters = [ParallelFilter(4)]
    base_strategy = EliminationStrategy(
        termination_criterion=lambda _tableau: True,
        candidate_generator=GreedyCNOTGenerator(2, filters),
        filters=filters,
    )
    generator = RolloutCandidateGenerator(base_strategy, 1, 1, _num_operations)

    child = generator._create_rollout_strategy(CNOT(0, 1))  # ruff:ignore[private-member-access]

    assert isinstance(child.candidate_generator, RolloutCandidateGenerator)
    child_generator = child.candidate_generator.base_strategy.candidate_generator
    assert isinstance(child_generator, GreedyCNOTGenerator)
    assert child_generator.filters
    assert not all(f.should_include(CNOT(0, 2)) for f in child_generator.filters)
    assert all(f.should_include(CNOT(2, 3)) for f in child_generator.filters)
    # The filters of the base strategy keep their state.
    assert filters[0].should_include(CNOT(0, 2))


def test_empty_list_of_rollout_candidates_is_rejected() -> None:
    """An empty list of rollout candidates raises a ValueError."""
    base_strategy = EliminationStrategy(
        termination_criterion=lambda _tableau: True,
        candidate_generator=GreedyCNOTGenerator(2),
    )
    with pytest.raises(ValueError, match="must not be an empty list"):
        RolloutCandidateGenerator(base_strategy, 2, [], _num_operations)
