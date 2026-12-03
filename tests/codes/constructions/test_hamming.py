# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test the CSSCode class."""

from __future__ import annotations

import pytest

from mqt.qecc.codes import (
    construct_iceberg_code,
    construct_many_hypercube_code,
    construct_quantum_hamming_code,
)


def test_hamming_code() -> None:
    """Test that the Hamming code is constructed as a valid CSS code."""
    code = construct_quantum_hamming_code(3)
    assert code.n == 7
    assert code.k == 1
    assert code.distance == 3


def test_many_hypercube_code_level_1() -> None:
    """Test that the many-hypercube code."""
    code = construct_many_hypercube_code(1)
    assert code.n == 6
    assert code.k == 4
    assert code.distance == 2
    iceberg = construct_iceberg_code(3)
    assert code == iceberg


@pytest.mark.parametrize("r", [-1, 0, 1, 2])
def test_hamming_code_invalid_parameter(r: int) -> None:
    """Test that a Hamming construction parameter below 3 raises a ValueError."""
    with pytest.raises(ValueError, match="r must be at least 3"):
        construct_quantum_hamming_code(r)


def test_iceberg_code() -> None:
    """Test that the smallest Iceberg code is the [[4, 2, 2]] code."""
    code = construct_iceberg_code(2)
    assert code.n == 4
    assert code.k == 2
    assert code.distance == 2


@pytest.mark.parametrize("m", [-1, 0, 1])
def test_iceberg_code_invalid_parameter(m: int) -> None:
    """Test that an Iceberg code parameter below 2 raises a ValueError."""
    with pytest.raises(ValueError, match="m must be at least 2"):
        construct_iceberg_code(m)


@pytest.mark.parametrize("level", [-1, 0])
def test_many_hypercube_code_invalid_level(level: int) -> None:
    """Test that a many-hypercube code level below 1 raises a ValueError."""
    with pytest.raises(ValueError, match="level must be at least 1"):
        construct_many_hypercube_code(level)


def test_many_hypercube_code_level_2() -> None:
    """Test that the many-hypercube code."""
    code = construct_many_hypercube_code(2)
    assert code.n == 36
    assert code.k == 16
    assert code.distance == 4
