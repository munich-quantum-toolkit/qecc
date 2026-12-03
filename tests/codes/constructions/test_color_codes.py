# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test the distance checks of the color code constructions."""

from __future__ import annotations

import pytest

from mqt.qecc.codes import HexagonalColorCode, InvalidDistanceError, SquareOctagonColorCode


@pytest.mark.parametrize("code_class", [HexagonalColorCode, SquareOctagonColorCode])
@pytest.mark.parametrize("distance", [3, 5, 7])
def test_color_code_odd_distance(code_class: type[HexagonalColorCode | SquareOctagonColorCode], distance: int) -> None:
    """Test that an odd distance of at least 3 gives a code with one logical qubit."""
    code = code_class(distance)
    assert code.k == 1
    assert code.distance == distance


@pytest.mark.parametrize("code_class", [HexagonalColorCode, SquareOctagonColorCode])
@pytest.mark.parametrize("distance", [-1, 0, 1, 2, 4, 6])
def test_color_code_invalid_distance(
    code_class: type[HexagonalColorCode | SquareOctagonColorCode], distance: int
) -> None:
    """Test that an even distance or a distance smaller than 3 raises an InvalidDistanceError."""
    with pytest.raises(InvalidDistanceError, match="odd integer of at least 3"):
        code_class(distance)
