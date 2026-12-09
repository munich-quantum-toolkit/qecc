# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test the syndrome methods of the color codes."""

from __future__ import annotations

import numpy as np
import pytest

from mqt.qecc.codes import HexagonalColorCode


@pytest.fixture
def d3_hexcode() -> HexagonalColorCode:
    """Return the hexagonal color code with distance 3."""
    return HexagonalColorCode(distance=3)


def test_color_code_syndromes(d3_hexcode: HexagonalColorCode) -> None:
    """get_syndrome takes a Pauli string, as for every stabilizer code, and get_binary_syndrome a binary vector.

    The generators list the X checks first, and the X checks detect a Z error.
    """
    error = np.zeros(d3_hexcode.n, dtype=np.int8)
    error[0] = 1
    binary_syndrome = d3_hexcode.get_binary_syndrome(error)
    syndrome = d3_hexcode.get_syndrome("Z" + "I" * (d3_hexcode.n - 1))

    num_faces = d3_hexcode.H.shape[0]
    assert syndrome.shape == (2 * num_faces,)
    assert np.array_equal(syndrome[:num_faces], binary_syndrome)
    assert not syndrome[num_faces:].any()


def test_color_code_binary_get_syndrome_is_deprecated(d3_hexcode: HexagonalColorCode) -> None:
    """A binary vector still works with get_syndrome, but gives a DeprecationWarning."""
    error = np.zeros(d3_hexcode.n, dtype=np.int8)
    error[0] = 1
    with pytest.warns(DeprecationWarning, match="Use get_binary_syndrome instead"):
        syndrome = d3_hexcode.get_syndrome(error)
    assert np.array_equal(syndrome, d3_hexcode.get_binary_syndrome(error))
