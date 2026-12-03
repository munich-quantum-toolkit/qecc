# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Constructions of various known stabilizer codes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.css_code import CSSCode

if TYPE_CHECKING:
    import numpy.typing as npt


def construct_quantum_hamming_code(r: int) -> CSSCode:
    """Construct a quantum Hamming code.

    Args:
        r: Hamming construction parameter. Must be at least 3.

    Returns:
        The [[2^r-1, 2^r-2r-1, 3]] quantum Hamming code.

    Raises:
        ValueError: If ``r`` is smaller than 3.
    """
    if r < 3:
        msg = f"The Hamming construction parameter r must be at least 3, got {r}."
        raise ValueError(msg)
    h = _hamming_code_checks(r)
    return CSSCode(h, h, 3)


def construct_iceberg_code(m: int) -> CSSCode:
    """Return the [[2m, 2m-2, 2]] Iceberg code.

    The Iceberg code is a CSS code with stabilizer generators X^2m and Z^2m.
    https://errorcorrectionzoo.org/c/iceberg

    Args:
        m: Half the number of physical qubits. Must be at least 2, because for m=1 the code has no logical qubits.

    Returns:
        The [[2m, 2m-2, 2]] Iceberg code.

    Raises:
        ValueError: If ``m`` is smaller than 2.
    """
    if m < 2:
        msg = f"The Iceberg code parameter m must be at least 2, got {m}."
        raise ValueError(msg)
    n = 2 * m
    h = np.array([[1] * n], dtype=np.int8)
    return CSSCode(h, h, 2)


def construct_many_hypercube_code(level: int) -> CSSCode:
    """Return the [[6^l, 4^l, 2^l]] level l many-hypercube code (https://arxiv.org/abs/2403.16054).

    This code is obtained by (l-1)-fold concatenation of the [[6,4,2]] iceberg code with itself.

    Args:
        level: Concatenation level l. Must be at least 1.

    Returns:
        The [[6^l, 4^l, 2^l]] many-hypercube code.

    Raises:
        ValueError: If ``level`` is smaller than 1.
    """
    if level < 1:
        msg = f"The many-hypercube code level must be at least 1, got {level}."
        raise ValueError(msg)
    code = construct_iceberg_code(3)

    for _ in range(1, level):
        sx = np.hstack([code.Lx] * 6, dtype=np.int8)
        sx_rem = np.kron(np.eye(6, dtype=np.int8), code.Hx)
        sx = np.vstack((sx, sx_rem), dtype=np.int8)
        sz = sx
        code = CSSCode(sx, sz, code.distance * 2)
    return code


def _hamming_code_checks(r: int) -> npt.NDArray[np.int8]:
    """Return the check matrix for the [2^r-1, 2^r-r-1, 3] Hamming code."""
    n = 2**r - 1
    h = np.zeros((r, n), dtype=int)
    # columns are all binary strings up to 2^r
    for i in range(1, n + 1):
        h[:, i - 1] = np.array([int(x) for x in f"{i:b}".zfill(r)])

    return h
