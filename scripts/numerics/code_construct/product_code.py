# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Build and validate check matrices for the code generation scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ldpc import mod2
from scipy.sparse import csr_matrix

from mqt.qecc.codes.constructions.hypergraph_product_code import generate_sparse_2d_product_code


def load_seed(filename: str) -> csr_matrix:
    """Load the seed matrix from the working directory or use the copy next to the scripts."""
    path = Path(filename)
    if not path.is_file():
        path = Path(__file__).with_name(path.name)
    return csr_matrix(np.loadtxt(path, dtype=np.int32))


def code_params(hx: csr_matrix, hz: csr_matrix, distance: int | None = None) -> str:
    """Validate a CSS code and return the parameters used in the example filenames."""
    lx, lz = mod2.logicals(hx, hz)
    n = hx.shape[1]
    k = n - mod2.rank(hx) - mod2.rank(hz)
    if lx.shape != (k, n) or lz.shape != (k, n):
        msg = "Unexpected number of logical operators"
        raise ValueError(msg)
    if np.any((hx @ lz.T).data % 2) or np.any((hz @ lx.T).data % 2):
        msg = "Logical operators must commute with the stabilizers"
        raise ValueError(msg)
    if not np.array_equal((lx @ lz.T).toarray() % 2, np.eye(k)):
        msg = "Logical X and Z operators must anticommute in pairs"
        raise ValueError(msg)
    return f"(nan,nan)-[[{n},{k},{distance if distance is not None else 'nan'}]]"


def hypergraph_product(seed: csr_matrix) -> tuple[csr_matrix, csr_matrix, str]:
    """Build the product of a small seed code with itself and compute its exact distance."""
    hx, hz_t = generate_sparse_2d_product_code(seed, seed)
    hz = hz_t.T.tocsr()
    # For these small seeds, we can enumerate both codes to find the minimum nonzero weight.
    weights = [mod2.row_span(mod2.nullspace(h))[1:].getnnz(axis=1) for h in (seed, seed.T)]
    nonzero_weights = np.concatenate(weights)
    distance = int(nonzero_weights.min()) if nonzero_weights.size else None
    return hx, hz, code_params(hx, hz, distance)
