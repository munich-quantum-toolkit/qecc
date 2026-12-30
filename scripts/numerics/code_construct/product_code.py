# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Build check matrices for the code generation scripts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ldpc import mod2
from scipy.sparse import csr_matrix

from mqt.qecc.codes.constructions.hypergraph_product_code import generate_sparse_2d_product_code

if TYPE_CHECKING:
    from numpy.typing import NDArray


def load_seed() -> csr_matrix:
    """Load the seed matrix next to the scripts.

    The matrix comes from
    https://github.com/quantumgizmos/bp_osd/blob/a179e6e86237f4b9cc2c952103fce919da2777c8/examples/codes/classical_seed_codes/mkmn_24_6_10.txt.
    """
    return csr_matrix(np.loadtxt(Path(__file__).with_name("mkmn_24_6_10.txt"), dtype=np.int32))


def code_params(
    hx: csr_matrix | NDArray[np.int_], hz: csr_matrix | NDArray[np.int_], distance: int | None = None
) -> str:
    """Return the parameters used in the example filenames. Raise a ``ValueError`` if the checks do not commute."""
    k = mod2.logicals(hx, hz)[0].shape[0]
    return f"(nan,nan)-[[{hx.shape[1]},{k},{distance or 'nan'}]]"


def hypergraph_product(seed: csr_matrix) -> tuple[csr_matrix, csr_matrix, str]:
    """Build the product of a small seed code with itself and compute its exact distance."""
    hx, hz_t = generate_sparse_2d_product_code(seed, seed)
    hz = hz_t.T.tocsr()
    # For these small seeds, we can enumerate both codes to find the minimum nonzero weight.
    weights = [mod2.row_span(mod2.nullspace(h))[1:].getnnz(axis=1) for h in (seed, seed.T)]
    distance = min(np.concatenate(weights), default=None)
    return hx, hz, code_params(hx, hz, distance)
