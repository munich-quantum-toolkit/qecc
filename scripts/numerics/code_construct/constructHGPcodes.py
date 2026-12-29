# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Write the X checks of two hypergraph product codes.

The bundled seed matrix comes from
https://github.com/quantumgizmos/bp_osd/blob/a179e6e86237f4b9cc2c952103fce919da2777c8/examples/codes/classical_seed_codes/mkmn_24_6_10.txt.

The protograph comes from
https://github.com/quantumgizmos/bias_tailored_qldpc/blob/0f0b1e13e6ae8248b7d1be89f7e54a49f013060c/README.md#L452-L456.
"""

from __future__ import annotations

import ldpc.protograph as pt
import numpy as np
from product_code import hypergraph_product, load_seed
from scipy.sparse import csr_matrix

seed = load_seed("examples/mkmn_24_6_10.txt")
hx, _, params = hypergraph_product(seed)
print(params)
print(hx)
np.savetxt(f"./hgp_{params}_hx.txt", hx.toarray(), fmt="%d")

a1 = pt.array([
    [0, 11, 7, 12],
    [1, 8, 1, 8],
    [11, 0, 4, 8],
    [6, 2, 4, 12],
])
hx, _, params = hypergraph_product(csr_matrix(a1.to_binary(lift_parameter=10)))
np.savetxt(f"./hgp_{params}_hx.txt", hx.toarray(), fmt="%d")
