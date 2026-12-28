# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Write both check matrices of a hypergraph product code."""

from __future__ import annotations

import numpy as np
from numerics.code_construct.product_code import hypergraph_product, load_seed

seed = load_seed("mkmn_24_6_10.txt")
hx, hz, params = hypergraph_product(seed)
print(params)
print(hx)
print(hz)
np.savetxt(f"./hgp_{params}_hz.txt", hz.toarray(), fmt="%d")
np.savetxt(f"./hgp_{params}_hx.txt", hx.toarray(), fmt="%d")
