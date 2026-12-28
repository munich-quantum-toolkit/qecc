# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Write the Z checks of toric codes."""

from __future__ import annotations

import numpy as np
from ldpc.codes import ring_code
from product_code import hypergraph_product

for i in range(2, 100):
    _, hz, params = hypergraph_product(ring_code(i))
    np.savetxt(f"./toric_{params}_hz.txt", hz.toarray(), fmt="%d")
