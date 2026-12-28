# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Write the check matrices of a lifted product code."""

from __future__ import annotations

import ldpc.protograph as pt
import numpy as np
from lifted_hgp import LiftedHgp
from product_code import code_params

a1 = pt.array([
    [0, 11, 7, 12],
    [1, 8, 1, 8],
    [11, 0, 4, 8],
    [6, 2, 4, 12],
])

qcode = LiftedHgp(lift_parameter=32, a=a1, b=a1)
params = code_params(qcode.hx, qcode.hz)
np.savetxt(f"./lp_{params}_hz.txt", qcode.hz.toarray(), fmt="%d")
np.savetxt(f"./lp_{params}_hx.txt", qcode.hx.toarray(), fmt="%d")
