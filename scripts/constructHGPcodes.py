# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["bposd==2.1", "ldpc>=2.3.10,<3", "numpy>=1.24.1"]
# ///

"""Construction of HGP codes."""

from __future__ import annotations

import numpy as np
from bposd.hgp import hgp

# med sized HGP code from

h = np.loadtxt("./mkmn_24_6_10.txt").astype(int)
seed_code = np.loadtxt("./mkmn_24_6_10.txt").astype(int)
# print(seed_code)
qcode = hgp(seed_code, compute_distance=True)
qcode.test()
print(qcode.code_params)
print(qcode.hx)
print("hx:")
print(qcode.hz)
np.savetxt(f"./hgp_{qcode.code_params}_hz.txt", qcode.hz.toarray(), fmt="%d", newline="\n")
np.savetxt(f"./hgp_{qcode.code_params}_hx.txt", qcode.hx.toarray(), fmt="%d", newline="\n")

# larger code
# a1 = pt.array([
#     [(0), (11), (7), (12)],
#     [(1), (8), (1), (8)],
#     [(11), (0), (4), (8)],
#     [(6), (2), (4), (12)]])
# H = a1.to_binary(lift_parameter=13)
# qcode = hgp(H, H, compute_distance=True)
# qcode.test()
# np.savetxt(f"./hgp_{qcode.code_params}_hz.txt", qcode.hz.toarray(), fmt='%d', newline='\n')
