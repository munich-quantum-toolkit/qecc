# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Shared test setup for MQT QECC."""

from __future__ import annotations

import matplotlib as mpl

# The tests draw figures but never show them. The default backend on Windows is TkAgg, which needs a Tcl/Tk
# installation that the CI runners do not always provide. Agg needs no display and no Tcl/Tk.
mpl.use("Agg")
