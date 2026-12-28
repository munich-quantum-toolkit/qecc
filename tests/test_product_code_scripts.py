# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the product code generators in scripts/numerics/code_construct."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ldpc import protograph
from ldpc.codes import ring_code

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

from scripts.numerics.code_construct.lifted_hgp import BiasTailoredLiftedProduct, LiftedHgp
from scripts.numerics.code_construct.product_code import code_params, hypergraph_product, load_seed


def test_hypergraph_product_parameters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bundled seed and the distance-three toric code keep their filename parameters."""
    monkeypatch.chdir(tmp_path)
    _, _, params = hypergraph_product(load_seed("mkmn_24_6_10.txt"))
    assert params == "(nan,nan)-[[900,36,10]]"
    _, _, params = hypergraph_product(ring_code(3))
    assert params == "(nan,nan)-[[18,2,3]]"


def test_lifted_product_checks() -> None:
    """Lifting a single edge pair gives commuting checks and leaves the distance unspecified."""
    seed = protograph.array([[(0, 1)]])
    code = LiftedHgp(3, seed)
    assert code_params(code.hx, code.hz) == "(nan,nan)-[[6,2,nan]]"

    biased = BiasTailoredLiftedProduct(3, seed)
    assert biased.hx.shape == biased.hz.shape == (6, 6)
    assert not np.any((biased.hx @ biased.hz.T + biased.hz @ biased.hx.T).data % 2)
