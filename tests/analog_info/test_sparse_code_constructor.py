# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the sparse code constructor's use of the centralized HGP builder."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import mqt.qecc.analog_information_decoding.code_construction.sparse_code_constructor as scc

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def test_create_code_builds_valid_css_code_via_sparse_3d(monkeypatch: pytest.MonkeyPatch) -> None:
    """`create_code` builds commuting X and Z checks for the 3D product of three repetition codes."""
    captured: dict[str, NDArray[np.int32]] = {}

    def _capture(hx: csr_matrix, hz: csr_matrix, _codename: str) -> None:
        captured["hx"] = hx.toarray()
        captured["hz"] = hz.toarray()

    # Redirect the write steps so nothing is persisted to disk.
    monkeypatch.setattr(scc, "_store_code_params", _capture)
    monkeypatch.setattr(scc, "save_code", lambda **_kwargs: None)

    p = csr_matrix(np.array([[1, 1]], dtype=np.int32))
    scc.create_code("hgp", [p, p, p], "unit_test_code")

    hx, hz = captured["hx"], captured["hz"]
    assert hx.shape == (2, 9)
    assert hz.shape == (12, 9)
    assert not np.any((hx @ hz.T) % 2)


def test_create_code_rejects_unknown_constructor() -> None:
    """An unsupported constructor name must raise a clear error."""
    p = csr_matrix(np.array([[1, 1]], dtype=np.int32))
    with pytest.raises(ValueError, match="not implemented"):
        scc.create_code("not_a_constructor", [p, p, p], "unit_test_code")


def test_create_code_saves_matrices_without_logicals(monkeypatch: pytest.MonkeyPatch) -> None:
    """`create_code` saves the check matrices also when it computes no logical operators."""
    monkeypatch.setattr(scc, "_store_code_params", lambda *_args: None)
    saved: list[tuple[str, object, object]] = []
    monkeypatch.setattr(
        scc, "save_code", lambda **kwargs: saved.append((kwargs["codename"], kwargs["lx"], kwargs["lz"]))
    )

    p = csr_matrix(np.array([[1, 1]], dtype=np.int32))
    scc.create_code("hgp", [p, p, p], "c", compute_logicals=False)
    assert saved == [("c", None, None)]


def test_store_code_params_creates_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`_store_code_params` creates the code folder before it writes the code parameters."""
    folder = tmp_path / "codes" / "c"

    def create_outpath(_codename: str) -> str:
        folder.mkdir(parents=True)
        return f"{folder}/"

    monkeypatch.setattr(scc, "create_outpath", create_outpath)
    hx = csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int32))
    hz = csr_matrix(np.zeros((1, 3), dtype=np.int32))
    scc._store_code_params(hx, hz, "c")  # ruff:ignore[private-member-access]
    assert json.loads((folder / "code_params.txt").read_text(encoding="utf-8")) == {"n": 3, "k": 1}


def test_create_code_stores_code_params(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the default arguments, `create_code` writes the code parameters."""
    monkeypatch.setattr(scc, "save_code", lambda **_kwargs: None)
    folder = tmp_path / "codes" / "c"

    def create_outpath(_codename: str) -> str:
        folder.mkdir(parents=True, exist_ok=True)
        return f"{folder}/"

    monkeypatch.setattr(scc, "create_outpath", create_outpath)
    p = csr_matrix(np.array([[1, 1]], dtype=np.int32))
    scc.create_code("hgp", [p, p, p], "c")
    params = json.loads((folder / "code_params.txt").read_text(encoding="utf-8"))
    assert set(params) == {"n", "k"}
