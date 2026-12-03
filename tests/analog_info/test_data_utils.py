# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the data utilities of analog information decoding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mqt.qecc.analog_information_decoding.utils.data_utils import (
    check_code_params,
    create_outpath,
    merge_json_files,
    merge_json_files_x,
    merge_json_files_xz,
    merge_json_files_z,
)

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ("merge", "runs_key"),
    [
        (merge_json_files, "nr_runs"),
        (merge_json_files_x, "nr_runs"),
        (merge_json_files_z, "nr_runs"),
        (merge_json_files_xz, "x_runs"),
    ],
)
@pytest.mark.parametrize("relative", [True, False])
def test_merge_json_files(
    merge: Callable[[str], None], runs_key: str, relative: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The merge functions add up the runs of all result files of a data point, for relative and absolute paths."""
    monkeypatch.chdir(tmp_path)
    point = tmp_path / "code" / "per_0.1"
    point.mkdir(parents=True)
    record = {"nr_runs": 10, "x_success_cnt": 9, "z_success_cnt": 8, "code_K": 1}
    (point / "id_0.json").write_text(json.dumps(record), encoding="utf-8")
    (point / "id_1.json").write_text(json.dumps(record), encoding="utf-8")
    (point / "id_2.json").write_text("", encoding="utf-8")

    merge("code" if relative else str(tmp_path / "code"))

    merged = json.loads((tmp_path / "code.json").read_text(encoding="utf-8"))
    assert len(merged) == 1
    assert merged[0][runs_key] == 20


def test_create_outpath_with_x_and_z_sigma(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The result file is in the folder of the data point, not next to it."""
    monkeypatch.chdir(tmp_path)
    outpath = Path(create_outpath(codename="code", data_err_rate=0.1, x_sigma=0.2, z_sigma=0.3))
    assert outpath.name == "id_0.json"
    assert outpath.parent.name == "per_1.000e-01_x_sigma_2.000e-01_z_sigma_3.000e-01"


def test_check_code_params() -> None:
    """A code without logical qubits is rejected."""
    check_code_params({"n": 7, "k": 1})
    with pytest.raises(ValueError, match="must be positive"):
        check_code_params({"n": 7, "k": 0})


def test_merge_json_files_warns_about_invalid_json(tmp_path: Path) -> None:
    """A result file with incomplete JSON is skipped with a warning, an empty result file without one."""
    point = tmp_path / "code" / "per_0.1"
    point.mkdir(parents=True)
    record = {"nr_runs": 10, "x_success_cnt": 9, "z_success_cnt": 8, "code_K": 1}
    (point / "id_0.json").write_text(json.dumps(record), encoding="utf-8")
    (point / "id_1.json").write_text("", encoding="utf-8")
    (point / "id_2.json").write_text('{"nr_runs": 1', encoding="utf-8")

    with pytest.warns(UserWarning, match="id_2.json"):
        merge_json_files(str(tmp_path / "code"))

    assert json.loads((tmp_path / "code.json").read_text(encoding="utf-8"))[0]["nr_runs"] == 10
