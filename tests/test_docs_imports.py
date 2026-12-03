# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test that the MQT QECC imports in the documentation exist."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import re
import sys
from pathlib import Path
from unittest import mock

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"
CODE_BLOCK = re.compile(r"```\{code-(?:cell|block)\}[^\n]*\n(.*?)```", flags=re.DOTALL)


def _documented_imports() -> list[tuple[str, str, str]]:
    """Return (page, module, name) for every `from mqt.qecc... import name` in a code block of the docs."""
    imports: set[tuple[str, str, str]] = set()
    for page in sorted(DOCS.glob("*.md")):
        for block in CODE_BLOCK.findall(page.read_text(encoding="utf-8")):
            # Drop MyST options (":linenos:") and IPython magics, which are not Python.
            code = "\n".join(line for line in block.splitlines() if not line.lstrip().startswith((":", "%", "!")))
            for node in ast.walk(ast.parse(code)):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mqt.qecc"):
                    imports.update((page.name, node.module, alias.name) for alias in node.names)
    return sorted(imports)


@pytest.mark.parametrize(("page", "module", "name"), _documented_imports())
def test_documented_import_exists(page: str, module: str, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each name that a docs page imports from MQT QECC exists in the stated module."""
    # `qsample` is optional. A stub lets the modules that need it import, so the test checks the import path only.
    if importlib.util.find_spec("qsample") is None:
        stub = mock.MagicMock()
        for stub_name, stub_module in (("qsample", stub), ("qsample.callbacks", stub.callbacks)):
            monkeypatch.setitem(sys.modules, stub_name, stub_module)
    imported = importlib.import_module(module)
    # A package can also import one of its submodules, which is not an attribute before the first import.
    is_submodule = hasattr(imported, "__path__") and importlib.util.find_spec(f"{module}.{name}") is not None
    assert hasattr(imported, name) or is_submodule, f"{page} imports {name} from {module}, which does not define it."
