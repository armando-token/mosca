"""Regression tests ensuring `mosca.graphs.*` modules import cleanly without circular ImportError."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "mosca.graphs",
        "mosca.graphs.schema",
        "mosca.graphs.csr",
        "mosca.graphs.controls",
    ],
)
def test_graphs_isolated_import_no_circular_import(module_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Failed isolated import of {module_name}:\n{proc.stderr}"
