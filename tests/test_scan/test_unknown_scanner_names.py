"""Unknown scanner names must not look like a clean scan.

A name that no scanner declares used to match nothing. The report
then had no findings and exit code 0. These tests cover both filter
lists and a custom scanner registered on the engine.
"""

from __future__ import annotations

import pandas as pd
import pytest

from mltk.scan.config import ScanConfig
from mltk.scan.engine import ScanEngine
from mltk.scan.scanners.base import Scanner


class _CustomScanner(Scanner):
    """Scanner registered only for this test."""

    name = "custom_check"
    category = "custom"
    requires: set[str] = frozenset()

    def scan(self, ctx):  # noqa: ARG002
        return []


def _tiny_frame() -> pd.DataFrame:
    """Two numeric rows, enough for context building."""
    return pd.DataFrame({"a": [0.0, 1.0]})


class TestUnknownScannerNames:
    """ScanConfig name filters refuse names the engine cannot run."""

    def test_unknown_enabled_scanner_raises(self) -> None:
        # SCENARIO: enabled_scanners names a scanner that does not exist.
        # WHY: That typo used to run nothing and exit 0.
        # EXPECTED: ValueError lists the typo and a real scanner name.
        engine = ScanEngine(ScanConfig(enabled_scanners=["not-a-scanner"]))
        with pytest.raises(ValueError, match="not-a-scanner") as exc_info:
            engine.scan(None, _tiny_frame())
        message = str(exc_info.value)
        assert "drift" in message
        assert "slice" in message

    def test_unknown_disabled_scanner_raises(self) -> None:
        # SCENARIO: disabled_scanners names a scanner that does not exist.
        # WHY: A typo used to disable nothing and the scan continued.
        # EXPECTED: ValueError lists the typo and a real scanner name.
        engine = ScanEngine(ScanConfig(disabled_scanners=["not-a-scanner"]))
        with pytest.raises(ValueError, match="not-a-scanner") as exc_info:
            engine._resolve_scanners()
        assert "bias" in str(exc_info.value)

    def test_empty_enabled_list_runs_no_scanners(self) -> None:
        # SCENARIO: enabled_scanners is an empty list.
        # WHY: Callers use that list to run zero scanners on purpose.
        # EXPECTED: The scan returns, and the exit code is 0.
        engine = ScanEngine(ScanConfig(enabled_scanners=[]))
        report = engine.scan(None, _tiny_frame())
        assert report.scanners_run == []
        assert report.exit_code == 0

    def test_custom_scanner_name_is_accepted(self) -> None:
        # SCENARIO: extra_scanners adds a name that is not built in.
        # WHY: Validation has to use this engine's classes, not a fixed list.
        # EXPECTED: The custom scanner is selected and no error is raised.
        engine = ScanEngine(
            ScanConfig(enabled_scanners=["custom_check"]),
            extra_scanners=[_CustomScanner],
        )
        selected = engine._resolve_scanners()
        assert [scanner.name for scanner in selected] == ["custom_check"]

    def test_known_enabled_name_is_selected(self) -> None:
        # SCENARIO: enabled_scanners lists the real data scanner.
        # WHY: Refusal of unknown names must keep a valid filter working.
        # EXPECTED: Only the data scanner is selected.
        engine = ScanEngine(ScanConfig(enabled_scanners=["data"]))
        selected = engine._resolve_scanners()
        assert [scanner.name for scanner in selected] == ["data"]
