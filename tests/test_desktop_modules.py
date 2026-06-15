import importlib.util

import pytest


pytestmark = pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")


def test_desktop_modules_import():
    from src.desktop.main_window import GeoFusionDesktopWindow
    from src.desktop.state import DesktopState

    state = DesktopState()
    assert state.project_name == "未加载项目"
    assert GeoFusionDesktopWindow.__name__ == "GeoFusionDesktopWindow"

