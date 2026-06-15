from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    try:
        from PySide6.QtWidgets import QApplication
    except Exception as exc:
        print("未能导入 PySide6。请先执行：pip install -r requirements-desktop.txt")
        print(exc)
        return 1

    from src.desktop.main_window import GeoFusionDesktopWindow

    app = QApplication(sys.argv)
    app.setApplicationName("GeoFusion3D V2.0 Desktop")
    window = GeoFusionDesktopWindow()
    window.resize(1380, 860)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

