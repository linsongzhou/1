import os


def test_existing_gui_can_be_instantiated_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest = __import__("pytest")
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication

    from point_cloud_processing_engine import PointCloudProcessingEngine

    app = QApplication.instance() or QApplication([])
    window = PointCloudProcessingEngine()

    assert window.pages.count() >= 7
    assert hasattr(window, "last_jrc_analysis")
    assert hasattr(window, "last_jrc_metrics")
    window.close()
    app.processEvents()
