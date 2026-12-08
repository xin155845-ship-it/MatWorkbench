"""Capture the actual product UI using isolated synthetic projects.

No cloud API, WSL engine, scientific result fixture or existing user directory is
used. Screenshots contain real Qt widgets and the real VTK render, not mockups.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from time import monotonic

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog


class DisplayOnlyRuntime:
    def health(self):
        return {"ready": False, "engines": {}, "message": "界面验收：不连接或执行科研引擎"}

    def configure(self, settings):
        pass

    def submit(self, *args, **kwargs):
        raise AssertionError("Product UI captures must never execute scientific tasks")


def wait_until(app, condition, timeout=12):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        app.processEvents()
        if condition():
            QTest.qWait(60)
            return
        QTest.qWait(10)
    raise AssertionError("实际界面操作超过验收等待时间")


def capture_dialog(dialog: QDialog, path: Path):
    """System capture includes any native child windows, with no image edits."""
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    QApplication.processEvents()
    QTest.qWait(120)
    if not dialog.screen().grabWindow(dialog.winId()).save(str(path), "PNG"):
        raise OSError("无法保存实际对话框截图")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qt-scale-factor", type=float, default=None,
                        help="Optional child-process Qt scale multiplier; does not change Windows display settings")
    args = parser.parse_args()
    if args.qt_scale_factor is not None:
        if not 0.5 <= args.qt_scale_factor <= 3:
            raise ValueError("Qt缩放乘数应在0.5—3之间")
        os.environ["QT_SCALE_FACTOR"] = str(args.qt_scale_factor)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["MATWORK_SKIP_ONBOARDING"] = "1"
    from matwork.backend.service import Service
    from matwork.science.structures import build_si_bulk, build_si_slab, make_supercell
    from matwork.ui.appearance import AppearanceSettings
    from matwork.ui.settings import SettingsDialog
    from matwork.ui.window import MainWindow
    from matwork.ui.workflows import StructureBuilderDialog

    app = QApplication.instance() or QApplication(sys.argv[:1])
    captures = []
    with tempfile.TemporaryDirectory(prefix="matwork-product-ui-") as temporary:
        service = Service(Path(temporary) / "data", runtime=DisplayOnlyRuntime())
        project = service.create_project("界面验收 · 合成Si结构 · 无计算结果")
        initial = service.save_structure(project["id"], build_si_bulk())
        bulk = service.save_structure(project["id"], make_supercell(initial, (2, 2, 2)))
        service.save_structure(project["id"], build_si_slab())
        window = MainWindow(service)
        window.setWindowTitle("MatWorkbench · 真实应用界面 · 合成验收项目")
        window.show()
        wait_until(app, lambda: not window._tasks)
        window.refresh_projects(project["id"])
        wait_until(app, lambda: window._structure is not None and not window._tasks)
        window._set_structure(bulk)
        for theme in ("light", "dark", "minimal"):
            for size in ((1600, 1000), (1000, 650)):
                window.apply_appearance(AppearanceSettings(theme=theme), persist=False)
                window.resize(*size)
                window.show()
                window.raise_()
                window.activateWindow()
                window.statusBar().showMessage("真实应用界面 · 合成验收结构 · 未执行计算 / 未调用AI服务")
                app.processEvents()
                QTest.qWait(150)
                actual = [window.width(), window.height()]
                path = output / f"真实应用-{theme}-{size[0]}x{size[1]}.png"
                window.capture_screenshot(path)
                captures.append({"file": path.name, "type": "actual_application_ui", "theme": theme,
                                 "requested_size": list(size), "actual_size": actual,
                                 "device_pixel_ratio": window.devicePixelRatioF(),
                                 "viewport_size": [window.viewer.vtk.width(), window.viewer.vtk.height()],
                                 "scientific_execution": False, "ai_provider_called": False})
        long_structure = build_si_bulk()
        long_structure.name = "长名称边界验收：Si半导体晶体与表面研究的未优化初始结构及重复超胞版本；" * 3
        long_structure = service.save_structure(project["id"], long_structure)
        window._structures[long_structure.id] = long_structure
        window._set_structure(long_structure)
        window.resize(1000, 650)
        app.processEvents()
        path = output / "真实应用-长名称-1000x650.png"
        window.capture_screenshot(path)
        captures.append({"file": path.name, "type": "actual_application_ui", "case": "long_structure_name",
                         "requested_size": [1000, 650], "actual_size": [window.width(), window.height()],
                         "device_pixel_ratio": window.devicePixelRatioF()})
        empty_project = service.create_project("空项目引导验收")
        window.refresh_projects(empty_project["id"])
        wait_until(app, lambda: window._project_id == empty_project["id"] and not window._tasks)
        assert window.viewer.structure is None
        path = output / "真实应用-空项目-1000x650.png"
        window.capture_screenshot(path)
        captures.append({"file": path.name, "type": "actual_application_ui", "case": "empty_project",
                         "scientific_execution": False, "ai_provider_called": False})
        window.refresh_projects(project["id"])
        wait_until(app, lambda: window._project_id == project["id"] and not window._tasks and window._structure is not None)
        window._set_structure(bulk)
        window.resize(1500, 960)
        window.apply_appearance(AppearanceSettings(theme="dark"), persist=False)
        settings = SettingsDialog(window)
        settings.navigation.setCurrentRow(1)
        path = output / "真实应用-设置-深色.png"
        capture_dialog(settings, path)
        captures.append({"file": path.name, "type": "actual_application_dialog", "dialog": "settings"})
        settings.reject()
        builder = StructureBuilderDialog(window, client=None)
        builder.query.setText("Si金刚石体相，晶格常数5.43Å，2×2×2超胞")
        builder.show()
        builder.propose()
        wait_until(app, lambda: not builder._pending and builder.structure is not None)
        path = output / "真实应用-一句话建模-待确认.png"
        capture_dialog(builder, path)
        captures.append({"file": path.name, "type": "actual_application_dialog", "dialog": "structure_recipe",
                         "atoms": len(builder.structure.sites), "mode": "deterministic_rule",
                         "structure_saved": False, "scientific_execution": False, "ai_provider_called": False})
        builder.reject()
        wait_until(app, lambda: not window._tasks)
        window.close()
        app.processEvents()
    report = {"description": "真实Qt/VTK应用截图；数据为独立临时目录中的合成Si结构，未连接用户数据、云API或科研引擎",
              "screenshot_method": "MainWindow native VTK render capture; dialogs captured by QScreen",
              "qt_scale_factor_override": args.qt_scale_factor,
              "captures": captures}
    report_path = output / "真实界面验收记录.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "captures": len(captures)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
