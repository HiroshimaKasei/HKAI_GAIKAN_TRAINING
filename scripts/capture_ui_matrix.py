"""Capture eight pages in EN/JA, dark and light, at logical sizes; not physical DPI certification."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QAbstractButton, QScrollArea, QTabWidget
from PySide6.QtCore import QPoint
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.ui.main_window import MainWindow
from app.ui.styles import APP_STYLE, THEMES
MATRIX = [(1920,1280,1),(1920,1280,1.25),(1920,1280,1.5),(1920,1080,1),(1920,1080,1.25),(1600,900,1),(1600,900,1.25),(1280,800,1),(2560,1440,1.5)]
def _inspect_visible_page(area):
    QApplication.processEvents()
    area.widget().layout().activate()
    QApplication.processEvents()
    failures=[]
    for button in area.widget().findChildren(QAbstractButton):
        if not button.isVisible(): continue
        parent=button.parentWidget(); ancestors=[]
        while parent is not None:
            if isinstance(parent,QScrollArea):
                ancestors.append(parent); parent.ensureWidgetVisible(button,4,4); QApplication.processEvents()
            parent=parent.parentWidget()
        for scroll in ancestors:
            rect=button.rect().translated(button.mapTo(scroll.viewport(),QPoint()))
            if not scroll.viewport().rect().contains(rect):
                failures.append(button.objectName() or button.text()); break
    return {'horizontal_overflow':area.horizontalScrollBar().maximum(),'unreachable_actions':sorted(set(failures))}
def inspect_page(area):
    results = [_inspect_visible_page(area)]
    advanced = area.widget().findChild(QAbstractButton, "AdvancedToggle")
    if advanced is not None:
        previous = advanced.isChecked()
        advanced.setChecked(True)
        results.append(_inspect_visible_page(area))
        advanced.setChecked(previous)
    for tabs in area.widget().findChildren(QTabWidget):
        previous = tabs.currentIndex()
        for index in range(tabs.count()):
            tabs.setCurrentIndex(index)
            results.append(_inspect_visible_page(area))
        tabs.setCurrentIndex(previous)
    return {"horizontal_overflow": max(result["horizontal_overflow"] for result in results),
            "unreachable_actions": sorted({action for result in results for action in result["unreachable_actions"]})}

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',type=Path,default=Path('work/ui-matrix'))
    parser.add_argument('--theme',choices=THEMES,action='append',help='Theme to capture; repeat for several. Default: every theme.')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    app=QApplication.instance() or QApplication([]); app.setStyleSheet(APP_STYLE); records=[]
    with TemporaryDirectory() as directory:
        window=MainWindow(SettingsManager(),ProjectManager(Path(directory))); window.set_advanced_mode(True,notify=False); window.show()
        long_path='C:/inspection data/' + 'production lot Japanese path /'*12 + 'images'
        for widgets in window.dataset_page.role_widgets.values(): widgets['path'].setText(long_path)
        window.inference_page.input_label.setText(long_path)
        for theme in (args.theme or THEMES):
            window.set_theme(theme,notify=False); app.processEvents()
            for language in ('en','ja'):
                window.set_ui_language(language)
                for width,height,scale in MATRIX:
                    window.resize(int(width/scale),int((height-80)/scale))
                    for index,(title,_) in enumerate(window.PAGE_DEFINITIONS):
                        window.navigation.setCurrentRow(index); app.processEvents(); area=window.page_scroll_areas[title]
                        name=f'{theme}-{language}-{width}x{height}-{scale}-{index}'
                        for scroll in [area, *area.findChildren(QScrollArea)]:
                            scroll.verticalScrollBar().setValue(0)
                            scroll.horizontalScrollBar().setValue(0)
                        app.processEvents()
                        window.grab().save(str(args.output/f'{name}.png'))
                        for tabs in area.widget().findChildren(QTabWidget):
                            previous = tabs.currentIndex()
                            for tab_index in range(tabs.count()):
                                tabs.setCurrentIndex(tab_index)
                                app.processEvents()
                                window.grab().save(str(args.output/f'{name}-tab-{tab_index}.png'))
                            tabs.setCurrentIndex(previous)
                        advanced = area.widget().findChild(QAbstractButton, "AdvancedToggle")
                        if advanced is not None:
                            advanced.setChecked(True)
                            app.processEvents()
                            window.grab().save(str(args.output/f'{name}-advanced.png'))
                            advanced.setChecked(False)
                        records.append({'case':name,'theme':theme,'page':title,'actual_width':window.width(),'requested_width':int(width/scale),**inspect_page(area)})
        window.close()
    (args.output/'geometry.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps([r for r in records if r['horizontal_overflow'] or r['unreachable_actions']],indent=2))
if __name__=='__main__': main()
