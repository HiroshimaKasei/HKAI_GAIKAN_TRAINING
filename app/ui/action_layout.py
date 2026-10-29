"""Wrapping action rows preserve native button sizes and keyboard order."""
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtWidgets import QLayout

class ActionLayout(QLayout):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = []
        self.setSpacing(8)
    def addItem(self, item): self._items.append(item)
    def count(self): return len(self._items)
    def itemAt(self, index): return self._items[index] if 0 <= index < self.count() else None
    def takeAt(self, index): return self._items.pop(index) if 0 <= index < self.count() else None
    def addStretch(self, stretch=0): pass
    def addSpacing(self, size): pass
    def expandingDirections(self): return Qt.Orientation(0)
    def hasHeightForWidth(self): return True
    def heightForWidth(self, width): return self._arrange(QRect(0, 0, width, 0), False)
    def minimumSize(self):
        size = QSize()
        for item in self._items: size = size.expandedTo(item.minimumSize())
        left, top, right, bottom = self.getContentsMargins()
        return size + QSize(left + right, top + bottom)
    def sizeHint(self): return self.minimumSize()
    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, True)
    def _arrange(self, rect, apply):
        left, top, right, bottom = self.getContentsMargins()
        x, y = rect.x() + left, rect.y() + top
        start, line_height = x, 0
        for item in self._items:
            if item.isEmpty(): continue
            size = item.sizeHint()
            if x > start and x + size.width() > rect.right() - right + 1:
                x, y, line_height = start, y + line_height + self.spacing(), 0
            if apply: item.setGeometry(QRect(x, y, size.width(), size.height()))
            x += size.width() + self.spacing()
            line_height = max(line_height, size.height())
        return y - rect.y() + line_height + bottom
