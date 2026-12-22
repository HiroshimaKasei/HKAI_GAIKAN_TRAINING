"""Compare Models page: train several anomaly-detection models and read their results side by side."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.model_comparison import (
    COMPARISON_MODELS,
    ComparedRun,
    default_selection,
    format_duration,
    local_time_text,
    same_data_basis,
)
from app.ui.action_layout import ActionLayout
from app.ui.charts import BarComparisonChart, BarRow, ChartWidget

NOT_MEASURED = "Not measured"


class ComparePage(QWidget):
    """Queue models for training and compare the completed runs of the open project."""

    train_models_requested = Signal(list)
    cancel_queue_requested = Signal()
    use_run_requested = Signal(str)
    refresh_requested = Signal()
    ui_text_changed = Signal()

    COLUMNS = (
        "Compare",
        "Model",
        "Trained",
        "Defects detected",
        "False alarms",
        "AUROC",
        "Training time",
        "Inspection time",
        "Verdict",
    )

    def __init__(self) -> None:
        super().__init__()
        self._translate: Callable[[str], str] = lambda text: text
        self._runs: list[ComparedRun] = []
        self._checked: set[str] = set()
        self._queue_running = False
        self._busy = False
        self._project_open = False
        self._queue_status = ""
        self._basis_message = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(14)

        self.intro_label = QLabel(
            "Train different models on the same images, then compare how many defects each one finds, "
            "how many good parts it rejects, and how fast it is."
        )
        self.intro_label.setObjectName("ModelSupport")
        self.intro_label.setWordWrap(True)
        root.addWidget(self.intro_label)

        train_group = QGroupBox("1. Train Models to Compare")
        train_layout = QVBoxLayout(train_group)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(4)
        self.model_checks: dict[str, QCheckBox] = {}
        for row, model in enumerate(COMPARISON_MODELS):
            check = QCheckBox(model.title)
            check.setProperty("uiTechnical", True)
            check.setChecked(model.selected_by_default)
            check.toggled.connect(self._update_actions)
            description = QLabel(model.description)
            description.setObjectName("QuickHint")
            description.setWordWrap(True)
            grid.addWidget(check, row, 0)
            grid.addWidget(description, row, 1)
            self.model_checks[model.key] = check
        grid.setColumnStretch(1, 1)
        train_layout.addLayout(grid)
        self.queue_note_label = QLabel(
            "The models are trained one after another with the project's images, split and threshold settings. "
            "The project's own model setting is put back when the comparison finishes."
        )
        self.queue_note_label.setObjectName("ModelSupport")
        self.queue_note_label.setWordWrap(True)
        train_layout.addWidget(self.queue_note_label)
        actions = ActionLayout()
        self.train_button = QPushButton("Train Selected Models")
        self.train_button.setObjectName("PrimaryButton")
        self.cancel_queue_button = QPushButton("Stop After Current Model")
        self.cancel_queue_button.setEnabled(False)
        self.queue_status_label = QLabel("")
        self.queue_status_label.setObjectName("ExplorerSummary")
        actions.addWidget(self.train_button)
        actions.addWidget(self.cancel_queue_button)
        actions.addWidget(self.queue_status_label)
        train_layout.addLayout(actions)
        root.addWidget(train_group)

        compare_group = QGroupBox("2. Compare Results")
        compare_layout = QVBoxLayout(compare_group)
        self.basis_label = QLabel("")
        self.basis_label.setObjectName("ResultSummary")
        self.basis_label.setWordWrap(True)
        compare_layout.addWidget(self.basis_label)
        charts = QGridLayout()
        charts.setHorizontalSpacing(14)
        charts.setVerticalSpacing(12)
        self.charts: dict[str, BarComparisonChart] = {}
        for index, (key, title, hint) in enumerate(
            (
                ("detection", "Defects detected", "Longer is better"),
                ("false_alarm", "False alarms on good images", "Shorter is better"),
                ("training", "Training time", "Shorter is better"),
                (
                    "latency",
                    "Inspection time per image",
                    "Shorter is better. Rough value from the final test, with loading and saving files. "
                    "The exact time: Speed Test on the Results page.",
                ),
            )
        ):
            box = QGroupBox(title)
            box_layout = QVBoxLayout(box)
            hint_label = QLabel(hint)
            hint_label.setObjectName("QuickHint")
            hint_label.setWordWrap(True)
            chart = BarComparisonChart()
            box_layout.addWidget(hint_label)
            box_layout.addWidget(chart)
            box_layout.addStretch(1)
            charts.addWidget(box, index // 2, index % 2)
            self.charts[key] = chart
        charts.setColumnStretch(0, 1)
        charts.setColumnStretch(1, 1)
        compare_layout.addLayout(charts)

        self.runs_table = QTableWidget(0, len(self.COLUMNS))
        self.runs_table.setObjectName("CompareTable")
        self.runs_table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.runs_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.runs_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.runs_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.runs_table.verticalHeader().setVisible(False)
        self.runs_table.setAlternatingRowColors(True)
        header = self.runs_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.runs_table.setMinimumHeight(190)
        self.runs_table.itemChanged.connect(self._item_changed)
        self.runs_table.itemSelectionChanged.connect(self._update_actions)
        compare_layout.addWidget(self.runs_table)
        table_actions = ActionLayout()
        self.use_run_button = QPushButton("Use This Model")
        self.use_run_button.setObjectName("PrimaryButton")
        self.use_run_button.setToolTip(
            "Show this result, use it for Test Images and export, and make it the project's model."
        )
        self.refresh_button = QPushButton("Refresh")
        table_actions.addWidget(self.use_run_button)
        table_actions.addWidget(self.refresh_button)
        compare_layout.addLayout(table_actions)

        self.evidence_label = QLabel(
            "These numbers come from each run's final-test images. If you choose a model because it scored "
            "best here, check it on new images that no model has seen before you rely on it."
        )
        self.evidence_label.setObjectName("ModelSupport")
        self.evidence_label.setWordWrap(True)
        compare_layout.addWidget(self.evidence_label)
        root.addWidget(compare_group, stretch=1)

        self.train_button.clicked.connect(self._request_training)
        self.cancel_queue_button.clicked.connect(self.cancel_queue_requested)
        self.use_run_button.clicked.connect(self._request_use_run)
        self.refresh_button.clicked.connect(self.refresh_requested)
        self._refresh_comparison()
        self._update_actions()

    # ------------------------------------------------------------------ input

    def set_translator(self, translate: Callable[[str], str]) -> None:
        self._translate = translate
        for chart in self.findChildren(ChartWidget):
            chart.set_translator(translate)
        self.retranslate()

    def retranslate(self) -> None:
        """Re-render the texts this page composes itself in the active language."""
        self._fill_table()
        self._refresh_comparison()
        self.queue_status_label.setText(self._translate(self._queue_status) if self._queue_status else "")

    def set_project_open(self, is_open: bool) -> None:
        self._project_open = is_open
        self._update_actions()

    def set_runs(self, runs: Sequence[ComparedRun]) -> None:
        """Show the completed runs of the project, newest first."""
        previous = {run.run_name for run in self._runs}
        self._runs = list(runs)
        names = {run.run_name for run in self._runs}
        kept = self._checked & names
        new_names = names - previous
        if not kept or new_names:
            # A new run arrived (or nothing was chosen yet): compare the newest run of each model.
            kept = {run.run_name for run in default_selection(self._runs)}
        self._checked = kept
        self._fill_table()
        self._refresh_comparison()
        self._update_actions()

    def runs(self) -> list[ComparedRun]:
        return list(self._runs)

    def compared_runs(self) -> list[ComparedRun]:
        """Return the runs ticked for comparison, newest first."""
        return [run for run in self._runs if run.run_name in self._checked]

    def selected_model_keys(self) -> list[str]:
        return [key for key, check in self.model_checks.items() if check.isChecked()]

    def set_queue_state(self, running: bool, status: str = "") -> None:
        """Reflect the training queue: ``status`` is an English sentence shown next to the buttons."""
        self._queue_running = running
        self._queue_status = status
        self.queue_status_label.setText(self._translate(status) if status else "")
        self._update_actions()

    def set_busy(self, busy: bool) -> None:
        """Disable starting a comparison while any training is running."""
        self._busy = busy
        self._update_actions()

    def selected_run(self) -> ComparedRun | None:
        row = self.runs_table.currentRow()
        return self._runs[row] if 0 <= row < len(self._runs) else None

    # --------------------------------------------------------------- internals

    def _request_training(self) -> None:
        keys = self.selected_model_keys()
        if keys:
            self.train_models_requested.emit(keys)

    def _request_use_run(self) -> None:
        run = self.selected_run()
        if run is not None:
            self.use_run_requested.emit(str(run.run_directory))

    def _update_actions(self) -> None:
        idle = not self._queue_running and not self._busy
        can_train = self._project_open and idle and bool(self.selected_model_keys())
        self.train_button.setEnabled(can_train)
        self.cancel_queue_button.setEnabled(self._queue_running)
        for check in self.model_checks.values():
            check.setEnabled(not self._queue_running)
        self.use_run_button.setEnabled(self.selected_run() is not None and idle)

    @staticmethod
    def _rate_text(count: int | None, total: int | None) -> str:
        if count is None or not total:
            return ""
        return f"{count} / {total}  ({count / total:.0%})"

    def _fill_table(self) -> None:
        text = self._translate
        table = self.runs_table
        selected = self.selected_run()
        table.blockSignals(True)
        table.setRowCount(len(self._runs))
        for row, run in enumerate(self._runs):
            check_item = QTableWidgetItem()
            check_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            check_item.setCheckState(
                Qt.CheckState.Checked if run.run_name in self._checked else Qt.CheckState.Unchecked
            )
            check_item.setData(Qt.ItemDataRole.UserRole, run.run_name)
            values = (
                run.title,
                run.trained_at,
                self._rate_text(run.defects_detected, run.defects_tested) or text(NOT_MEASURED),
                self._rate_text(run.false_alarms, run.good_tested) or text(NOT_MEASURED),
                f"{run.auroc:.3f}" if run.auroc is not None else text(NOT_MEASURED),
                format_duration(run.training_seconds),
                f"{run.latency_ms:.1f} ms" if run.latency_ms is not None else text(NOT_MEASURED),
                text(run.verdict),
            )
            table.setItem(row, 0, check_item)
            for column, value in enumerate(values, start=1):
                item = QTableWidgetItem(value)
                item.setToolTip(run.run_name if column == 1 else value)
                if column >= 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, column, item)
        table.blockSignals(False)
        if selected is not None:
            for row, run in enumerate(self._runs):
                if run.run_name == selected.run_name:
                    table.selectRow(row)
                    break
        elif self._runs:
            table.selectRow(0)

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        name = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if item.checkState() == Qt.CheckState.Checked:
            self._checked.add(name)
        else:
            self._checked.discard(name)
        self._refresh_comparison()

    def _chart_labels(self, runs: Sequence[ComparedRun]) -> list[str]:
        """Name each compared run; runs of the same model also show when they were trained."""
        titles = [run.title for run in runs]
        labels = [
            f"{run.title}  {local_time_text(run.run_date, seconds=True)[5:]}" if titles.count(run.title) > 1 else run.title
            for run in runs
        ]
        # Two runs of one model in the same second (copied runs) still get different names.
        for index, label in enumerate(labels):
            if labels.count(label) > 1:
                labels[index] = f"{label}  #{labels[: index + 1].count(label)}"
        return labels

    def _refresh_comparison(self) -> None:
        text = self._translate
        runs = self.compared_runs()
        labels = self._chart_labels(runs)
        not_measured = NOT_MEASURED

        def rows(value_of, text_of) -> list[BarRow]:
            return [
                BarRow(label, value_of(run), text_of(run) if value_of(run) is not None else not_measured)
                for label, run in zip(labels, runs, strict=True)
            ]

        self.charts["detection"].set_rows(
            rows(lambda run: run.detection_rate, lambda run: f"{run.detection_rate:.0%}"), maximum=1.0
        )
        false_alarm_rates = [run.false_alarm_rate for run in runs if run.false_alarm_rate is not None]
        self.charts["false_alarm"].set_rows(
            rows(lambda run: run.false_alarm_rate, lambda run: f"{run.false_alarm_rate:.1%}"),
            # A common axis no shorter than 10 % keeps one false alarm from filling the whole chart.
            maximum=max([0.1, *false_alarm_rates]),
        )
        self.charts["training"].set_rows(
            rows(lambda run: run.training_seconds, lambda run: format_duration(run.training_seconds))
        )
        self.charts["latency"].set_rows(rows(lambda run: run.latency_ms, lambda run: f"{run.latency_ms:.1f} ms"))

        if not self._runs:
            message, state = "No completed training run in this project yet. Train a model first.", ""
        elif len(runs) < 2:
            message, state = "Tick two or more runs in the table to compare them.", ""
        elif same_data_basis(runs):
            message, state = (
                "Fair comparison: these runs used the same images, the same split and the same inspection region.",
                "ok",
            )
        else:
            message, state = (
                "Not a like-for-like comparison: these runs used different images, a different split or a "
                "different inspection region. Train the models again from this page to compare them fairly.",
                "warning",
            )
        self._basis_message = message
        self.basis_label.setText(text(message))
        if self.basis_label.property("state") != state:
            self.basis_label.setProperty("state", state)
            self.basis_label.style().unpolish(self.basis_label)
            self.basis_label.style().polish(self.basis_label)
