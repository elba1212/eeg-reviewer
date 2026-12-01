"""Native Windows review UI. Heavy analysis runs in a cancellable QProcess."""
from __future__ import annotations

from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, CancelledError, TimeoutError as FutureTimeout
import copy
import threading
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from .recordings import Recording, canonical_electrode
from .reporting import POSITIONS, STAGE_Y, clock, pct, report_html
from .scoring import summarize
from .storage import Store, write_json
from .display_filters import DisplayFilters, display_window
from .hypnospectrogram import hypnogram_points, spectrogram_key, load_spectrogram
from .detector_settings import DETECTOR_PRESETS, detector_config, preset_for_thresholds

Qt = QtCore.Qt


class FrameModel(QtCore.QAbstractTableModel):
    edited = QtCore.Signal()
    validation_error = QtCore.Signal(str)

    def __init__(self, frame, columns, editable=(), max_time=None):
        super().__init__()
        self.frame = frame
        self.columns = [c for c in columns if c in frame]
        self.editable = set(editable)
        self.max_time = max_time

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.frame)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        value = self.frame.iloc[index.row()][self.columns[index.column()]]
        if role == Qt.ItemDataRole.UserRole:
            return index.row()
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            if pd.isna(value) or value == "":
                return ""
            if isinstance(value, (float, np.floating)):
                return f"{value:.3f}" if role == Qt.ItemDataRole.DisplayRole else str(value)
            return str(value)
        if role == Qt.ItemDataRole.BackgroundRole and self.columns[index.column()] == "status":
            return QtGui.QColor({"accepted":"#e0f2e8", "rejected":"#f6e4e5", "uncertain":"#fff0d2"}.get(str(value),"#edf1f5"))
        if role == Qt.ItemDataRole.ToolTipRole and self.columns[index.column()] == "confidence":
            return "Model confidence is not a guarantee of stage accuracy."
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            return self.columns[section].replace("_", " ").title() if orientation == Qt.Orientation.Horizontal else str(section + 1)

    def flags(self, index):
        flags = super().flags(index)
        if index.isValid() and self.columns[index.column()] in self.editable:
            flags |= Qt.ItemFlag.ItemIsEditable
        return flags

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if role != Qt.ItemDataRole.EditRole or self.columns[index.column()] not in self.editable:
            return False
        column = self.columns[index.column()]
        allowed = {"stage": ["W","N1","N2","N3","R","UNKNOWN"], "status": ["unreviewed","accepted","rejected","uncertain"]}
        if column in allowed and value not in allowed[column]:
            return False
        if column in ("start_sec","end_sec"):
            try:
                value = float(value)
                row = self.frame.iloc[index.row()]
                start = value if column == "start_sec" else float(row.start_sec)
                end = value if column == "end_sec" else float(row.end_sec)
                if not np.isfinite([start,end]).all() or start < 0 or end <= start or (self.max_time is not None and end > self.max_time):
                    raise ValueError
            except (TypeError,ValueError):
                self.validation_error.emit("Event times must be finite, inside the recording, and end after start.")
                return False
        self.frame.iat[index.row(), self.frame.columns.get_loc(column)] = value
        self.dataChanged.emit(index,index,[role])
        self.edited.emit()
        return True


class ChoiceDelegate(QtWidgets.QStyledItemDelegate):
    def __init__(self, choices, parent=None):
        super().__init__(parent)
        self.choices = choices

    def createEditor(self, parent, option, index):
        editor = QtWidgets.QComboBox(parent)
        editor.addItems(self.choices)
        return editor

    def setEditorData(self, editor, index):
        editor.setCurrentText(str(index.data(Qt.ItemDataRole.EditRole)))

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText())


def button(text, slot, primary=False):
    widget = QtWidgets.QPushButton(text)
    widget.clicked.connect(slot)
    if primary:
        widget.setProperty("primary", True)
    return widget


def set_frame_model(view, model):
    # QTableView does not own its model. Keep the Python wrapper alive for
    # virtual callbacks, including while the old model is being detached.
    _previous = getattr(view,"_frame_model",None)
    view.setModel(model)
    view._frame_model = model


def table_view(model):
    view = QtWidgets.QTableView()
    set_frame_model(view,model)
    view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    view.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
    view.setAlternatingRowColors(True)
    view.verticalHeader().hide()
    view.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Interactive)
    view.horizontalHeader().setStretchLastSection(True)
    view.setSortingEnabled(False)
    view.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked | QtWidgets.QAbstractItemView.EditTrigger.SelectedClicked)
    view.setWordWrap(False)
    return view


class IntervalDialog(QtWidgets.QDialog):
    def __init__(self, study, start, end, title, channel=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QtWidgets.QFormLayout(self)
        self.start = QtWidgets.QDoubleSpinBox()
        self.end = QtWidgets.QDoubleSpinBox()
        for widget in [self.start, self.end]:
            widget.setRange(0, study.duration)
            widget.setDecimals(3)
            widget.setSuffix(" s")
        self.start.setValue(start)
        self.end.setValue(min(end,study.duration))
        self.reason = QtWidgets.QLineEdit()
        self.reason.setPlaceholderText("Optional note")
        self.channel = QtWidgets.QComboBox()
        self.channel.addItems(["All"] + study.picks)
        layout.addRow("Start from recording", self.start)
        layout.addRow("End from recording", self.end)
        if channel:
            layout.addRow("Channel", self.channel)
        layout.addRow("Note", self.reason)
        actions = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(self.validate)
        actions.rejected.connect(self.reject)
        layout.addRow(actions)

    def validate(self):
        if self.end.value() <= self.start.value():
            QtWidgets.QMessageBox.warning(self,"Interval","End must be after start.")
            return
        self.accept()


class SelectablePlotWidget(pg.PlotWidget):
    """PlotWidget that can capture a horizontal drag as a time interval."""
    rangeSelected = QtCore.Signal(float, float, float)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selection_enabled = False
        self._selection_start = None
        self._selection_item = None

    def set_selection_enabled(self, enabled):
        self.selection_enabled = bool(enabled)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        if not enabled:
            self.cancel_selection_preview()

    def cancel_selection_preview(self):
        if self._selection_item is not None:
            self.removeItem(self._selection_item)
            self._selection_item = None
        self._selection_start = None

    def clear(self):
        self.cancel_selection_preview()
        self.plotItem.clear()

    def _view_point(self, position, clamp=False):
        scene_point = self.mapToScene(position)
        view_box = self.getPlotItem().vb
        bounds = view_box.sceneBoundingRect()
        if not bounds.contains(scene_point):
            if not clamp:
                return None
            scene_point = QtCore.QPointF(
                min(max(scene_point.x(), bounds.left()), bounds.right()),
                min(max(scene_point.y(), bounds.top()), bounds.bottom()))
        point = view_box.mapSceneToView(scene_point)
        return float(point.x()), float(point.y())

    def mousePressEvent(self, event):
        if self.selection_enabled and event.button() == Qt.MouseButton.LeftButton:
            point = self._view_point(event.position().toPoint())
            if point is not None:
                self._selection_start = point
                self._selection_item = pg.LinearRegionItem(
                    [point[0], point[0]], movable=False,
                    brush=(22, 135, 125, 75), pen=pg.mkPen("#16877d", width=1))
                self.addItem(self._selection_item)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.selection_enabled and self._selection_start is not None:
            point = self._view_point(event.position().toPoint(), clamp=True)
            if point is not None and self._selection_item is not None:
                self._selection_item.setRegion(sorted([self._selection_start[0], point[0]]))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if (self.selection_enabled and self._selection_start is not None
                and event.button() == Qt.MouseButton.LeftButton):
            start_x, start_y = self._selection_start
            point = self._view_point(event.position().toPoint(), clamp=True)
            self.cancel_selection_preview()
            if point is not None:
                start, end = sorted([start_x, point[0]])
                if end - start >= .05:
                    self.rangeSelected.emit(start, end, (start_y + point[1]) / 2)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, workspace):
        super().__init__()
        self.store = Store(workspace)
        self.study = None
        self.frames = None
        self.recording = None
        self.process = None
        self.models = {}
        self.position = 0.0
        self.display_channels = []
        self.display_filters = DisplayFilters()
        self.spec_executor = None
        self.spec_future = None
        self.spec_running_key = None
        self.spec_pending = None
        self.spec_cancel = threading.Event()
        self.spec_cache = {}
        self.spec_error = None
        self.current_spec_key = None
        self.hypno_display_study = None
        self.spectrogram_menu_study = None
        self.stdout_buffer = ""
        self.setWindowTitle("EEG Reviewer — Sleep & Epileptic Activity")
        self.resize(1440,940)
        self.setMinimumSize(1050,720)
        pg.setConfigOptions(background="w", foreground="#294259", antialias=True)
        body = QtWidgets.QWidget()
        self.setCentralWidget(body)
        layout = QtWidgets.QHBoxLayout(body)
        sidebar = QtWidgets.QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(255)
        rail = QtWidgets.QVBoxLayout(sidebar)
        brand = QtWidgets.QLabel("EEG REVIEWER")
        brand.setObjectName("brand")
        rail.addWidget(brand)
        rail.addWidget(QtWidgets.QLabel("Sleep & epileptic activity"))
        rail.addSpacing(20)
        self.import_button = button("+ Import EEG", self.import_eeg, True)
        rail.addWidget(self.import_button)
        self.edf_export_button = button("Export EEG to EDF...", self.export_edf_dialog)
        rail.addWidget(self.edf_export_button)
        rail.addWidget(QtWidgets.QLabel("RECORDING LIBRARY"))
        self.library = QtWidgets.QListWidget()
        self.library.currentItemChanged.connect(self.open_selected)
        rail.addWidget(self.library,1)
        self.library.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.library.customContextMenuRequested.connect(self.library_menu)
        library_actions = QtWidgets.QHBoxLayout()
        self.rename_button = button("Rename...", self.rename_dataset)
        self.remove_button = button("Remove...", self.remove_dataset)
        library_actions.addWidget(self.rename_button)
        library_actions.addWidget(self.remove_button)
        rail.addLayout(library_actions)
        self.restore_button = button("Restore removed dataset...", self.restore_dataset)
        rail.addWidget(self.restore_button)
        self.workspace_button = button("Change workspace…", self.change_workspace)
        rail.addWidget(self.workspace_button)
        rail.addWidget(button("Import existing project analyses",lambda: self.start_job("discover")))
        privacy = QtWidgets.QLabel("LOCAL WORKSPACE\nRecordings and reports stay\non this computer.")
        privacy.setObjectName("privacy")
        rail.addWidget(privacy)
        layout.addWidget(sidebar)
        main = QtWidgets.QVBoxLayout()
        layout.addLayout(main,1)
        header = QtWidgets.QHBoxLayout()
        self.title = QtWidgets.QLabel("Choose a recording")
        self.title.setObjectName("title")
        header.addWidget(self.title,1)
        self.analyze_button = button("Run analysis", self.analyze, True)
        self.export_button = button("Export report", self.export)
        header.addWidget(self.analyze_button)
        header.addWidget(self.export_button)
        main.addLayout(header)
        self.subtitle = QtWidgets.QLabel("Import a hospital EEG or open a prepared study.")
        self.subtitle.setWordWrap(True)
        main.addWidget(self.subtitle)
        self.notice = QtWidgets.QLabel("PRELIMINARY PERSONAL REVIEW · Automatic stages and event flags require expert review.")
        self.notice.setObjectName("notice")
        self.notice.setWordWrap(True)
        main.addWidget(self.notice)
        self.tabs = QtWidgets.QTabWidget()
        main.addWidget(self.tabs,1)
        self.build_overview()
        self.build_eeg()
        self.build_channels()
        self.build_review()
        self.build_report()
        footer = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("Ready")
        self.status.setWordWrap(True)
        footer.addWidget(self.status,1)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setFixedWidth(180)
        self.progress.hide()
        footer.addWidget(self.progress)
        self.cancel_button = button("Cancel",self.cancel_job)
        self.cancel_button.hide()
        footer.addWidget(self.cancel_button)
        main.addLayout(footer)
        self.notes_timer = QtCore.QTimer(self)
        self.notes_timer.setSingleShot(True)
        self.notes_timer.timeout.connect(self.save_notes)
        self.job_poll_timer = QtCore.QTimer(self)
        self.job_poll_timer.setInterval(500)
        self.job_poll_timer.timeout.connect(self.read_job_progress)
        self.spec_poll_timer = QtCore.QTimer(self)
        self.spec_poll_timer.setInterval(100)
        self.spec_poll_timer.timeout.connect(self.poll_spectrogram)
        self.refresh_library()

    def build_overview(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        cards = QtWidgets.QHBoxLayout()
        self.cards = {}
        for key, text in [("sleep","Scored sleep"),("nrem","NREM sleep"),("swi","N2/N3 SWI estimate"),("reviewed","Reviewed SWI")]:
            frame = QtWidgets.QFrame()
            frame.setObjectName("card")
            column = QtWidgets.QVBoxLayout(frame)
            column.addWidget(QtWidgets.QLabel(text))
            value = QtWidgets.QLabel("—")
            value.setObjectName("metric")
            column.addWidget(value)
            self.cards[key] = value
            cards.addWidget(frame)
        layout.addLayout(cards)
        self.coverage_label = QtWidgets.QLabel()
        self.coverage_label.setWordWrap(True)
        layout.addWidget(self.coverage_label)
        spectral_controls = QtWidgets.QHBoxLayout()
        self.show_spectrogram = QtWidgets.QCheckBox("Spectrogram behind sleep stages")
        self.show_spectrogram.setChecked(True)
        self.show_spectrogram.toggled.connect(self.change_hypnogram_view)
        spectral_controls.addWidget(self.show_spectrogram)
        spectral_controls.addWidget(QtWidgets.QLabel("EEG channel"))
        self.spectrogram_channel = QtWidgets.QComboBox()
        self.spectrogram_channel.setMinimumWidth(150)
        self.spectrogram_channel.currentIndexChanged.connect(self.change_hypnogram_view)
        spectral_controls.addWidget(self.spectrogram_channel)
        spectral_controls.addStretch()
        layout.addLayout(spectral_controls)
        self.spectrogram_status = QtWidgets.QLabel()
        self.spectrogram_status.setWordWrap(True)
        layout.addWidget(self.spectrogram_status)
        self.hypno_plot = pg.PlotWidget(title="Sleep stages and EEG spectrogram | click to inspect EEG")
        self.hypno_plot.setMinimumHeight(240)
        self.hypno_plot.setLabel("bottom","Minutes from recording start")
        item = self.hypno_plot.getPlotItem()
        item.vb.disableAutoRange()
        item.vb.setMouseEnabled(x=True,y=False)
        self.hypno_overlay = pg.ViewBox(enableMenu=False)
        self.hypno_overlay.setMouseEnabled(x=False,y=False)
        self.hypno_overlay.disableAutoRange()
        self.hypno_overlay.setZValue(10)
        item.scene().addItem(self.hypno_overlay)
        item.showAxis("right")
        item.getAxis("right").linkToView(self.hypno_overlay)
        self.hypno_overlay.setXLink(item.vb)
        self.hypno_overlay.setYRange(-.3,4.4,padding=0)
        item.vb.sigResized.connect(self.align_hypnogram_overlay)
        self.spec_image = pg.ImageItem(axisOrder="row-major")
        self.spec_image.setZValue(-10)
        try:
            colors = pg.colormap.get("Spectral_r",source="matplotlib")
        except (ImportError,ValueError,KeyError):
            colors = pg.colormap.get("CET-L9")
        self.spec_colorbar = pg.ColorBarItem(values=(-40,40),colorMap=colors,
            label="EEG power (dB uV^2/Hz)",interactive=False,orientation="horizontal")
        self.spec_colorbar.setImageItem(self.spec_image,insert_in=item)
        self.spec_colorbar.hide()
        self.hypno_plot.scene().sigMouseClicked.connect(lambda event: self.plot_clicked(event,self.hypno_plot))
        layout.addWidget(self.hypno_plot,2)
        self.swi_plot = pg.PlotWidget(title="N2/N3 SWI estimate · 30-minute intervals")
        self.swi_plot.setYRange(0,100)
        self.swi_plot.setLabel("left","SWI","%")
        self.swi_plot.setLabel("bottom","Minutes from recording start")
        self.swi_plot.setXLink(self.hypno_plot)
        self.swi_plot.scene().sigMouseClicked.connect(lambda event: self.plot_clicked(event,self.swi_plot))
        layout.addWidget(self.swi_plot,1)
        self.seizure_label = QtWidgets.QLabel("Seizure screening has not been run.")
        self.seizure_label.setWordWrap(True)
        self.seizure_label.setObjectName("notice")
        layout.addWidget(self.seizure_label)
        self.tabs.addTab(page,"Overview")

    def align_hypnogram_overlay(self):
        base = self.hypno_plot.getPlotItem().vb
        self.hypno_overlay.setGeometry(base.sceneBoundingRect())
        self.hypno_overlay.linkedViewChanged(base,self.hypno_overlay.XAxis)

    def configure_spectrogram_channels(self):
        if not self.study:
            return
        channels = [ch for ch in self.study.channels if self.study.roles.get(ch) == "EEG" and ch not in self.study.excluded]
        selected = self.spectrogram_channel.currentData() if self.spectrogram_menu_study == self.study.id else self.study.eeg_channel
        if selected not in channels:
            selected = self.study.eeg_channel if self.study.eeg_channel in channels else (channels[0] if channels else "")
        self.spectrogram_channel.blockSignals(True)
        self.spectrogram_channel.clear()
        for channel in channels:
            label = self.study.mapping.get(channel,channel)
            self.spectrogram_channel.addItem(channel if label == channel else f"{channel} = {label}",channel)
        self.spectrogram_channel.setCurrentIndex(self.spectrogram_channel.findData(selected))
        self.spectrogram_channel.blockSignals(False)
        self.spectrogram_channel.setEnabled(bool(channels) and self.show_spectrogram.isChecked())
        self.spectrogram_menu_study = self.study.id

    def change_hypnogram_view(self):
        self.spec_error = None
        self.refresh_hypnogram()

    def request_spectrogram(self,key,channel):
        if self.spec_future is not None:
            if self.spec_running_key != key:
                self.spec_cancel.set()
                self.spec_pending = (key,copy.deepcopy(self.study),channel)
            self.spec_poll_timer.start()
            return
        self.start_spectrogram(key,copy.deepcopy(self.study),channel)

    def start_spectrogram(self,key,study,channel):
        if self.spec_executor is None:
            self.spec_executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix="EEGSpectrogram")
        self.spec_running_key = key
        self.spec_cancel = threading.Event()
        self.spec_future = self.spec_executor.submit(load_spectrogram,study,channel,self.spec_cancel)
        self.spec_poll_timer.start()

    def poll_spectrogram(self):
        if self.spec_future is None or not self.spec_future.done():
            return
        future,key = self.spec_future,self.spec_running_key
        self.spec_future = None
        self.spec_running_key = None
        try:
            result = future.result()
            self.spec_cache[key] = result
            while len(self.spec_cache) > 2:
                self.spec_cache.pop(next(iter(self.spec_cache)))
        except CancelledError:
            pass
        except Exception as exc:
            if key == self.current_spec_key:
                self.spec_error = (key,str(exc))
        pending = self.spec_pending
        self.spec_pending = None
        if pending is not None and pending[0] == self.current_spec_key and self.show_spectrogram.isChecked():
            self.start_spectrogram(*pending)
        else:
            self.spec_poll_timer.stop()
        if self.study and self.frames is not None:
            self.refresh_hypnogram()

    def stop_spectrogram(self,wait=False):
        self.current_spec_key = None
        self.spec_pending = None
        self.spec_cancel.set()
        self.spec_poll_timer.stop()
        future = self.spec_future
        if future is not None:
            future.cancel()
            if wait:
                try:
                    future.result(timeout=2)
                except FutureTimeout:
                    return False
                except Exception:
                    pass
        return True

    def refresh_hypnogram(self):
        if not self.study or self.frames is None:
            return
        self.configure_spectrogram_channels()
        previous_range = self.hypno_plot.getPlotItem().vb.viewRange()[0]
        reset_range = self.hypno_display_study != self.study.id
        self.hypno_display_study = self.study.id
        self.hypno_plot.clear()
        self.hypno_overlay.clear()
        self.spec_colorbar.hide()
        x,y = hypnogram_points(self.frames["hypnogram"],self.study.duration)
        ticks = [[(0,"N3"),(1,"N2"),(2,"N1"),(3,"REM"),(4,"Wake")]]
        item = self.hypno_plot.getPlotItem()
        if self.show_spectrogram.isChecked():
            item.showAxis("right")
            item.getAxis("right").setLabel("Sleep stage")
            item.getAxis("right").setTicks(ticks)
            item.getAxis("left").setTicks(None)
            item.setLabel("left","Frequency",units="Hz")
            self.hypno_plot.setYRange(.5 if self.study.sfreq/2 > .5 else 0,min(40,self.study.sfreq/2),padding=0)
            self.hypno_overlay.setYRange(-.3,4.4,padding=0)
            channel = self.spectrogram_channel.currentData()
            if channel:
                try:
                    key = spectrogram_key(self.study,channel)
                    self.current_spec_key = key
                    result = self.spec_cache.get(key)
                    if result is not None:
                        if result.valid_windows:
                            self.spec_image.setImage(result.power_db,autoLevels=False,levels=result.levels)
                            self.spec_image.setRect(QtCore.QRectF(
                                result.time_edges[0]/60,result.frequency_edges[0],
                                (result.time_edges[-1]-result.time_edges[0])/60,
                                result.frequency_edges[-1]-result.frequency_edges[0]))
                            self.hypno_plot.addItem(self.spec_image)
                            self.spec_colorbar.setLevels(result.levels)
                            self.spec_colorbar.show()
                            self.spectrogram_status.setText(
                                self.spectrogram_channel.currentText() +
                                f" | {result.window_sec:g} s multitaper windows every {result.step_sec:g} s | source EEG power")
                        else:
                            self.spectrogram_status.setText("No valid EEG windows outside missing or excluded intervals.")
                    elif self.spec_error is not None and self.spec_error[0] == key:
                        self.spectrogram_status.setText("Spectrogram unavailable: " + self.spec_error[1])
                    else:
                        self.spectrogram_status.setText("Computing spectrogram for " + self.spectrogram_channel.currentText() + "...")
                        self.request_spectrogram(key,channel)
                except (OSError,ValueError) as exc:
                    self.spectrogram_status.setText("Spectrogram unavailable: " + str(exc))
            else:
                self.stop_spectrogram()
                self.spectrogram_status.setText("Choose a verified EEG channel in Electrodes & setup to show its spectrogram.")
            if len(x):
                self.hypno_overlay.addItem(pg.PlotCurveItem(x,y,pen=pg.mkPen("w",width=5),connect="finite"))
                self.hypno_overlay.addItem(pg.PlotCurveItem(x,y,pen=pg.mkPen("#172b3a",width=2.3),connect="finite"))
        else:
            self.stop_spectrogram()
            item.hideAxis("right")
            item.setLabel("left","Sleep stage",units=None)
            item.getAxis("left").setTicks(ticks)
            self.hypno_plot.setYRange(-.3,4.4,padding=0)
            self.hypno_plot.plot(x,y,pen=pg.mkPen("#16877d",width=2.3),connect="finite")
            self.spectrogram_status.setText("Connected sleep stages; unknown or unscored intervals remain gaps.")
        if not len(x):
            self.spectrogram_status.setText(self.spectrogram_status.text() + " | No sleep stages loaded.")
        self.hypno_plot.setLimits(xMin=0,xMax=max(self.study.duration/60,.01))
        if reset_range:
            self.hypno_plot.setXRange(0,max(self.study.duration/60,.01),padding=0)
        else:
            self.hypno_plot.setXRange(*previous_range,padding=0)
        self.align_hypnogram_overlay()

    def build_eeg(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        navigation = QtWidgets.QHBoxLayout()
        navigation.addWidget(button("Previous",lambda: self.move_eeg(-self.window_duration())))
        navigation.addWidget(button("Next",lambda: self.move_eeg(self.window_duration())))
        self.time_input = QtWidgets.QDoubleSpinBox()
        self.time_input.setRange(0,1_000_000)
        self.time_input.setDecimals(3)
        self.time_input.setSuffix(" s from start")
        self.time_input.editingFinished.connect(lambda: self.show_eeg(self.time_input.value()))
        navigation.addWidget(self.time_input)
        self.window_seconds = QtWidgets.QComboBox()
        for seconds in [.5,1,2,5,10,15,20,30,60,120,300,600]:
            label = f"{seconds:g} s" if seconds < 60 else f"{seconds / 60:g} min"
            self.window_seconds.addItem(label,seconds)
        self.window_seconds.addItem("Custom...",None)
        self.window_seconds.setCurrentIndex(self.window_seconds.findData(30))
        navigation.addWidget(self.window_seconds)
        self.custom_window = QtWidgets.QDoubleSpinBox()
        self.custom_window.setRange(.1,1800)
        self.custom_window.setDecimals(3)
        self.custom_window.setSuffix(" s")
        self.custom_window.setValue(30)
        self.custom_window.setEnabled(False)
        self.custom_window.setVisible(False)
        self.custom_window.setToolTip("Custom time window: 0.1 to 1800 seconds")
        navigation.addWidget(self.custom_window)
        self.window_seconds.currentIndexChanged.connect(self.window_changed)
        self.custom_window.editingFinished.connect(lambda: self.show_eeg(self.position))
        self.spacing = QtWidgets.QComboBox()
        for value in [100,200,500,1000]:
            self.spacing.addItem(f"{value} uV spacing",value)
        self.spacing.setCurrentIndex(1)
        self.spacing.currentIndexChanged.connect(lambda: self.show_eeg(self.position))
        navigation.addWidget(self.spacing)
        navigation.addStretch()
        layout.addLayout(navigation)
        filters = QtWidgets.QGroupBox("Display filters")
        grid = QtWidgets.QGridLayout(filters)
        self.highpass_check = QtWidgets.QCheckBox("High-pass")
        self.lowpass_check = QtWidgets.QCheckBox("Low-pass")
        self.notch_check = QtWidgets.QCheckBox("Notch")
        self.highpass_freq = QtWidgets.QDoubleSpinBox()
        self.lowpass_freq = QtWidgets.QDoubleSpinBox()
        self.notch_freq = QtWidgets.QDoubleSpinBox()
        self.notch_width = QtWidgets.QDoubleSpinBox()
        for spin,value in [(self.highpass_freq,.5),(self.lowpass_freq,70),
                           (self.notch_freq,50),(self.notch_width,2)]:
            spin.setDecimals(2)
            spin.setRange(.01,100000)
            spin.setSuffix(" Hz")
            spin.setValue(value)
            spin.setEnabled(False)
        self.highpass_check.toggled.connect(self.highpass_freq.setEnabled)
        self.lowpass_check.toggled.connect(self.lowpass_freq.setEnabled)
        self.notch_check.toggled.connect(self.notch_freq.setEnabled)
        self.notch_check.toggled.connect(self.notch_width.setEnabled)
        grid.addWidget(self.highpass_check,0,0)
        grid.addWidget(self.highpass_freq,0,1)
        grid.addWidget(self.lowpass_check,0,2)
        grid.addWidget(self.lowpass_freq,0,3)
        grid.addWidget(QtWidgets.QLabel("Enable both for band-pass"),0,4,1,3)
        grid.addWidget(self.notch_check,1,0)
        grid.addWidget(self.notch_freq,1,1)
        grid.addWidget(QtWidgets.QLabel("Notch width"),1,2)
        grid.addWidget(self.notch_width,1,3)
        grid.addWidget(button("50 Hz notch",self.notch_50),1,4)
        grid.addWidget(button("Apply filters",self.apply_display_filters,True),1,5)
        grid.addWidget(button("Reset",self.reset_display_filters),1,6)
        self.filter_message = QtWidgets.QLabel("Unfiltered source traces | Display filters affect this viewer only.")
        self.filter_message.setWordWrap(True)
        grid.addWidget(self.filter_message,2,0,1,7)
        layout.addWidget(filters)
        self.eeg_plot = SelectablePlotWidget()
        self.eeg_plot.rangeSelected.connect(self.mark_selected_window)
        self.eeg_plot.setLabel("bottom","Seconds from recording start")
        self.eeg_plot.showGrid(x=True,y=False,alpha=.15)
        layout.addWidget(self.eeg_plot,2)
        self.eeg_hint = QtWidgets.QLabel("Spike candidates: amber | possible seizures: red | excluded intervals: gray")
        self.eeg_hint.setWordWrap(True)
        layout.addWidget(self.eeg_hint)
        self.manual_feedback_label = QtWidgets.QLabel("No manually accepted SW marks yet.")
        self.manual_feedback_label.setWordWrap(True)
        self.manual_feedback_label.setToolTip("A match means a saved automatic SW candidate overlaps the manual time interval on the same channel.")
        layout.addWidget(self.manual_feedback_label)
        mark_actions = QtWidgets.QHBoxLayout()
        self.mark_kind = QtWidgets.QComboBox()
        self.mark_kind.addItem("Individual SW discharge", "individual_sw")
        self.mark_kind.addItem("Rhythmic SW train", "rhythmic_train")
        self.mark_kind.addItem("Possible seizure", "seizures")
        self.mark_kind.setToolTip("Choose one individual epileptiform discharge or a rhythmic train. ACNS terminology uses at least six consecutive, consistently repeating cycles for a rhythmic SW pattern; the app records your label but does not validate morphology.")
        self.mark_channel = QtWidgets.QComboBox()
        self.mark_channel.addItem("Auto from trace row", "")
        self.mark_channel.addItem("All channels", "All")
        self.select_mark_button = QtWidgets.QPushButton("Drag on EEG to mark")
        self.select_mark_button.setCheckable(True)
        self.select_mark_button.toggled.connect(self.toggle_mark_selection)
        self.mark_kind.currentIndexChanged.connect(self.update_mark_controls)
        mark_actions.addWidget(QtWidgets.QLabel("Manual mark:"))
        mark_actions.addWidget(self.mark_kind)
        mark_actions.addWidget(QtWidgets.QLabel("SW channel:"))
        mark_actions.addWidget(self.mark_channel)
        mark_actions.addWidget(self.select_mark_button)
        mark_actions.addStretch()
        layout.addLayout(mark_actions)
        actions = QtWidgets.QHBoxLayout()
        actions.addWidget(button("Add spike interval",lambda: self.add_event("spikes")))
        actions.addWidget(button("Mark possible seizure",lambda: self.add_event("seizures")))
        actions.addWidget(button("Exclude artifact interval",lambda: self.add_interval("artifact")))
        actions.addWidget(button("Mark interval reviewed",lambda: self.add_interval("review")))
        layout.addLayout(actions)
        self.tabs.addTab(page,"EEG review")

    def window_duration(self):
        value = self.window_seconds.currentData()
        return float(self.custom_window.value() if value is None else value)

    def window_changed(self):
        custom = self.window_seconds.currentData() is None
        self.custom_window.setEnabled(custom)
        self.custom_window.setVisible(custom)
        self.show_eeg(self.position)

    def apply_display_filters(self):
        candidate = DisplayFilters(
            highpass=self.highpass_freq.value() if self.highpass_check.isChecked() else None,
            lowpass=self.lowpass_freq.value() if self.lowpass_check.isChecked() else None,
            notch=self.notch_freq.value() if self.notch_check.isChecked() else None,
            notch_width=self.notch_width.value())
        try:
            if self.study:
                candidate.validate(self.study.sfreq)
        except ValueError as exc:
            self.filter_message.setText("Filters were not applied: " + str(exc))
            self.filter_message.setStyleSheet("color:#a83232")
            return False
        self.display_filters = candidate
        self.filter_message.setStyleSheet("")
        self.filter_message.setText(candidate.summary() + " | Display only; analysis and exports use source signals.")
        self.show_eeg(self.position)
        return True

    def notch_50(self):
        self.notch_check.setChecked(True)
        self.notch_freq.setValue(50)
        self.apply_display_filters()

    def reset_display_filters(self):
        for check in [self.highpass_check,self.lowpass_check,self.notch_check]:
            check.setChecked(False)
        for spin,value in [(self.highpass_freq,.5),(self.lowpass_freq,70),
                           (self.notch_freq,50),(self.notch_width,2)]:
            spin.setValue(value)
        self.apply_display_filters()

    def build_channels(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        hint = QtWidgets.QLabel("Verify electrode labels and reference before analysis. Original channel names stay unchanged. Check Detection for SWI channels; seizure screening checks its own required montage.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        detector_settings = QtWidgets.QFormLayout()
        self.spike_sensitivity = QtWidgets.QComboBox()
        for key, preset in DETECTOR_PRESETS.items():
            self.spike_sensitivity.addItem(preset["label"], key)
        self.spike_sensitivity.setToolTip(
            "Lower cutoffs can find more lower-amplitude events, but also add false candidates. "
            "Automatic candidates also require a 20-70 ms half-prominence peak width. This narrows the screen but does not classify EEG morphology.")
        detector_settings.addRow("SW candidate sensitivity", self.spike_sensitivity)
        detector_help = QtWidgets.QLabel(
            "Automatic SW candidates must pass an amplitude threshold and have a 20-70 ms half-prominence peak width "
            "after 1-40 Hz filtering. This reduces broad slow-wave and K-complex-like marks. It can miss true wider "
            "sharp waves, and some sleep transients may still pass; review visually or add marks by hand. Save and rerun analysis.")
        detector_help.setWordWrap(True)
        detector_settings.addRow(detector_help)
        layout.addLayout(detector_settings)
        layout.addWidget(button("Load channel names from original study...", self.load_channel_mapping))
        self.mapping_status = QtWidgets.QLabel()
        self.mapping_status.setWordWrap(True)
        layout.addWidget(self.mapping_status)
        settings = QtWidgets.QFormLayout()
        self.study_name = QtWidgets.QLineEdit()
        self.reference = QtWidgets.QLineEdit()
        self.age = QtWidgets.QDoubleSpinBox()
        self.age.setRange(-1,120)
        self.age.setSpecialValueText("Unknown")
        self.age.setSuffix(" years")
        self.eeg_channel = QtWidgets.QComboBox()
        self.eog_channel = QtWidgets.QComboBox()
        self.emg_channel = QtWidgets.QComboBox()
        for name, widget in [("Study name",self.study_name),("Age at recording",self.age),("Recorded reference",self.reference),("Staging EEG",self.eeg_channel),("Optional EOG",self.eog_channel),("Optional EMG",self.emg_channel)]:
            settings.addRow(name,widget)
        layout.addLayout(settings)
        self.channels = QtWidgets.QTableWidget(0,5)
        self.channels.setHorizontalHeaderLabels(["Source channel","Electrode / derivation","Role","Exclude","SWI detection"])
        self.channels.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.channels,1)
        layout.addWidget(button("Save electrode settings", self.save_channels, True))
        self.tabs.addTab(page,"Electrodes & setup")

    def build_review(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.review_tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.review_tabs)
        self.event_views = {}
        for key, label in [("hypnogram","Sleep stages"),("spikes","Spike candidates"),("seizures","Possible seizures")]:
            inner = QtWidgets.QWidget()
            column = QtWidgets.QVBoxLayout(inner)
            if key != "hypnogram":
                toolbar = QtWidgets.QHBoxLayout()
                for status in ["accepted","rejected","uncertain","unreviewed"]:
                    toolbar.addWidget(button(status.title(),lambda checked=False,k=key,s=status:self.set_event_status(k,s)))
                toolbar.addStretch()
                column.addLayout(toolbar)
            placeholder = FrameModel(pd.DataFrame(),[])
            view = table_view(placeholder)
            view.doubleClicked.connect(lambda index,k=key:self.jump_to_row(k,index.row()))
            column.addWidget(view)
            self.event_views[key] = view
            self.review_tabs.addTab(inner,label)
        interval_page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(interval_page)
        column.addWidget(QtWidgets.QLabel("Reviewed SWI uses only explicitly reviewed N2/N3 seconds without unresolved spike candidates."))
        self.interval_view = table_view(FrameModel(pd.DataFrame(),[]))
        column.addWidget(self.interval_view)
        column.addWidget(button("Remove selected user intervals",self.remove_intervals))
        self.review_tabs.addTab(interval_page,"Artifacts & review coverage")
        distribution_page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(distribution_page)
        text = QtWidgets.QLabel("Scalp field distribution depends on montage and reference. These electrodes do not establish an intracranial source or seizure-onset zone.")
        text.setWordWrap(True)
        column.addWidget(text)
        self.scalp_plot = pg.PlotWidget()
        self.scalp_plot.setAspectLocked()
        self.scalp_plot.hideAxis("left")
        self.scalp_plot.hideAxis("bottom")
        column.addWidget(self.scalp_plot,1)
        self.distribution_view = table_view(FrameModel(pd.DataFrame(),[]))
        column.addWidget(self.distribution_view,1)
        self.review_tabs.addTab(distribution_page,"Scalp distribution")
        layout.addWidget(QtWidgets.QLabel("Double-click a stage or event to inspect its EEG. Edit stage/status cells to record a review decision."))
        self.tabs.addTab(page,"Stages & events")

    def build_report(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.addWidget(QtWidgets.QLabel("Review notes — saved automatically and included in the draft report"))
        self.notes = QtWidgets.QPlainTextEdit()
        self.notes.setMaximumHeight(125)
        self.notes.setPlaceholderText("Add observations, questions for the neurologist, or contextual information…")
        self.notes.textChanged.connect(lambda: self.notes_timer.start(500) if hasattr(self,"notes_timer") else None)
        layout.addWidget(self.notes)
        layout.addWidget(button("Refresh draft preview", self.preview_report))
        self.report_browser = QtWidgets.QTextBrowser()
        self.report_browser.setOpenExternalLinks(False)
        layout.addWidget(self.report_browser,1)
        self.tabs.addTab(page,"Draft report")

    def refresh_library(self, selected_id=None):
        self.library.blockSignals(True)
        self.library.clear()
        selected_item = None
        for study in self.store.list_studies():
            item = QtWidgets.QListWidgetItem(study.name)
            item.setData(Qt.ItemDataRole.UserRole, study.id)
            item.setToolTip(f"{study.first_timestamp or 'Acquisition date unknown'}\n{clock(study.duration)} · {len(study.channels)} channels")
            self.library.addItem(item)
            if study.id == selected_id:
                selected_item = item
        self.library.blockSignals(False)
        if selected_item or self.library.count():
            self.library.setCurrentItem(selected_item or self.library.item(0))
        self.update_buttons()

    def library_menu(self, position):
        item = self.library.itemAt(position)
        if item is not None:
            self.library.setCurrentItem(item)
        if not self.study or self.process:
            return
        menu = QtWidgets.QMenu(self)
        rename = menu.addAction("Rename dataset...")
        remove = menu.addAction("Remove dataset...")
        selected = menu.exec(self.library.viewport().mapToGlobal(position))
        if selected == rename:
            self.rename_dataset()
        elif selected == remove:
            self.remove_dataset()

    def rename_dataset(self):
        if not self.study or self.process:
            return
        name,accepted = QtWidgets.QInputDialog.getText(self,"Rename dataset","Dataset name:",text=self.study.name)
        if not accepted:
            return
        try:
            self.save_notes()
            updated = self.store.rename(self.study.id,name)
            self.study.name = updated.name
            self.study_name.setText(updated.name)
            self.title.setText(updated.name)
            item = self.library.currentItem()
            if item:
                item.setText(updated.name)
            self.preview_report()
            self.status.setText("Dataset renamed.")
        except (ValueError,OSError) as exc:
            self.error(str(exc))

    def clear_current_study(self):
        self.notes_timer.stop()
        self.select_mark_button.blockSignals(True)
        self.select_mark_button.setChecked(False)
        self.select_mark_button.setText("Drag on EEG to mark")
        self.select_mark_button.blockSignals(False)
        self.eeg_plot.set_selection_enabled(False)
        self.stop_spectrogram()
        self.hypno_overlay.clear()
        self.spec_colorbar.hide()
        self.hypno_display_study = None
        self.spectrogram_menu_study = None
        self.spectrogram_channel.blockSignals(True)
        self.spectrogram_channel.clear()
        self.spectrogram_channel.blockSignals(False)
        self.spectrogram_status.clear()
        if self.recording:
            self.recording.close()
        self.recording = self.study = self.frames = None
        self.models = {}
        self.position = 0.0
        self.display_channels = []
        self.mark_channel.clear()
        self.mark_channel.addItem("Auto from trace row", "")
        self.mark_channel.addItem("All channels", "All")
        self.notes.blockSignals(True)
        self.notes.clear()
        self.notes.blockSignals(False)
        self.study_name.clear()
        self.reference.clear()
        self.age.setValue(-1)
        self.mapping_status.clear()
        self.channels.setRowCount(0)
        for combo in [self.eeg_channel,self.eog_channel,self.emg_channel]:
            combo.clear()
        for plot in [self.eeg_plot,self.hypno_plot,self.swi_plot,self.scalp_plot]:
            plot.clear()
        self.eeg_plot.getAxis("left").setTicks(None)
        for view in [*self.event_views.values(),self.interval_view,self.distribution_view]:
            # Keep each table's schema and column delegates while clearing rows.
            # Replacing a populated Qt model with a zero-column model can crash
            # the Windows Qt view when column-specific delegates are installed.
            model = view.model()
            model.beginResetModel()
            model.frame = pd.DataFrame(columns=model.frame.columns)
            model.endResetModel()
        self.report_browser.setHtml("<p>Choose a recording to review.</p>")
        self.title.setText("Choose a recording")
        self.subtitle.setText("Import a hospital EEG or restore a removed dataset.")
        self.notice.setText("Choose a recording to review.")
        self.coverage_label.clear()
        self.seizure_label.setText("Choose a recording to review.")
        for card in self.cards.values():
            card.setText("Not available")
        self.time_input.setValue(0)
        self.eeg_hint.setText("Choose a recording to display EEG.")
        self.manual_feedback_label.setText("No manually accepted SW marks yet.")

    def remove_dataset(self):
        if not self.study or self.process:
            return
        name = self.study.name
        choice = QtWidgets.QMessageBox.question(
            self,"Remove dataset",f'Remove "{name}" from the library?\n\n'
            "Its app data and review results will be kept for Restore removed dataset. "
            "Original recordings outside the app's dataset storage stay in place.",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No)
        if choice != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        try:
            self.save_notes()
            if not self.stop_spectrogram(wait=True):
                raise OSError("The spectrogram is still closing its recording handle. Try Remove again shortly.")
            if self.recording:
                self.recording.close()
                self.recording = None
            self.store.remove(self.study.id)
        except (ValueError,OSError) as exc:
            if self.study and self.recording is None:
                try:
                    self.recording = Recording(self.study)
                except (ValueError,OSError):
                    pass
            self.error("Could not remove the dataset: " + str(exc))
            return
        self.clear_current_study()
        self.refresh_library()
        self.status.setText('Removed "' + name + '". Use Restore removed dataset to bring it back.')

    def restore_dataset(self):
        if self.process:
            return
        entries = self.store.removed_studies()
        if not entries:
            return
        labels = [f"{index+1}. {entry['name']} ({entry['removed_at'][:16].replace('T',' ')})"
                  for index,entry in enumerate(entries)]
        selected,accepted = QtWidgets.QInputDialog.getItem(self,"Restore dataset","Removed dataset:",labels,0,False)
        if not accepted:
            return
        try:
            restored = self.store.restore(entries[labels.index(selected)]["token"])
            self.refresh_library(restored.id)
            self.status.setText("Dataset restored.")
        except (ValueError,OSError) as exc:
            self.error(str(exc))

    def open_selected(self,current,previous=None):
        if not current or self.process:
            return
        self.save_notes()
        self.select_mark_button.setChecked(False)
        try:
            if self.recording:
                self.recording.close()
            self.study = self.store.load(current.data(Qt.ItemDataRole.UserRole))
            self.frames = self.store.load_frames(self.study)
            self.recording = Recording(self.study)
            self.title.setText(self.study.name)
            self.subtitle.setText(f"{clock(self.study.duration)} · {self.study.sfreq:g} Hz · {len(self.study.channels)} channels · {self.study.first_timestamp or 'Acquisition time unknown'}")
            self.notes.blockSignals(True)
            self.notes.setPlainText(self.study.narrative)
            self.notes.blockSignals(False)
            self.populate_channels()
            self.populate_review()
            self.refresh_metrics()
            self.show_eeg(0)
            self.preview_report()
        except Exception as exc:
            self.error(str(exc))
        self.update_buttons()

    def populate_channels(self):
        study = self.study
        self.study_name.setText(study.name)
        self.reference.setText(study.reference)
        self.age.setValue(study.age if study.age is not None else -1)
        detector = study.metadata.get("spike_detector") or {}
        preset = detector.get("preset")
        if preset not in DETECTOR_PRESETS:
            analysis_detector = self.frames["analysis"].get("detector", {}) if self.frames is not None else {}
            preset = preset_for_thresholds(analysis_detector.get("threshold_z", 6.0),
                                           analysis_detector.get("min_abs_uv", 75.0))
        self.spike_sensitivity.setCurrentIndex(max(0, self.spike_sensitivity.findData(preset)))
        self.mark_channel.clear()
        self.mark_channel.addItem("Auto from trace row", "")
        self.mark_channel.addItem("All channels", "All")
        for channel in study.picks:
            electrode = study.mapping.get(channel, channel)
            self.mark_channel.addItem(channel if electrode == channel else f"{channel} = {electrode}", channel)
        self.mark_channel.setEnabled(self.mark_kind.currentData() != "seizures")
        for combo, selection in [(self.eeg_channel,study.eeg_channel),(self.eog_channel,study.eog_channel),(self.emg_channel,study.emg_channel)]:
            combo.clear()
            combo.addItem("", "")
            for channel in study.channels:
                electrode = study.mapping.get(channel, channel)
                combo.addItem(channel if electrode == channel else f"{channel} = {electrode}", channel)
            combo.setCurrentIndex(max(0, combo.findData(selection)))
        mapping_source = study.metadata.get("mapping_source") or {}
        mapping_text = "Channel names loaded from " + Path(mapping_source["file"]).name if mapping_source.get("file") else "Channel identities have not been loaded from the original study."
        self.mapping_status.setText(mapping_text + ("\n" + study.metadata["import_warning"] if study.metadata.get("import_warning") else ""))
        self.channels.setRowCount(len(study.channels))
        for index, ch in enumerate(study.channels):
            source = QtWidgets.QTableWidgetItem(ch)
            source.setFlags(source.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.channels.setItem(index,0,source)
            self.channels.setItem(index,1,QtWidgets.QTableWidgetItem(study.mapping.get(ch,ch)))
            role = QtWidgets.QComboBox()
            role.addItems(["EEG","EOG","EMG","Other"])
            role.setCurrentText(study.roles.get(ch,"Other"))
            self.channels.setCellWidget(index,2,role)
            for col, checked in [(3,ch in study.excluded),(4,ch in study.detection_channels)]:
                item = QtWidgets.QTableWidgetItem()
                item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                self.channels.setItem(index,col,item)

    def load_channel_mapping(self):
        if not self.study or self.process:
            return
        initial = self.study.metadata.get("original_study") or self.study.metadata.get("source_original_file") or self.study.source
        path,_ = QtWidgets.QFileDialog.getOpenFileName(
            self,"Load original electrode names",str(Path(initial).parent),
            "Original XLTEK study (*.eeg *.EEG *.erd *.ent);;All files (*)")
        if not path:
            return
        try:
            from .channel_mapping import recover_xltek_mapping, apply_channel_mapping
            expected = self.study.metadata.get("source_original_file") or self.study.metadata.get("original_study")
            recovered = recover_xltek_mapping(self.study.channels,path,expected_original=expected,sfreq=self.study.sfreq)
            self.save_channels()
            apply_channel_mapping(self.study,recovered)
            self.store.save(self.study)
            self.populate_channels()
            self.refresh_metrics()
            self.show_eeg(self.position)
            self.update_buttons()
            self.status.setText("Original electrode names loaded and saved. Staging menus now show the source channel and electrode name.")
        except (ValueError,OSError) as exc:
            self.error(str(exc))

    def save_channels(self):
        if not self.study or self.process:
            return
        before = asdict(self.study)
        self.study.name = self.study_name.text().strip() or self.study.name
        self.study.reference = self.reference.text().strip() or "Unknown / as recorded"
        self.study.age = None if self.age.value() < 0 else self.age.value()
        self.study.eeg_channel = self.eeg_channel.currentData() or ""
        self.study.eog_channel = self.eog_channel.currentData() or ""
        self.study.emg_channel = self.emg_channel.currentData() or ""
        self.study.excluded = []
        self.study.detection_channels = []
        for index,ch in enumerate(self.study.channels):
            self.study.mapping[ch] = self.channels.item(index,1).text().strip()
            self.study.roles[ch] = self.channels.cellWidget(index,2).currentText()
            if self.channels.item(index,3).checkState() == Qt.CheckState.Checked:
                self.study.excluded.append(ch)
            if self.channels.item(index,4).checkState() == Qt.CheckState.Checked:
                self.study.detection_channels.append(ch)
        selected_detector = detector_config(self.spike_sensitivity.currentData())
        previous_analysis_detector = self.frames["analysis"].get("detector", {}) if self.frames is not None else {}
        try:
            detector_changed = bool(self.study.active_run) and (
                float(previous_analysis_detector.get("threshold_z", -1)) != selected_detector["threshold_z"]
                or float(previous_analysis_detector.get("min_abs_uv", -1)) != selected_detector["min_abs_uv"]
                or float(previous_analysis_detector.get("min_peak_width_ms", -1)) != selected_detector["min_peak_width_ms"]
                or float(previous_analysis_detector.get("max_peak_width_ms", -1)) != selected_detector["max_peak_width_ms"])
        except (TypeError, ValueError):
            detector_changed = bool(self.study.active_run)
        self.study.metadata["spike_detector"] = selected_detector
        changed = any(before[key] != asdict(self.study)[key] for key in ["mapping","roles","excluded","detection_channels","eeg_channel","eog_channel","emg_channel","age","reference"])
        changed = changed or detector_changed
        self.study.settings_changed = self.study.settings_changed or (changed and bool(self.study.active_run))
        self.store.save(self.study)
        self.populate_channels()
        self.title.setText(self.study.name)
        if self.library.currentItem():
            self.library.currentItem().setText(self.study.name)
        self.status.setText("Settings saved. Run analysis again to update results." if self.study.settings_changed else "Settings saved.")
        self.refresh_metrics()
        self.update_buttons()

    def populate_review(self):
        columns = {"hypnogram":["start_sec","end_sec","original_stage","stage","confidence"],
                   "spikes":["start_sec","end_sec","channel","pattern_type","status","amplitude_uv","robust_z","origin"],
                   "seizures":["start_sec","end_sec","channel","status","score","origin"]}
        for key,view in self.event_views.items():
            field = "stage" if key == "hypnogram" else "status"
            model = FrameModel(self.frames[key],columns[key],[field] if key == "hypnogram" else [field,"start_sec","end_sec"],self.study.duration)
            self.models[key] = model
            model.edited.connect(self.review_changed)
            model.validation_error.connect(self.status.setText)
            set_frame_model(view,model)
            delegate = ChoiceDelegate(["W","N1","N2","N3","R","UNKNOWN"] if key == "hypnogram" else ["unreviewed","accepted","rejected","uncertain"],view)
            view.setItemDelegateForColumn(model.columns.index(field),delegate)
            view.resizeColumnsToContents()
        self.refresh_intervals()

    def refresh_intervals(self):
        rows = [{**s,"kind":"artifact"} for s in self.study.bad_spans] + [{**s,"kind":"review"} for s in self.study.reviewed_spans]
        self.interval_frame = pd.DataFrame(rows,columns=["kind","start_sec","end_sec","reason","origin"])
        set_frame_model(self.interval_view,FrameModel(self.interval_frame,list(self.interval_frame.columns)))
        self.interval_view.resizeColumnsToContents()

    def refresh_metrics(self):
        if not self.study or self.frames is None:
            return
        self.metrics = summarize(self.study,self.frames)
        self.refresh_manual_feedback()
        m = self.metrics
        stale = self.study.settings_changed
        self.notice.setText("ANALYSIS SETTINGS CHANGED · Reanalysis is required before interpreting or exporting these results." if stale else "PRELIMINARY PERSONAL REVIEW · Automatic stages and event flags require expert review.")
        values = {"sleep":clock(m["sleep_seconds"]),"nrem":clock(m["nrem_sleep_seconds"]),"swi":pct(m["swi"]["percent"]),"reviewed":pct(m["reviewed_swi"]["percent"])}
        for key,value in values.items():
            self.cards[key].setText("Reanalysis needed" if stale else value)
        self.coverage_label.setText(f"Eligible N2/N3: {clock(m['swi']['eligible_seconds'])} · positive bins: {m['swi']['positive_seconds']} · reviewed N2/N3: {clock(m['reviewed_swi']['eligible_seconds'])} · unscored/excluded: {clock(m['unscored_seconds'])}")
        self.refresh_hypnogram()
        self.swi_plot.clear()
        segments = [s for s in m["segments"] if s["percent"] is not None]
        if segments and not stale:
            self.swi_plot.addItem(pg.BarGraphItem(x0=[s["start_sec"]/60 for s in segments],x1=[s["end_sec"]/60 for s in segments],height=[s["percent"] for s in segments],brush="#16877d",pen="w"))
        analysis = self.frames["analysis"]
        status = analysis.get("seizure_status","not_run")
        count = len(m["seizures"])
        self.seizure_label.setText((f"{count} possible seizure event(s) remain for review. " if count else "No candidates detected in analyzed intervals. ") + analysis.get("seizure_message","") if status == "completed" else "Seizure screening unavailable / not run. " + analysis.get("seizure_message",""))
        self.draw_scalp(m["channels"])

    def refresh_manual_feedback(self):
        if self.frames is None:
            self.manual_feedback_label.setText("No manually accepted SW marks yet.")
            return
        spikes = self.frames["spikes"]
        manual = spikes[(spikes.origin == "manual") & (spikes.status == "accepted")] if not spikes.empty else spikes
        automatic = spikes[spikes.origin == "automatic"] if not spikes.empty else spikes
        if manual.empty:
            self.manual_feedback_label.setText("No manually accepted SW marks yet.")
            return
        unmatched = 0
        for event in manual.to_dict("records"):
            same_channel = automatic.channel.isin([event["channel"], "All"]) | (event["channel"] == "All")
            overlaps = ((automatic.start_sec < float(event["end_sec"]))
                        & (automatic.end_sec > float(event["start_sec"])) & same_channel)
            if not overlaps.any():
                unmatched += 1
        self.manual_feedback_label.setText(
            f"Accepted manual SW marks: {len(manual)} · no overlapping automatic candidate in the same channel/time: {unmatched}")

    def draw_scalp(self,channels):
        self.scalp_plot.clear()
        theta = np.linspace(0,2*np.pi,160)
        self.scalp_plot.plot(np.cos(theta),np.sin(theta),pen="#64748b")
        self.scalp_plot.plot([-.12,0,.12],[1,1.12,1],pen="#64748b")
        for channel in channels:
            label = canonical_electrode(channel["electrode"])
            if label not in POSITIONS:
                continue
            x,y = POSITIONS[label]
            value = channel["percent"] or 0
            color = QtGui.QColor.fromHsvF(.13*(1-value/100),.25+.65*value/100,.95)
            self.scalp_plot.addItem(pg.ScatterPlotItem([x],[y],size=22,brush=color,pen="#516174"))
            text = pg.TextItem(f"{label}\n{pct(channel['percent'])}",anchor=(.5,0),color="#294259")
            text.setPos(x,y-.06)
            self.scalp_plot.addItem(text)
        self.scalp_plot.setRange(xRange=(-1.3,1.3),yRange=(-1.35,1.3))
        frame = pd.DataFrame(channels)
        set_frame_model(self.distribution_view,FrameModel(frame,list(frame.columns)))
        self.distribution_view.resizeColumnsToContents()

    def show_eeg(self,start):
        if not self.recording or not self.study:
            return
        try:
            seconds = self.window_duration()
            self.position = max(0,min(float(start),max(0,self.study.duration-seconds)))
            end = min(self.study.duration,self.position+seconds)
            self.time_input.blockSignals(True)
            self.time_input.setValue(self.position)
            self.time_input.blockSignals(False)
            picks = self.study.picks or [ch for ch in self.study.channels if ch not in self.study.excluded][:12]
            self.display_channels = list(picks)
            times,values,omitted = display_window(self.recording,picks,self.position,end,self.display_filters)
            self.filter_message.setStyleSheet("")
            self.filter_message.setText(self.display_filters.summary() + " | Display only; analysis and exports use source signals.")
            self.eeg_hint.setText("Automatic SW candidates: amber | manually marked SW: teal | possible seizures: red | excluded intervals: gray" +
                                  (" | Very short signal segments omitted from the filtered display." if omitted else ""))
            spacing = self.spacing.currentData()
            self.eeg_plot.clear()
            # Peak-preserving display downsampling is handled by PyQtGraph.
            for index,(ch,data) in enumerate(zip(picks,values)):
                curve = self.eeg_plot.plot(times,data+index*spacing,pen=pg.mkPen("#294259",width=.8),connect="finite")
                curve.setDownsampling(auto=True,method="peak")
                curve.setClipToView(True)
            self.eeg_plot.getAxis("left").setTicks([[(i*spacing,self.study.mapping.get(ch,ch)) for i,ch in enumerate(picks)]])
            self.eeg_plot.setXRange(self.position,end,padding=0)
            self.eeg_plot.setYRange(-spacing,len(picks)*spacing,padding=.01)
            overlays = [("spikes","automatic",(239,177,68,45)),
                        ("spikes","manual",(22,160,145,75)),
                        ("seizures",None,(211,78,89,65))]
            for key,origin,color in overlays:
                events = self.frames[key]
                if events.empty:
                    continue
                selected = events[(events.start_sec < end)&(events.end_sec > self.position)&(events.status != "rejected")]
                if origin is not None:
                    selected = selected[selected.origin == origin]
                # Union overlapping event intervals keeps dense recordings responsive.
                from .pipeline import merge_intervals
                for span in merge_intervals(selected.to_dict("records")):
                    self.eeg_plot.addItem(pg.LinearRegionItem([span["start_sec"],span["end_sec"]],movable=False,brush=color,pen=None))
            for span in self.study.bad_spans:
                if span["start_sec"] < end and span["end_sec"] > self.position:
                    self.eeg_plot.addItem(pg.LinearRegionItem([span["start_sec"],span["end_sec"]],movable=False,brush=(80,90,100,75),pen=None))
        except ValueError as exc:
            self.eeg_plot.clear()
            self.filter_message.setStyleSheet("color:#a83232")
            self.filter_message.setText("Cannot display this filter/window setting: " + str(exc))
        except Exception as exc:
            self.error(f"Could not display EEG: {exc}")

    def move_eeg(self,amount):
        self.show_eeg(self.position+amount)

    def plot_clicked(self,event,plot):
        if self.study and event.button() == Qt.MouseButton.LeftButton and plot.getPlotItem().vb.sceneBoundingRect().contains(event.scenePos()):
            point = plot.getPlotItem().vb.mapSceneToView(event.scenePos())
            self.show_eeg(point.x()*60)
            self.tabs.setCurrentIndex(1)

    def jump_to_row(self,key,row):
        if self.frames is not None and 0 <= row < len(self.frames[key]):
            self.show_eeg(max(0,float(self.frames[key].iloc[row].start_sec)-3))
            self.tabs.setCurrentIndex(1)

    def set_event_status(self,key,status):
        if not self.study or not self.study.active_run or self.process:
            return
        selected = self.event_views[key].selectionModel().selectedRows()
        for index in selected:
            self.frames[key].loc[index.row(),"status"] = status
        if selected:
            self.models[key].layoutChanged.emit()
            self.review_changed()

    def review_changed(self):
        if not self.study or self.process:
            return
        try:
            self.store.save_reviews(self.study,self.frames)
            self.refresh_metrics()
            self.show_eeg(self.position)
            self.status.setText("Review saved. Scores and charts updated.")
        except Exception as exc:
            self.error(str(exc))

    def toggle_mark_selection(self, enabled):
        can_mark = bool(self.study and self.study.active_run and not self.process)
        if enabled and not can_mark:
            self.select_mark_button.setChecked(False)
            return
        self.eeg_plot.set_selection_enabled(enabled)
        self.select_mark_button.setText("Cancel marking" if enabled else "Drag on EEG to mark")
        self.mark_channel.setEnabled(self.mark_kind.currentData() != "seizures")
        if enabled:
            label = {"individual_sw":"individual SW discharge", "rhythmic_train":"rhythmic SW train", "seizures":"possible seizure"}[self.mark_kind.currentData()]
            self.eeg_hint.setText(f"Drag horizontally across the {label} on the EEG trace; SW channel is selected from the trace row.")
            self.status.setText("Drag across the event on the EEG trace. Press Cancel marking to stop.")
        elif self.study and self.recording:
            self.show_eeg(self.position)

    def update_mark_controls(self, _index=None):
        self.mark_channel.setEnabled(self.mark_kind.currentData() != "seizures")
        if self.select_mark_button.isChecked():
            self.toggle_mark_selection(True)

    def mark_selected_window(self, start, end, y_position):
        if not self.study or not self.study.active_run or self.process:
            return
        mark_type = self.mark_kind.currentData()
        if mark_type == "seizures":
            key, pattern_type, channel = "seizures", None, "All"
        else:
            key = "spikes"
            pattern_type = "rhythmic_train" if mark_type == "rhythmic_train" else "individual"
            channel = self.mark_channel.currentData()
            if not channel:
                spacing = float(self.spacing.currentData())
                channel_index = int(np.argmin([abs(y_position - index * spacing) for index in range(len(self.display_channels))]))
                channel = self.display_channels[channel_index]
        self.select_mark_button.setChecked(False)
        self.append_manual_event(key, start, end, channel, pattern_type)

    def add_event(self,key):
        if not self.study or not self.study.active_run or self.process:
            return
        dialog = IntervalDialog(self.study,self.position,self.position+1,"Add spike interval" if key == "spikes" else "Mark possible seizure",True,self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        self.append_manual_event(key,dialog.start.value(),dialog.end.value(),dialog.channel.currentText())

    def append_manual_event(self,key,start,end,channel,pattern_type="individual"):
        start = max(0.0,float(start))
        end = min(float(self.study.duration),float(end))
        if end <= start:
            self.status.setText("The selected interval is outside the recording or too short.")
            return
        row = {"id":uuid.uuid4().hex,"start_sec":start,"end_sec":end,"channel":channel,"status":"accepted","origin":"manual"}
        if key == "spikes":
            row.update(peak_sec=(row["start_sec"]+row["end_sec"])/2,amplitude_uv=np.nan,robust_z=np.nan,pattern_type=pattern_type or "individual")
        else:
            row["score"] = np.nan
        self.frames[key] = pd.concat([self.frames[key],pd.DataFrame([row])],ignore_index=True).sort_values("start_sec").reset_index(drop=True)
        self.populate_review()
        self.review_changed()

    def add_interval(self,kind):
        if not self.study or not self.study.active_run or self.process:
            return
        dialog = IntervalDialog(self.study,self.position,self.position+self.window_duration(),"Exclude artifact" if kind == "artifact" else "Mark reviewed interval",parent=self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        span = {"start_sec":dialog.start.value(),"end_sec":dialog.end.value(),"reason":dialog.reason.text() or ("Artifact" if kind == "artifact" else "EEG interval reviewed"),"origin":"user"}
        (self.study.bad_spans if kind == "artifact" else self.study.reviewed_spans).append(span)
        self.refresh_intervals()
        self.review_changed()

    def remove_intervals(self):
        if not self.study or self.process:
            return
        selected = sorted({index.row() for index in self.interval_view.selectionModel().selectedRows()},reverse=True)
        for row in selected:
            item = self.interval_frame.iloc[row]
            if item.origin != "user":
                continue
            target = self.study.bad_spans if item.kind == "artifact" else self.study.reviewed_spans
            for index,span in enumerate(target):
                if span["start_sec"] == item.start_sec and span["end_sec"] == item.end_sec:
                    target.pop(index)
                    break
        self.refresh_intervals()
        self.review_changed()

    def save_notes(self):
        if self.study and not self.process:
            text = self.notes.toPlainText()
            if text != self.study.narrative:
                self.study.narrative = text
                self.store.save(self.study)

    def preview_report(self):
        if not self.study or not self.study.active_run:
            self.report_browser.setHtml("<h2>No analysis yet</h2><p>Check the electrodes, then run analysis.</p>")
            return
        self.save_notes()
        self.report_browser.setHtml(report_html(self.study,self.frames,include_charts=False))

    def import_eeg(self):
        from .formats import FILE_FILTER, inspect_recording
        path,_ = QtWidgets.QFileDialog.getOpenFileName(self,"Import EEG","",FILE_FILTER)
        if not path:
            return
        try:
            recording = inspect_recording(path)
            original_source = None
            if recording.reader == "xltek_binary":
                from .import_dialog import XltekImportDialog
                dialog = XltekImportDialog(recording, self)
                if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                    return
                original_source = str(recording.path)
                path = dialog.export_path
            self.start_job("import",path=path,original_source=original_source)
        except (ValueError, OSError) as exc:
            self.error(str(exc))

    def export_edf_dialog(self):
        if not self.study or self.process:
            return
        self.save_notes()
        path,_ = QtWidgets.QFileDialog.getSaveFileName(
            self,"Export EEG signal to EDF+",str(self.store.directory(self.study)/"signals.edf"),
            "EDF+ signal (*.edf)",options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite)
        if path:
            if not Path(path).suffix:
                path += ".edf"
            self.start_job("export_edf",study_id=self.study.id,destination=path)

    def analyze(self):
        if not self.study:
            return
        self.save_notes()
        try:
            self.study.validate()
        except ValueError as exc:
            self.tabs.setCurrentIndex(2)
            self.error(str(exc))
            return
        self.start_job("analyze",study_id=self.study.id)

    def export(self):
        if not self.study or not self.study.active_run:
            return
        self.save_notes()
        destination = QtWidgets.QFileDialog.getExistingDirectory(self,"Choose report export folder",str(self.store.directory(self.study)))
        if destination:
            # Each export has its own directory, preserving previous reports.
            from datetime import datetime
            output = Path(destination) / ("EEG_report_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
            self.start_job("report",study_id=self.study.id,destination=str(output))

    def change_workspace(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self,"Choose local EEG workspace",str(self.store.workspace))
        if path:
            self.save_notes()
            self.clear_current_study()
            self.store = Store(path)
            self.refresh_library()

    def start_job(self,action,**values):
        if self.process:
            return
        self.select_mark_button.setChecked(False)
        directory = self.store.root/"jobs"/uuid.uuid4().hex
        request = directory/"request.json"
        write_json(request,{"workspace":str(self.store.workspace),"action":action,**values})
        self.job_directory = directory
        self.job_action = action
        self.job_cancelled = False
        self.stdout_buffer = ""
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_job_output)
        self.process.finished.connect(self.job_finished)
        self.process.errorOccurred.connect(self.process_error)
        if getattr(sys,"frozen",False):
            arguments = ["--workspace",str(self.store.workspace),"--worker",str(request)]
        else:
            arguments = [str(Path(__file__).resolve().parents[1]/"launch_reviewer.py"),"--workspace",str(self.store.workspace),"--worker",str(request)]
        self.process.setProgram(sys.executable)
        self.process.setArguments(arguments)
        self.process.setWorkingDirectory(str(self.store.workspace))
        self.progress.show()
        self.progress.setValue(0)
        self.cancel_button.show()
        self.status.setText(f"Starting {action}…")
        self.update_buttons()
        self.process.start()
        self.job_poll_timer.start()

    def read_job_progress(self):
        if self.process:
            path = self.job_directory/"progress.json"
            if path.exists():
                try:
                    value = json.loads(path.read_text(encoding="utf-8"))
                    self.progress.setValue(value["progress"])
                    self.status.setText(value["message"])
                except (OSError,ValueError,KeyError):
                    pass

    def read_job_output(self):
        if not self.process:
            return
        self.stdout_buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8",errors="replace")
        while "\n" in self.stdout_buffer:
            line,self.stdout_buffer = self.stdout_buffer.split("\n",1)
            if line.startswith("EEG_REVIEWER "):
                try:
                    value = json.loads(line[len("EEG_REVIEWER "):])
                    if "progress" in value:
                        self.progress.setValue(value["progress"])
                        self.status.setText(value["message"])
                except ValueError:
                    pass
            else:
                with (self.job_directory/"worker.log").open("a",encoding="utf-8") as log:
                    log.write(line+"\n")

    def process_error(self,error):
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self.job_finished(-1)

    def job_finished(self,exit_code,*args):
        if not self.process:
            return
        self.read_job_output()
        self.process.deleteLater()
        self.process = None
        self.job_poll_timer.stop()
        self.progress.hide()
        self.cancel_button.hide()
        self.update_buttons()
        result_path = self.job_directory/"result.json"
        if self.job_cancelled:
            self.status.setText("Cancelled. Previous completed analysis and review edits are preserved.")
            self.refresh_library(self.study.id if self.study else None)
            return
        if not result_path.exists():
            self.error(f"The worker stopped (exit {exit_code}). Details: {self.job_directory / 'worker.log'}")
            return
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not result.get("ok"):
            self.error(result.get("error","Analysis failed."))
            return
        self.refresh_library(result.get("study_id",self.study.id if self.study else None))
        if self.job_action == "report":
            try:
                from PySide6.QtPrintSupport import QPrinter
                html_path = Path(result["report"])
                document = QtGui.QTextDocument()
                document.setHtml(html_path.read_text(encoding="utf-8"))
                printer = QPrinter(QPrinter.PrinterMode.HighResolution)
                printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
                printer.setOutputFileName(str(html_path.with_suffix(".pdf")))
                printer.setPageSize(QtGui.QPageSize(QtGui.QPageSize.PageSizeId.A4))
                document.print_(printer)
                self.status.setText(f"PDF, HTML and CSV reports saved in {html_path.parent}")
                QtWidgets.QMessageBox.information(self,"Report exported",f"Saved PDF, HTML and analysis tables:\n{html_path.parent}")
            except Exception as exc:
                self.error(f"HTML and tables were exported, but PDF export failed: {exc}")
        elif self.job_action == "export_edf":
            self.status.setText("EDF+ signal exported; conversion details saved beside it.")
            QtWidgets.QMessageBox.information(self,"EDF exported", "Saved the EEG signal and conversion details:\n" + result["edf"])
        elif self.job_action == "import":
            self.tabs.setCurrentIndex(2)
            self.status.setText("Recording imported. Verify the electrode mapping and save settings before analysis.")
        else:
            self.status.setText("Ready. Saved analyses loaded." if self.job_action == "discover" else "Analysis complete. Inspect stages and event candidates.")

    def cancel_job(self):
        if self.process:
            self.job_cancelled = True
            self.process.kill()

    def update_buttons(self):
        busy = self.process is not None
        self.library.setEnabled(not busy)
        self.import_button.setEnabled(not busy)
        self.rename_button.setEnabled(bool(self.study) and not busy)
        self.remove_button.setEnabled(bool(self.study) and not busy)
        self.restore_button.setEnabled(not busy and bool(self.store.removed_studies()))
        self.edf_export_button.setEnabled(bool(self.study) and not busy)
        self.workspace_button.setEnabled(not busy)
        self.tabs.setEnabled(not busy)
        self.analyze_button.setEnabled(bool(self.study) and not busy)
        self.export_button.setEnabled(bool(self.study and self.study.active_run and not self.study.settings_changed) and not busy)
        self.select_mark_button.setEnabled(bool(self.study and self.study.active_run) and not busy)

    def error(self,message):
        self.status.setText(message)
        QtWidgets.QMessageBox.warning(self,"EEG Reviewer",message)

    def closeEvent(self,event):
        if self.process:
            choice = QtWidgets.QMessageBox.question(self,"Analysis running","Cancel the current job and close?",QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No)
            if choice != QtWidgets.QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.process.kill()
            self.process.waitForFinished(5000)
        self.stop_spectrogram(wait=True)
        if self.spec_executor is not None:
            self.spec_executor.shutdown(wait=False,cancel_futures=True)
            self.spec_executor = None
        self.save_notes()
        if self.recording:
            self.recording.close()
        event.accept()


STYLE = """
QWidget { font-family:'Segoe UI'; font-size:10pt; color:#243d52; }
QMainWindow, QWidget { background:#f5f7f9; }
QFrame#sidebar { background:#e8eff3; border-radius:12px; }
QLabel#brand { font-size:18pt; font-weight:700; color:#147d75; padding-top:12px; }
QLabel#title { font-size:22pt; font-weight:650; padding:12px 0; }
QLabel#privacy { color:#64778a; padding:12px 0; font-size:9pt; }
QLabel#notice { background:#fff0d7; border-radius:7px; padding:10px; color:#765624; }
QFrame#card { background:white; border:1px solid #dce5eb; border-radius:10px; padding:7px; }
QLabel#metric { font-size:20pt; font-weight:600; color:#147d75; }
QPushButton { background:white; border:1px solid #cbd7e0; padding:9px 13px; border-radius:6px; }
QPushButton:hover { background:#e6f2ef; border-color:#16877d; }
QPushButton[primary=true] { background:#16877d; color:white; border-color:#16877d; font-weight:600; }
QPushButton:disabled { background:#e6eaee; color:#9aa6b1; border-color:#e6eaee; }
QListWidget { border:0; background:transparent; }
QListWidget::item { padding:12px 7px; border-radius:5px; }
QListWidget::item:selected { background:#16877d; color:white; }
QTabWidget::pane { border:1px solid #dce5eb; background:white; border-radius:5px; }
QTabBar::tab { padding:10px 15px; background:#edf1f4; border:0; }
QTabBar::tab:selected { background:white; color:#147d75; font-weight:600; border-bottom:3px solid #16877d; }
QTableView, QTableWidget, QTextBrowser, QPlainTextEdit { background:white; border:1px solid #dce5eb; gridline-color:#e5ebf0; alternate-background-color:#f4f8fa; }
QHeaderView::section { background:#edf3f6; padding:7px; border:0; border-bottom:1px solid #d3dfe7; }
QLineEdit, QComboBox, QDoubleSpinBox { background:white; border:1px solid #cbd7e0; border-radius:4px; padding:5px; }
QProgressBar { border:1px solid #cbd7e0; border-radius:5px; text-align:center; }
QProgressBar::chunk { background:#16877d; }
"""


def configure_application(app):
    app.setApplicationName("EEG Reviewer")
    app.setOrganizationName("Local EEG Tools")
    app.setStyle("Fusion")
    style = STYLE
    if "Segoe UI" not in QtGui.QFontDatabase.families():
        import matplotlib
        font = Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf"
        QtGui.QFontDatabase.addApplicationFont(str(font))
        app.setFont(QtGui.QFont("DejaVu Sans",10))
        style = style.replace("Segoe UI","DejaVu Sans")
    app.setStyleSheet(style)


def main(workspace):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    configure_application(app)
    window = MainWindow(workspace)
    window.show()
    return app.exec()


def smoke(workspace):
    """Check the packaged UI without requiring an interactive desktop."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    configure_application(app)
    output = Path(workspace)/"desktop_data"
    output.mkdir(parents=True,exist_ok=True)
    try:
        class SmokeWindow(MainWindow):
            errors = []
            def error(self,message):
                self.errors.append(message)
                self.status.setText(message)
        window = SmokeWindow(workspace)
        window.show()
        app.processEvents()
        checked = []
        for index in range(window.library.count()):
            window.library.setCurrentRow(index)
            app.processEvents()
            if window.errors:
                raise RuntimeError("; ".join(window.errors))
            if not window.study:
                raise RuntimeError("Could not load a prepared recording.")
            window.tabs.setCurrentIndex(1)
            window.show_eeg(60)
            app.processEvents()
            checked.append({"study":window.study.name,"spikes":len(window.frames["spikes"]),"swi":window.metrics["swi"]["percent"]})
        window.tabs.setCurrentIndex(0)
        app.processEvents()
        window.grab().save(str(output/"packaged_preview.png"))
        from .seizures import check_bundle
        model_directory = Store(workspace).models/"seizuretransformer"
        if not (model_directory/"manifest.json").exists() and getattr(sys,"frozen",False):
            model_directory = Path(sys._MEIPASS)/"models/seizuretransformer"
        manifest,model_path = check_bundle(model_directory)
        import torch
        torch.set_num_threads(2)
        with model_path.open("rb") as handle:
            model = torch.jit.load(handle,map_location="cpu").eval()
        with torch.inference_mode():
            predictions = model(torch.zeros(1,19,15360))
        if predictions.shape != (1,15360) or not torch.isfinite(predictions).all():
            raise RuntimeError("Packaged CPU model inference failed.")
        write_json(output/"smoke.json",{"ok":True,"studies":checked,"qt":QtCore.qVersion(),"cpu_model":"passed","progress_polling":hasattr(window,"job_poll_timer")})
        if window.process:
            window.process.kill()
            window.process.waitForFinished(5000)
        window.close()
        return 0
    except Exception as exc:
        import traceback
        write_json(output/"smoke.json",{"ok":False,"error":str(exc),"traceback":traceback.format_exc()})
        return 1
