"""Assisted import for proprietary Natus studies."""
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets


class XltekImportDialog(QtWidgets.QDialog):
    def __init__(self, recording, parent=None):
        super().__init__(parent)
        self.export_path = None
        self.source_path = recording.path
        self.setWindowTitle("Import Natus / XLTEK recording")
        self.resize(680, 460)
        layout = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel("This recording needs a Natus signal export")
        title.setStyleSheet("font-size:16pt; font-weight:600")
        title.setWordWrap(True)
        layout.addWidget(title)
        headbox = recording.details.get("headbox_type")
        device = f" This study uses headbox type {headbox}." if headbox is not None else ""
        text = QtWidgets.QLabel(
            "The .eeg file contains study information; its companion .erd files contain the signals."
            + device + " This app does not have a reader with verified voltage calibration for this study.\n\n"
            "1. Keep the complete study folder together and open it in Natus NeuroWorks / Datashare.\n"
            "2. In the EEG waveform window, choose File > Export and export the entire signal recording "
            "as text, including sample stamps, sampling rate, units and all channels. "
            "If the full Natus Database is available, its study export dialog can export EDF/EDF+.\n"
            "3. Return here and choose the exported EDF or signal-text file.\n\n"
            "If Export is absent or disabled, ask the EEG lab for EDF/EDF+ or a signal-text export. "
            "A PDF or an exported annotation list cannot be converted into EEG signals."
        )
        text.setWordWrap(True)
        text.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(text)
        layout.addWidget(QtWidgets.QLabel("Study: " + str(recording.path.name)))
        buttons = QtWidgets.QHBoxLayout()
        viewer = QtWidgets.QPushButton("Open study in Natus viewer")
        viewer.clicked.connect(self.open_viewer)
        buttons.addWidget(viewer)
        choose = QtWidgets.QPushButton("Import exported EDF / text...")
        choose.setProperty("primary", True)
        choose.clicked.connect(self.choose_export)
        buttons.addWidget(choose)
        cancel = QtWidgets.QPushButton("Close")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)

    def open_viewer(self):
        source = self.source_path
        if source.suffix.lower() == ".erd":
            candidates = [p for p in source.parent.iterdir() if p.suffix.lower() == ".eeg"]
            if len(candidates) != 1:
                QtWidgets.QMessageBox.information(self, "Select study", "Open the study's .eeg file in Natus NeuroWorks / Datashare.")
                return
            source = candidates[0]
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(source))):
            QtWidgets.QMessageBox.warning(self, "Natus viewer", "Install the study's Natus viewer, or ask the EEG lab to export its signals.")

    def choose_export(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Choose exported EEG signal", str(self.source_path.parent),
            "Exported EEG signal (*.edf *.EDF *.bdf *.txt);;All files (*)")
        if path:
            if Path(path).suffix.lower() not in {".edf", ".bdf", ".txt"}:
                QtWidgets.QMessageBox.warning(self, "Choose signal export", "Choose the exported EDF, BDF or signal-text file.")
                return
            self.export_path = path
            self.accept()
