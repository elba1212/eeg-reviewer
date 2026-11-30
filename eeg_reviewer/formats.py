"""Identify recording formats without confusing unrelated .eeg containers."""
from dataclasses import dataclass, field
from pathlib import Path
import re
import struct


FILE_FILTER = (
    "EEG recordings (*.edf *.bdf *.gdf *.fif *.vhdr *.eeg *.EEG *.vmrk *.vwr *.trc *.TRC *.set *.cnt *.erd *.txt);;"
    "EDF / BDF / GDF (*.edf *.bdf *.gdf);;"
    "Nihon Kohden or Natus / XLTEK (*.eeg *.EEG *.erd);;"
    "BrainVision (*.vhdr *.eeg *.vmrk);;Micromed (*.vwr *.trc *.TRC);;"
    "EEGLAB (*.set);;Neuroscan (*.cnt);;MNE (*.fif);;XLTEK signal text (*.txt);;All files (*)"
)
MNE_READERS = {
    ".edf": "read_raw_edf", ".bdf": "read_raw_bdf", ".gdf": "read_raw_gdf",
    ".fif": "read_raw_fif", ".vhdr": "read_raw_brainvision",
    ".set": "read_raw_eeglab", ".cnt": "read_raw_cnt",
}
XLTEK_EEG_GUID = bytes.fromhex("90070bca95d7d011af3200a0245b54a5")


@dataclass
class RecordingFormat:
    path: Path
    reader: str
    name: str
    details: dict = field(default_factory=dict)


class SignalExportRequired(ValueError):
    def __init__(self, recording):
        self.recording = recording
        headbox = recording.details.get("headbox_type")
        device = f" (headbox type {headbox})" if headbox is not None else ""
        super().__init__(
            f"This is a Natus / XLTEK study{device}. Its .eeg file contains study information; "
            "the signals are in the companion .erd files. Direct decoding with verified voltage "
            "calibration is not available in this app. Keep the complete study folder together. "
            "Open it in Natus NeuroWorks / Datashare and export EDF/EDF+ or signal text, then import "
            "that export. A text export must include samples, sample stamps, sampling rate and units; "
            "an annotation list or PDF does not contain the EEG signal."
        )


def _brainvision_header(path):
    """Follow the header's actual DataFile/MarkerFile reference, including renamed files."""
    key = "DataFile" if path.suffix.lower() == ".eeg" else "MarkerFile"
    matches = []
    for header in path.parent.iterdir():
        if header.suffix.lower() != ".vhdr" or not header.is_file():
            continue
        with header.open("rb") as handle:
            content = handle.read(1024 * 1024)
        encoding = "utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError:
            text = content.decode("cp1252")
        match = re.search(rf"^\s*{key}\s*=\s*(.+?)\s*$", text, re.I | re.M)
        if match:
            reference = match.group(1).replace("\\", "/")
            if (header.parent / reference).resolve() == path:
                matches.append(header.resolve())
    if len(matches) > 1:
        raise ValueError("Several BrainVision headers reference this file. Select the intended .vhdr header.")
    return matches[0] if matches else None


def inspect_recording(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("Select an EEG recording file and keep its companion files in the same folder.")
    suffix = path.suffix.lower()
    if suffix in MNE_READERS:
        return RecordingFormat(path, MNE_READERS[suffix], suffix[1:].upper())
    if suffix in {".trc", ".vwr"}:
        return RecordingFormat(path, "micromed", "Micromed")
    if suffix == ".txt":
        return RecordingFormat(path, "xltek_text", "XLTEK signal text")
    if suffix in {".eeg", ".erd", ".vmrk"}:
        with path.open("rb") as handle:
            header = handle.read(16)
        if suffix == ".eeg" and header.startswith((b"EEG-", b"QI-403A", b"DAE-2100D")):
            return RecordingFormat(path, "read_raw_nihon", "Nihon Kohden")
        if header == XLTEK_EEG_GUID or suffix == ".erd":
            details = {}
            # Read only device metadata, never patient fields or waveform data.
            erds = [p for p in path.parent.iterdir() if p.suffix.lower() == ".erd"
                    and (p.stem.casefold() == path.stem.casefold()
                         or p.stem.casefold().startswith(path.stem.casefold() + "_"))]
            if suffix == ".erd":
                erds = [path]
            if erds:
                with sorted(erds)[0].open("rb") as handle:
                    device = handle.read(4560)
                if len(device) >= 4560:
                    details = {"headbox_type": struct.unpack_from("<i", device, 4464)[0],
                               "sampling_rate_hz": struct.unpack_from("<d", device, 352)[0]}
            return RecordingFormat(path, "xltek_binary", "Natus / XLTEK", details)
        header_path = _brainvision_header(path)
        if header_path:
            return RecordingFormat(header_path, "read_raw_brainvision", "BrainVision",
                                   {"selected_source": str(path)})
        raise ValueError(
            "The .eeg extension is used by several manufacturers. This file is not a recognized "
            "Nihon Kohden or XLTEK recording. If it is BrainVision, include and select its .vhdr "
            "header and keep the .eeg and .vmrk files together. Otherwise use the manufacturer's "
            "signal export to EDF/EDF+. Renaming a file does not convert its format."
        )
    raise ValueError("Unsupported recording format. Select EDF, BDF, GDF, FIF, BrainVision, Nihon Kohden, "
                     "Micromed, EEGLAB, Neuroscan CNT, or an XLTEK signal-text export.")
