"""Bounded-memory EDF+ export with explicit gap and padding annotations."""
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import shutil
import tempfile
import uuid

import numpy as np

from .recordings import Recording
from .storage import write_json

UNKNOWN_START = "EEG Reviewer: acquisition time unknown"


def _gap_runs(mask, offset, sfreq, spans):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        start, end = (offset + int(a)) / sfreq, (offset + int(b)) / sfreq
        if spans and abs(spans[-1][1] - start) < 1e-8:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))


def export_edf(study, destination, progress=lambda *args: None):
    """Export original waveforms without filtering, resampling or rereferencing.

    Non-finite samples and the partial final record use zero placeholders with
    BAD annotations. A JSON sidecar retains the original length and provenance.
    An existing destination is never replaced.
    """
    import pyedflib
    destination = Path(destination).resolve()
    sidecar = destination.with_suffix(".edf.json")
    if destination.suffix.lower() != ".edf":
        raise ValueError("Choose a destination with the .edf extension.")
    if destination == Path(study.source).resolve():
        raise ValueError("Choose a new output file; the source recording cannot be replaced.")
    if destination.exists() or sidecar.exists():
        raise ValueError("That export already exists. Choose a new file name.")
    rate = int(round(study.sfreq))
    if rate < 1 or abs(study.sfreq - rate) > 1e-8:
        raise ValueError("EDF export currently requires an integer sampling rate; this recording was not resampled.")
    if study.n_samples < 1 or not study.channels:
        raise ValueError("The recording has no signal samples.")
    # EDF permits only 16 ASCII characters per signal label. Never silently
    # truncate or merge electrode identities.
    if any(not name.isascii() or len(name) > 16 or not name.strip() for name in study.channels):
        raise ValueError("EDF channel labels must be 1-16 ASCII characters. This recording's labels cannot be exported without renaming; use its original format.")
    recording = Recording(study)
    try:
        scales = np.ones(len(study.channels))
        units = ["uV"] * len(study.channels)
        if recording.raw is not None:
            from mne._fiff.constants import FIFF
            for index, channel in enumerate(recording.raw.info["chs"]):
                unit = channel["unit"]
                if unit == FIFF.FIFF_UNIT_V:
                    scales[index] = 1e6
                elif unit in (FIFF.FIFF_UNIT_NONE, 0):
                    units[index] = ""
                elif unit == FIFF.FIFF_UNIT_CEL:
                    units[index] = "degC"
                else:
                    raise ValueError(f"EDF export does not yet support the physical unit of channel {study.channels[index]}. No output was written.")

        def samples(start, end):
            if recording.raw is not None:
                values = recording.raw.get_data(start=start, stop=end) * scales[:, None]
            else:
                values = recording.get_uv(study.channels, start / rate, end / rate)
            return np.asarray(values, dtype=np.float64)

        minimum = np.full(len(study.channels), np.inf)
        maximum = np.full(len(study.channels), -np.inf)
        gaps = []
        trigger_indices = [i for i, kind in enumerate(recording.raw.get_channel_types()) if kind == "stim"] if recording.raw is not None else []
        chunk = rate * 60
        for start in range(0, study.n_samples, chunk):
            end = min(study.n_samples, start + chunk)
            values = samples(start, end)
            finite = np.isfinite(values)
            for index in trigger_indices:
                trigger_values = values[index, finite[index]]
                if not np.allclose(trigger_values, np.rint(trigger_values), rtol=0, atol=1e-8):
                    raise ValueError("Trigger channels contain noninteger values and cannot be exported losslessly to EDF.")
            minimum = np.minimum(minimum, np.where(finite, values, np.inf).min(axis=1))
            maximum = np.maximum(maximum, np.where(finite, values, -np.inf).max(axis=1))
            _gap_runs(~finite.all(axis=0), start, rate, gaps)
            progress(5 + int(35 * end / study.n_samples), "Checking signal ranges and missing data")
        # All-missing channels remain missing via BAD annotations, with a defined
        # numerical range for the explicitly marked placeholders.
        minimum[~np.isfinite(minimum)] = 0
        maximum[~np.isfinite(maximum)] = 0
        minimum = np.floor(np.minimum(minimum, 0)) - 1
        maximum = np.ceil(np.maximum(maximum, 0)) + 1
        for index in trigger_indices:
            # MNE reads trigger signals as integers. An integer physical/digital
            # mapping prevents fractional quantization from changing event codes.
            if minimum[index] >= -1 and maximum[index] <= 65536:
                minimum[index], maximum[index] = 0, 65535
            elif minimum[index] >= -32769 and maximum[index] <= 32768:
                minimum[index], maximum[index] = -32768, 32767
            else:
                raise ValueError("Trigger values exceed EDF's 16-bit range. Use BDF or the original recording.")
        if (minimum < -9999999).any() or (maximum > 99999999).any():
            raise ValueError("Signal range exceeds the EDF header limits. Use the original recording format.")
        annotations = []
        if recording.raw is not None:
            for onset, duration, description in zip(recording.raw.annotations.onset,
                                                    recording.raw.annotations.duration,
                                                    recording.raw.annotations.description):
                annotations.append((float(onset - recording.raw.first_time), float(duration), str(description)))
        for span in study.bad_spans:
            reason = str(span.get("reason", "Excluded interval"))
            annotations.append((float(span["start_sec"]), float(span["end_sec"] - span["start_sec"]),
                                reason if reason.lower().startswith("bad") else "BAD " + reason))
        annotations.extend((a, b - a, "BAD acquisition gap") for a, b in gaps)
        count = math.ceil(study.n_samples / rate)
        padded_samples = count * rate - study.n_samples
        if padded_samples:
            annotations.append((study.duration, padded_samples / rate, "BAD EDF final-record padding"))
        if study.first_timestamp:
            start_datetime = datetime.fromisoformat(study.first_timestamp)
            if start_datetime.tzinfo is not None:
                start_datetime = start_datetime.astimezone(timezone.utc).replace(tzinfo=None)
        else:
            # EDF mandates a date. Mark its placeholder so reimport keeps the
            # acquisition time unknown, rather than inventing a measurement date.
            start_datetime = datetime(1985, 1, 1)
            annotations.append((0.0, 0.0, UNKNOWN_START))
        if not 1985 <= start_datetime.year <= 2084:
            raise ValueError("The acquisition year is outside EDF's supported date range (1985-2084).")
        annotations = sorted(set(annotations))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="eeg-edf-") as temporary:
            # The native EDF library uses narrow Windows filenames; use an ASCII
            # temporary path and publish with Python's Unicode-aware file API.
            temporary_edf = Path(temporary) / "signals.edf"
            writer = pyedflib.EdfWriter(str(temporary_edf), len(study.channels), file_type=pyedflib.FILETYPE_EDFPLUS)
            try:
                writer.set_number_of_annotation_signals(min(64, max(1, math.ceil(len(annotations) / count))))
                writer.setStartdatetime(start_datetime)
                writer.setSignalHeaders([
                    {"label": name, "dimension": units[i], "sample_frequency": rate,
                     "physical_min": minimum[i], "physical_max": maximum[i],
                     "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": ""}
                    for i, name in enumerate(study.channels)
                ])
                for start in range(0, study.n_samples, chunk):
                    end = min(study.n_samples, start + chunk)
                    values = np.nan_to_num(samples(start, end), nan=0, posinf=0, neginf=0)
                    for offset in range(0, values.shape[1], rate):
                        block = values[:, offset:offset + rate]
                        if block.shape[1] < rate:
                            block = np.pad(block, ((0, 0), (0, rate - block.shape[1])))
                        if writer.blockWritePhysicalSamples(np.ascontiguousarray(block).ravel()) != 0:
                            raise RuntimeError("The EDF writer could not write the next signal record.")
                    progress(40 + int(50 * end / study.n_samples), "Writing EDF+ signals")
                for onset, duration, description in annotations:
                    if writer.writeAnnotation(onset, duration, description) != 0:
                        raise RuntimeError("The EDF writer could not preserve a source or missing-data annotation.")
            finally:
                writer.close()
            digest = hashlib.sha256()
            with temporary_edf.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            manifest = {"format": "EEG Reviewer EDF+ export", "source": study.source,
                        "original_study": study.metadata.get("original_study"),
                        "original_samples": study.n_samples, "sampling_rate_hz": rate,
                        "first_timestamp": study.first_timestamp, "channels": study.channels,
                        "units": units, "mapping": study.mapping, "excluded_channels": study.excluded,
                        "missing_sample_intervals": gaps, "final_record_padding_samples": padded_samples,
                        "placeholder_policy": "Missing samples and final padding use zero placeholders with BAD annotations; exclude these intervals.",
                        "digital_resolution": [(b - a) / 65535 for a, b in zip(minimum, maximum)],
                        "annotations": annotations, "sha256": digest.hexdigest()}
            # Write both completed files to unique siblings before publishing.
            staged = destination.with_name("." + uuid.uuid4().hex + ".edf.tmp")
            staged_json = staged.with_suffix(".json")
            try:
                shutil.copyfile(temporary_edf, staged)
                write_json(staged_json, manifest)
                if destination.exists() or sidecar.exists():
                    raise ValueError("That destination was created during export. Choose another name.")
                staged.rename(destination)
                staged_json.rename(sidecar)
            finally:
                staged.unlink(missing_ok=True)
                staged_json.unlink(missing_ok=True)
        progress(100, "EDF+ exported with conversion details in its JSON sidecar")
        return destination
    finally:
        recording.close()
