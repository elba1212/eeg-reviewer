"""Recover XLTEK electrode identities from the study's own ENT and ERD files."""
from dataclasses import asdict
import hashlib
from pathlib import Path
import re
import struct


def _companion(path, suffix):
    return next((p for p in path.parent.iterdir() if p.is_file()
                 and p.stem.casefold() == path.stem.casefold()
                 and p.suffix.casefold() == suffix), None)


def recover_xltek_mapping(channels, original_source, expected_original=None, sfreq=None):
    original = Path(original_source).resolve()
    if expected_original:
        expected_stem = Path(str(expected_original).replace("\\", "/")).stem
        if original.stem.casefold() != expected_stem.casefold():
            raise ValueError("The channel mapping does not match this export. Select the matching recording or configure the channels manually.")
    ent = _companion(original, ".ent")
    erd = _companion(original, ".erd")
    if ent is None or erd is None:
        raise ValueError("Keep the original .ent and .erd files together. Both are needed to verify channel names and signal order.")
    content = ent.read_bytes()
    lists = [re.findall(r'"([^"\r\n]+)"', value)
             for value in re.findall(r'ChanNames"\s*,\s*\(([^)]*)\)', content.decode("utf-8", errors="replace"))]
    if not lists or not lists[0]:
        raise ValueError("No electrode channel list was found in this ENT file.")
    if any(row != lists[0] for row in lists[1:]):
        raise ValueError("Channel names changed during this recording. A single channel mapping cannot be applied automatically.")
    with erd.open("rb") as handle:
        header = handle.read(4560)
    if len(header) < 4560:
        raise ValueError("The ERD header is incomplete; channel order could not be verified.")
    schema, base = struct.unpack_from("<HH", header, 16)
    if schema not in (7, 8, 9) or base != 1:
        raise ValueError("This ERD header layout is not supported for channel-order verification.")
    rate, count = struct.unpack_from("<di", header, 352)
    if not 1 <= count <= 1024 or len(lists[0]) != count:
        raise ValueError("The channel list does not match the original signal header.")
    physical = list(struct.unpack_from("<" + "i" * count, header, 368))
    if physical != list(range(count)):
        raise ValueError("The physical channel order is not sequential. Export named channels or verify their mapping with the EEG lab.")
    if sfreq is not None and abs(rate - sfreq) > 1e-6:
        raise ValueError("The selected study's sample rate does not match the imported signal.")
    indices = []
    for channel in channels:
        match = re.fullmatch(r"C(\d{3})", channel, re.I)
        if not match or not 1 <= int(match.group(1)) <= count:
            raise ValueError("Automatic ENT mapping requires numbered XLTEK source channels such as C001.")
        indices.append(int(match.group(1)) - 1)
    return {
        "mapping": {channel: lists[0][index] for channel, index in zip(channels, indices)},
        "source": {"file": str(ent), "sha256": hashlib.sha256(content).hexdigest(),
                   "original_study": str(original), "erd_header_sha256": hashlib.sha256(header).hexdigest(),
                   "consistent_channel_lists": len(lists), "physical_channel_order": physical,
                   "sampling_rate_hz": rate, "verification": "Consistent ENT names and sequential ERD physical channel order"},
    }


def apply_channel_mapping(study, recovered):
    from .recordings import canonical_electrode, role_for, SCALP
    before = asdict(study)
    if set(recovered["mapping"]) != set(study.channels):
        raise ValueError("The mapping must identify every imported source channel.")
    study.mapping = dict(recovered["mapping"])
    study.roles = {ch: role_for(study.mapping[ch]) for ch in study.channels}
    study.detection_channels = [ch for ch in study.channels if ch not in study.excluded
                               and canonical_electrode(study.mapping[ch]) in SCALP]
    if study.eeg_channel not in study.detection_channels:
        study.eeg_channel = next((ch for label in ("C3", "C4", "Cz") for ch in study.detection_channels
                                  if canonical_electrode(study.mapping[ch]) == label), "")
    for field, role, preferred in [("eog_channel", "EOG", ("LOC", "ROC")),
                                    ("emg_channel", "EMG", ("EMG", "CHIN"))]:
        candidates = [ch for ch in study.channels if study.roles[ch] == role and ch not in study.excluded]
        if getattr(study, field) not in candidates:
            selected = next((ch for label in preferred for ch in candidates
                             if label in study.mapping[ch].upper()), candidates[0] if candidates else "")
            setattr(study, field, selected)
    study.metadata["mapping_source"] = recovered["source"]
    study.metadata["original_study"] = recovered["source"]["original_study"]
    changed = any(before[key] != asdict(study)[key] for key in
                  ("mapping", "roles", "detection_channels", "eeg_channel", "eog_channel", "emg_channel"))
    study.settings_changed = study.settings_changed or (changed and bool(study.active_run))
    return study
