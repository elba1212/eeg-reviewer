"""Study manifests and atomic, versioned analysis storage. No EEG dependencies."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
import tempfile
import time
from pathlib import Path
import uuid


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# GUI readers and Windows sync/scanning tools can briefly prevent replacement.
# Retry only access/sharing errors, and keep permanent failures visible to callers.
_REPLACE_RETRY_DELAYS = (0, .02, .04, .08, .16, .32, .5, .5, .5)


def _replace_file(temporary, destination):
    for index, delay in enumerate(_REPLACE_RETRY_DELAYS):
        if delay:
            time.sleep(delay)
        try:
            os.replace(temporary, destination)
            return
        except OSError as exc:
            sharing_error = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32, 33)
            if not sharing_error or index == len(_REPLACE_RETRY_DELAYS) - 1:
                raise


@contextmanager
def _atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        # Each writer owns its staging file. Close it before replacement on
        # Windows; readers always see either the previous or the complete file.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         prefix="." + path.name + ".", suffix=".tmp",
                                         dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            yield handle
        _replace_file(temporary, path)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # A locked temporary must not mask the original save error.
                pass


def write_json(path: Path, value):
    payload = json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False)
    with _atomic_output(path) as handle:
        handle.write(payload)


def write_csv(path, frame):
    with _atomic_output(path) as handle:
        frame.to_csv(handle, index=False)


@dataclass
class Study:
    id: str
    name: str
    source: str
    kind: str
    sfreq: float
    n_samples: int
    channels: list[str]
    mapping: dict[str, str] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    excluded: list[str] = field(default_factory=list)
    detection_channels: list[str] = field(default_factory=list)
    eeg_channel: str = ""
    eog_channel: str = ""
    emg_channel: str = ""
    reference: str = "Unknown / as recorded"
    age: float | None = None
    recording_type: str = "unknown"
    first_timestamp: str | None = None
    bad_spans: list[dict] = field(default_factory=list)
    reviewed_spans: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    active_run: str = ""
    narrative: str = ""
    settings_changed: bool = False

    @property
    def duration(self):
        return self.n_samples / self.sfreq

    @property
    def picks(self):
        return [ch for ch in self.detection_channels if ch not in self.excluded and self.roles.get(ch) == "EEG"]

    def validate(self):
        if not math.isfinite(self.sfreq) or self.sfreq <= 0 or self.n_samples <= 0:
            raise ValueError("Recording sample rate and length must be positive.")
        if self.duration < 30:
            raise ValueError(f"This recording contains only {self.duration:.3f} seconds, less than one 30-second sleep epoch. Export and import the entire recording before sleep staging.")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("Channel names must be unique.")
        if self.age is not None and (not math.isfinite(self.age) or not 0 < self.age < 120):
            raise ValueError("Age must be greater than zero and below 120 years, or left unknown.")
        if self.eeg_channel not in self.channels or self.eeg_channel in self.excluded:
            raise ValueError("Select a usable sleep-staging EEG channel.")
        if self.roles.get(self.eeg_channel) != "EEG":
            raise ValueError("The staging channel must have EEG role.")
        if not self.picks:
            raise ValueError("Select at least one usable EEG channel for spike detection.")
        from .recordings import canonical_electrode, SCALP
        if canonical_electrode(self.mapping.get(self.eeg_channel, "")) not in SCALP:
            raise ValueError("Map the staging channel to a verified scalp electrode first.")
        def mapped_scalp(label):
            return canonical_electrode(label) in SCALP or ("-" in label and all(canonical_electrode(part) in SCALP for part in label.split("-")))
        unmapped = [ch for ch in self.picks if not mapped_scalp(self.mapping.get(ch,""))]
        if unmapped:
            raise ValueError("Verify the electrode mapping for detection channels: " + ", ".join(unmapped))
        for ch, role in [(self.eog_channel, "EOG"), (self.emg_channel, "EMG")]:
            if ch and (ch not in self.channels or ch in self.excluded or self.roles.get(ch) != role):
                raise ValueError(f"Select a usable {role} channel or leave it blank.")


class Store:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        self.root = self.workspace / "desktop_data"
        self.studies = self.root / "studies"
        self.models = self.root / "models"
        self.deleted = self.root / "deleted_studies"

    def directory(self, study_or_id):
        identifier = study_or_id.id if isinstance(study_or_id, Study) else study_or_id
        if not identifier or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in identifier):
            raise ValueError("Invalid internal study identifier")
        return self.studies / identifier

    def save(self, study):
        write_json(self.directory(study) / "study.json", asdict(study))

    def load(self, identifier):
        values = json.loads((self.directory(identifier) / "study.json").read_text(encoding="utf-8"))
        return Study(**{k: v for k, v in values.items() if k in Study.__dataclass_fields__})

    def list_studies(self):
        result = []
        for path in sorted(self.studies.glob("*/study.json")):
            try:
                result.append(self.load(path.parent.name))
            except (ValueError, OSError, TypeError):
                continue
        return sorted(result, key=lambda s: (s.first_timestamp or "", s.name.casefold()))

    def rename(self, identifier, name):
        name = name.strip()
        if not name or len(name) > 256 or any(ord(character) < 32 for character in name):
            raise ValueError("Enter a dataset name of 1-256 characters without line breaks.")
        study = self.load(identifier)
        study.name = name
        self.save(study)
        return study

    def removed_studies(self):
        result = []
        for path in self.deleted.glob("*/study.json"):
            try:
                # Do not follow a substituted trash folder outside this workspace.
                if path.parent.resolve().parent != self.root.resolve() / "deleted_studies":
                    continue
                values = json.loads(path.read_text(encoding="utf-8"))
                self.directory(values["id"])
                marker = path.parent / "removal.json"
                removed = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
                result.append({"token":path.parent.name,"id":values["id"],"name":values["name"],
                               "removed_at":removed.get("removed_at","")})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(result,key=lambda item:item["removed_at"],reverse=True)

    def is_removed(self, identifier):
        return any(item["id"] == identifier for item in self.removed_studies())

    def remove(self, identifier):
        study = self.load(identifier)
        source = self.directory(identifier)
        root = self.root.resolve()
        if source.is_symlink() or source.resolve() != root / "studies" / identifier:
            raise ValueError("The dataset directory must be inside this workspace's study storage.")
        if self.deleted.resolve() != root / "deleted_studies":
            raise ValueError("The removed-dataset directory must be inside this workspace.")
        self.deleted.mkdir(parents=True, exist_ok=True)
        token = identifier + "_" + uuid.uuid4().hex
        destination = self.deleted / token
        if destination.resolve().parent != root / "deleted_studies" or destination.exists():
            raise ValueError("Invalid removed-dataset destination.")
        write_json(source / "removal.json",{"id":study.id,"name":study.name,
                   "removed_at":datetime.now(timezone.utc).isoformat()})
        # Move only the verified app-owned study directory. External source
        # recordings are referenced in the manifest and are never moved/deleted.
        _replace_file(source,destination)
        return token

    def restore(self, token):
        if not token or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in token):
            raise ValueError("Invalid removed-dataset identifier.")
        root = self.root.resolve()
        source = self.deleted / token
        if source.is_symlink() or source.resolve() != root / "deleted_studies" / token:
            raise ValueError("The removed dataset must be inside this workspace.")
        values = json.loads((source / "study.json").read_text(encoding="utf-8"))
        destination = self.directory(values["id"])
        if destination.resolve() != root / "studies" / values["id"]:
            raise ValueError("The restored dataset must stay inside this workspace.")
        if destination.exists():
            raise ValueError("A dataset with this identifier already exists in the library.")
        self.studies.mkdir(parents=True, exist_ok=True)
        _replace_file(source,destination)
        return self.load(values["id"])

    def load_frames(self, study):
        import pandas as pd
        columns = {
            "hypnogram": ["start_sec", "end_sec", "stage", "original_stage", "confidence"],
            "spikes": ["id", "channel", "start_sec", "end_sec", "peak_sec", "amplitude_uv", "robust_z", "status", "origin", "pattern_type"],
            "seizures": ["id", "channel", "start_sec", "end_sec", "score", "status", "origin"],
        }
        directory = self.directory(study) / "runs" / study.active_run
        frames = {}
        for name, fields in columns.items():
            path = directory / f"{name}.csv"
            frame = pd.read_csv(path, keep_default_na=False) if study.active_run and path.exists() else pd.DataFrame(columns=fields)
            if name == "spikes":
                if "pattern_type" not in frame:
                    frame["pattern_type"] = "individual"
                else:
                    frame["pattern_type"] = frame["pattern_type"].replace("", "individual")
            frames[name] = frame
        path = directory / "analysis.json"
        frames["analysis"] = json.loads(path.read_text(encoding="utf-8")) if study.active_run and path.exists() else {"seizure_status": "not_run", "seizure_message": "Seizure screening has not been run.", "coverage": []}
        return frames

    def commit_analysis(self, study, hypnogram, spikes, seizures, analysis):
        run_id = uuid.uuid4().hex[:12]
        directory = self.directory(study) / "runs" / run_id
        for name, frame in [("hypnogram", hypnogram), ("spikes", spikes), ("seizures", seizures)]:
            write_csv(directory / f"{name}.csv", frame)
            write_csv(directory / f"{name}.original.csv", frame)
        analysis = {**analysis, "created_at": datetime.now(timezone.utc).isoformat(), "settings": asdict(study)}
        write_json(directory / "analysis.json", analysis)
        study.active_run = run_id
        study.settings_changed = False
        study.reviewed_spans = []
        self.save(study)

    def save_reviews(self, study, frames):
        if not study.active_run:
            raise ValueError("Run analysis or load saved results before reviewing.")
        directory = self.directory(study) / "runs" / study.active_run
        for name in ("hypnogram", "spikes", "seizures"):
            write_csv(directory / f"{name}.csv", frames[name])
        self.save(study)
