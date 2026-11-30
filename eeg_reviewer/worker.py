"""JSON-line process protocol used by the desktop app and CLI."""
import json
import logging
from pathlib import Path
import traceback

from .storage import Store, clean_json, write_json


def report_progress(directory, percent, message):
    """Progress is optional telemetry; it must never invalidate an EEG job."""
    value = {"progress": percent, "message": message}
    try:
        write_json(Path(directory) / "progress.json", value)
    except OSError as exc:
        logging.getLogger(__name__).warning("Could not update the optional progress file: %s", exc)
    # QProcess reads this channel when available. The file is a fallback for
    # pythonw environments without standard streams.
    try:
        print("EEG_REVIEWER " + json.dumps(value), flush=True)
    except (OSError, ValueError):
        pass


def main(request_path):
    request_path = Path(request_path)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    store = Store(request["workspace"])
    def progress(percent, message):
        report_progress(request_path.parent, percent, message)
    try:
        action = request["action"]
        if action == "discover":
            from .recordings import discover_legacy
            discover_legacy(store)
            result = {"ok": True}
        elif action == "import":
            from .recordings import import_recording
            study = import_recording(request["path"], store, progress, original_source=request.get("original_source"))
            result = {"ok": True, "study_id": study.id}
        elif action == "export_edf":
            from .edf_export import export_edf
            study = store.load(request["study_id"])
            output = export_edf(study, request["destination"], progress)
            result = {"ok": True, "study_id": study.id, "edf": str(output)}
        elif action == "analyze":
            from .pipeline import run_analysis
            study = run_analysis(store, store.load(request["study_id"]), progress, request.get("run_seizures", True))
            result = {"ok": True, "study_id": study.id}
        elif action == "report":
            from .reporting import export_report
            study = store.load(request["study_id"])
            output = export_report(store, study, request["destination"])
            result = {"ok": True, "study_id": study.id, "report": str(output)}
        else:
            raise ValueError(f"Unknown job: {action}")
    except Exception as exc:
        (request_path.parent / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        result = {"ok": False, "error": str(exc)}
    write_json(request_path.parent / "result.json", result)
    print("EEG_REVIEWER " + json.dumps(clean_json(result)), flush=True)
    return 0 if result["ok"] else 1
