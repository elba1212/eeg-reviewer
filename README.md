# EEG Reviewer

A local Windows desktop application for expert review of sleep EEG. This is research software; it does not provide a diagnosis.

## Privacy

This repository contains application code and general setup instructions only. It contains no EEG recordings, patient details, study identifiers, recording metadata, annotations, or analysis reports. The desktop app processes selected EEG files locally and does not upload recordings. Keep recordings and all derived files in your local workspace; do not add them to this repository.

The default workspace is `%LOCALAPPDATA%\EEGReviewer\Workspace`.

## Run on Windows

Install Python 3.11, download this repository as a ZIP, and extract it. Open PowerShell in the extracted `eeg-reviewer` folder, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then double-click `Start EEG Reviewer.cmd` in the folder.

The app can read EDF/EDF+, BDF, FIF, Micromed VWR, and supported XLTEK text exports. Proprietary recordings may need to be exported to a supported format first.

## Optional Windows app build

To build a standalone app and add it to the Start menu, run these commands in the same PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe scripts\build_desktop.py
.\Install EEG Reviewer.ps1
```

The optional seizure-screening model is not included in this repository. Event flags require qualified expert review. Scalp electrode distribution does not determine an intracranial seizure source.

## Repository hygiene

Recordings, model weights, virtual environments, build output, caches, workspaces, and reports are excluded by `.gitignore`. Check the staged files before every public commit.