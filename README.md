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

## Reviewing missed events

In **EEG review**, choose **Individual SW discharge**, **Rhythmic SW train**, or **Possible seizure**, then click **Drag on EEG to mark** and drag across the event in the scrolling trace. For SW, the channel is taken from the trace row by default; the channel menu lets you choose a channel or mark all channels. Manual marks are highlighted in teal and are kept when analysis is rerun. ACNS terminology uses at least six consecutive, consistently repeating cycles for a rhythmic spike-wave pattern; the app records the reviewer’s label but does not validate morphology.

For SWI, an individual event contributes the one-second bin containing its detected peak (for hand marks, the selected interval midpoint). A marked rhythmic train contributes every one-second bin it overlaps. Multiple channels with activity in the same second count once in the overall SWI.

The EEG review page also shows how many accepted manual SW marks do not overlap an automatic candidate on that channel. This helps compare visual review with the detector; it is not a validated sensitivity estimate.

In **Electrodes & setup**, choose Conservative, Balanced, or Sensitive SW candidate detection, save the settings, and rerun analysis. Automatic candidates must pass the selected amplitude cutoffs and have a 20–70 ms half-prominence peak width after 1–40 Hz filtering. The narrow-width screen is intended to reduce broad slow-wave and K-complex-like marks; it is only a screening proxy, may still pass some sleep transients, and can miss wider epileptiform sharp waves. It is not an EEG morphology classifier, so review candidates and add missed events manually.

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
