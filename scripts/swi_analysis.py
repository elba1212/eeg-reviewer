"""First-pass spike-wave candidate detection used by the desktop review app."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal


def detect_spike_wave_candidates(
    raw,
    picks: list[str] | None = None,
    threshold_z: float = 6.0,
    refractory_sec: float = 0.25,
    min_abs_uv: float = 75.0,
    max_abs_uv: float = 1500.0,
    min_peak_width_ms: float = 20.0,
    max_peak_width_ms: float = 70.0,
) -> pd.DataFrame:
    """Find narrow peak candidates for expert visual review.

    Half-prominence width is a screening proxy, not a morphology classifier.
    It reduces broad slow-wave and K-complex-like candidates; visual review remains necessary.
    """
    import mne

    work = raw.copy().load_data(verbose="ERROR").filter(1.0, 40.0, picks=picks, verbose="ERROR")
    data_uv = work.get_data(picks=picks) * 1e6
    names = [work.ch_names[i] for i in mne.pick_channels(work.ch_names, picks)] if picks else work.ch_names
    sfreq = float(work.info["sfreq"])
    refractory = max(1, int(round(refractory_sec * sfreq)))
    events = []

    for ch_idx, ch_name in enumerate(names):
        x = data_uv[ch_idx]
        finite = np.isfinite(x)
        if not finite.any():
            continue
        med = np.nanmedian(x)
        mad = np.nanmedian(np.abs(x - med))
        robust_sigma = 1.4826 * mad if mad > 0 else np.nanstd(x)
        if robust_sigma <= 0 or not np.isfinite(robust_sigma):
            continue

        z = np.abs((x - med) / robust_sigma)
        height = max(threshold_z, min_abs_uv / robust_sigma)
        peaks, props = signal.find_peaks(z, height=height, distance=refractory)
        widths, _, left_ips, right_ips = signal.peak_widths(z, peaks, rel_height=0.5)
        min_width = max(0.0, float(min_peak_width_ms)) * sfreq / 1000.0
        max_width = max(min_width, float(max_peak_width_ms)) * sfreq / 1000.0

        for peak, peak_height, width, left_ip, right_ip in zip(
            peaks, props["peak_heights"], widths, left_ips, right_ips
        ):
            if width < min_width or width > max_width:
                continue
            amplitude = float(x[peak])
            if abs(amplitude) > max_abs_uv:
                continue
            peak_sec = peak / sfreq
            events.append({
                "channel": ch_name,
                "peak_sec": peak_sec,
                "start_sec": max(0.0, float(left_ip) / sfreq),
                "end_sec": float(right_ip) / sfreq,
                "amplitude_uv": amplitude,
                "robust_z": float(peak_height),
            })

    columns = ["channel", "peak_sec", "start_sec", "end_sec", "amplitude_uv", "robust_z"]
    if not events:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(events, columns=columns).sort_values(
        ["peak_sec", "channel"]
    ).reset_index(drop=True)
