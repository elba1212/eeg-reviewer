"""Sensitivity presets for the narrow-peak SW candidate screening rule."""

MIN_PEAK_WIDTH_MS = 20.0
MAX_PEAK_WIDTH_MS = 70.0

DETECTOR_PRESETS = {
    "conservative": {"label": "Conservative (6 z, 75 µV)", "threshold_z": 6.0, "min_abs_uv": 75.0, "min_peak_width_ms": MIN_PEAK_WIDTH_MS, "max_peak_width_ms": MAX_PEAK_WIDTH_MS},
    "balanced": {"label": "Balanced (4.5 z, 50 µV)", "threshold_z": 4.5, "min_abs_uv": 50.0, "min_peak_width_ms": MIN_PEAK_WIDTH_MS, "max_peak_width_ms": MAX_PEAK_WIDTH_MS},
    "sensitive": {"label": "Sensitive (3.5 z, 30 µV)", "threshold_z": 3.5, "min_abs_uv": 30.0, "min_peak_width_ms": MIN_PEAK_WIDTH_MS, "max_peak_width_ms": MAX_PEAK_WIDTH_MS},
}


def detector_config(preset):
    key = preset if isinstance(preset, str) and preset in DETECTOR_PRESETS else "conservative"
    return {"preset": key, **DETECTOR_PRESETS[key]}


def preset_for_thresholds(threshold_z, min_abs_uv):
    try:
        threshold_z, min_abs_uv = float(threshold_z), float(min_abs_uv)
        for key, preset in DETECTOR_PRESETS.items():
            if (float(preset["threshold_z"]) == threshold_z
                    and float(preset["min_abs_uv"]) == min_abs_uv):
                return key
    except (TypeError, ValueError):
        pass
    return "conservative"
