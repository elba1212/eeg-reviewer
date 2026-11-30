"""Displayable sensitivity presets for the first-pass SW peak detector."""

DETECTOR_PRESETS = {
    "conservative": {"label": "Conservative (6 z, 75 ֲµV)", "threshold_z": 6.0, "min_abs_uv": 75.0},
    "balanced": {"label": "Balanced (4.5 z, 50 ֲµV)", "threshold_z": 4.5, "min_abs_uv": 50.0},
    "sensitive": {"label": "Sensitive (3.5 z, 30 ֲµV)", "threshold_z": 3.5, "min_abs_uv": 30.0},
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

