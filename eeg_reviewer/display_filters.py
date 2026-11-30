"""Display-only EEG filters; source arrays and analysis settings are untouched."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class DisplayFilters:
    highpass: float | None = None
    lowpass: float | None = None
    notch: float | None = None
    notch_width: float = 2.0

    @property
    def enabled(self):
        return any(value is not None for value in (self.highpass, self.lowpass, self.notch))

    def validate(self, sfreq):
        if not math.isfinite(sfreq) or sfreq <= 0:
            raise ValueError("The recording sampling rate must be positive.")
        nyquist = sfreq / 2
        for name, value in (("High-pass", self.highpass), ("Low-pass", self.lowpass), ("Notch", self.notch)):
            if value is not None and (not math.isfinite(value) or not 0 < value < nyquist):
                raise ValueError(f"{name} frequency must be greater than zero and below {nyquist:g} Hz for this recording.")
        if self.highpass is not None and self.lowpass is not None and self.highpass >= self.lowpass:
            raise ValueError("Band-pass requires the high-pass frequency to be lower than the low-pass frequency.")
        if self.notch is not None:
            if not math.isfinite(self.notch_width) or not 0 < self.notch_width < 2 * min(self.notch, nyquist - self.notch):
                raise ValueError("Notch width must be positive and keep the notch band between zero and half the sample rate.")

    def padding_seconds(self):
        if not self.enabled:
            return 0.0
        return max(3.0, 3 / self.highpass if self.highpass is not None else 0,
                   3 / self.notch_width if self.notch is not None else 0)

    def summary(self):
        parts = []
        if self.highpass is not None and self.lowpass is not None:
            parts.append(f"Band-pass {self.highpass:g}-{self.lowpass:g} Hz")
        elif self.highpass is not None:
            parts.append(f"High-pass {self.highpass:g} Hz")
        elif self.lowpass is not None:
            parts.append(f"Low-pass {self.lowpass:g} Hz")
        if self.notch is not None:
            parts.append(f"Notch {self.notch:g} Hz (width {self.notch_width:g} Hz)")
        return " + ".join(parts) if parts else "Unfiltered source traces"


def filter_traces(values, sfreq, settings):
    """Filter finite runs independently, without filtering across missing samples.

    Forward-backward SOS filters preserve trace timing. Runs too short for the
    filter padding are omitted from the filtered display and counted for its
    visible notice. The input is never modified.
    """
    settings.validate(sfreq)
    output = np.array(values, dtype=np.float64, copy=True)
    if output.ndim != 2:
        raise ValueError("EEG traces must have channels by samples shape.")
    if not settings.enabled:
        return output, 0
    from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
    sections = []
    if settings.highpass is not None and settings.lowpass is not None:
        sections.append(butter(4, [settings.highpass, settings.lowpass], btype="bandpass", fs=sfreq, output="sos"))
    elif settings.highpass is not None:
        sections.append(butter(4, settings.highpass, btype="highpass", fs=sfreq, output="sos"))
    elif settings.lowpass is not None:
        sections.append(butter(4, settings.lowpass, btype="lowpass", fs=sfreq, output="sos"))
    if settings.notch is not None:
        b, a = iirnotch(settings.notch, settings.notch / settings.notch_width, fs=sfreq)
        sections.append(tf2sos(b, a))
    sos = np.concatenate(sections)
    padlen = int(3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())))
    omitted = 0
    for channel in output:
        finite = np.isfinite(channel)
        channel[~finite] = np.nan
        edges = np.diff(np.r_[False, finite, False].astype(np.int8))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if end - start <= padlen + 1:
                channel[start:end] = np.nan
                omitted += 1
            else:
                channel[start:end] = sosfiltfilt(sos, channel[start:end], padlen=padlen)
    return output, omitted


def display_window(recording, channels, start, end, settings):
    """Read surrounding signal context, filter it, then crop to the requested view."""
    sfreq = recording.study.sfreq
    settings.validate(sfreq)
    first = max(0, int(round(start * sfreq)))
    last = min(recording.study.n_samples, int(round(end * sfreq)))
    if last <= first:
        raise ValueError("This time window contains no signal samples. Choose a longer window.")
    padding = int(math.ceil(settings.padding_seconds() * sfreq))
    read_first = max(0, first - padding)
    read_last = min(recording.study.n_samples, last + padding)
    values = recording.get_uv(channels, read_first / sfreq, read_last / sfreq)
    filtered, omitted = filter_traces(values, sfreq, settings)
    cropped = filtered[:, first - read_first:last - read_first]
    times = (first + np.arange(last - first)) / sfreq
    return times, cropped, omitted
