"""Connected sleep stages and bounded-memory multitaper EEG spectrograms."""
from concurrent.futures import CancelledError
from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np

STAGE_Y = {"W":4,"R":3,"N1":2,"N2":1,"N3":0,"UNKNOWN":np.nan}


def hypnogram_points(hypnogram, duration):
    """Return minutes/stage points, connecting only adjacent known epochs."""
    x, y = [], []
    previous_end = None
    for row in hypnogram.sort_values("start_sec",kind="stable").itertuples(index=False):
        start, end = float(row.start_sec), float(row.end_sec)
        level = STAGE_Y.get(str(row.stage),np.nan)
        if not np.isfinite([start,end,level]).all() or min(duration,end) <= max(0,start):
            previous_end = None
            if x:
                x.append(np.nan); y.append(np.nan)
            continue
        start,end = max(0,start),min(duration,end)
        if previous_end is None or abs(start-previous_end) > 1e-6:
            if x and np.isfinite(x[-1]):
                x.append(np.nan); y.append(np.nan)
        # Repeating the boundary time at the next stage creates a vertical
        # transition. Missing epochs insert NaNs rather than fictitious stages.
        x.extend([start/60,end/60])
        y.extend([level,level])
        previous_end = end
    while x and not np.isfinite(x[-1]):
        x.pop(); y.pop()
    return np.asarray(x,dtype=float), np.asarray(y,dtype=float)


@dataclass
class Spectrogram:
    frequencies: np.ndarray
    time_edges: np.ndarray
    frequency_edges: np.ndarray
    power_db: np.ndarray
    levels: tuple
    window_sec: float
    step_sec: float
    valid_windows: int


def compute_spectrogram(recording, channel, cancelled=lambda:False, win_sec=10, step_sec=5, fmax=40):
    """One-sided PSD in uV squared/Hz, using four concentration-weighted DPSS tapers.

    Signal is read in at most 24-window blocks. Every window intersecting missing
    samples or an excluded interval stays NaN, preserving acquisition time.
    """
    from scipy.signal.windows import dpss
    sfreq = recording.study.sfreq
    n_samples = recording.study.n_samples
    if not math.isfinite(sfreq) or sfreq <= 0 or n_samples < 4:
        raise ValueError("At least four signal samples and a positive sample rate are needed for the spectrogram.")
    if channel not in recording.study.channels:
        raise ValueError("Choose a channel present in this recording.")
    if not (math.isfinite(win_sec) and math.isfinite(step_sec) and 0 < step_sec <= win_sec):
        raise ValueError("Spectrogram window and step must be positive, with step no longer than the window.")
    if not math.isfinite(fmax) or fmax <= 0:
        raise ValueError("Spectrogram maximum frequency must be positive.")
    if cancelled():
        raise CancelledError()
    length = min(n_samples,max(4,int(round(win_sec*sfreq))))
    hop = min(length,max(1,int(round(step_sec*sfreq))))
    starts = np.arange(0,n_samples-length+1,hop,dtype=np.int64)
    frequencies = np.fft.rfftfreq(length,1/sfreq)
    lower = .5 if sfreq/2 > .5 else 0
    selected = (frequencies >= lower) & (frequencies <= min(fmax,sfreq/2))
    if not selected.any():
        raise ValueError("No spectrogram frequency bins are available at this sampling rate.")
    tapers, ratios = dpss(length,min(2.5,(length-1)/2),Kmax=min(4,length-1),
                          sym=False,norm=2,return_ratios=True)
    weights = ratios/ratios.sum()
    energy = np.sum(tapers*tapers,axis=1)
    one_sided = np.ones(len(frequencies))
    one_sided[1:-1 if length%2 == 0 else None] = 2
    output = np.full((int(selected.sum()),len(starts)),np.nan,dtype=np.float32)
    valid_total = 0
    for column in range(0,len(starts),24):
        if cancelled():
            raise CancelledError()
        block_starts = starts[column:column+24]
        begin, end = int(block_starts[0]), int(block_starts[-1]+length)
        values = recording.get_uv([channel],begin/sfreq,end/sfreq)[0]
        windows = np.lib.stride_tricks.sliding_window_view(values,length)[::hop][:len(block_starts)]
        valid = np.isfinite(windows).all(axis=1)
        for span in recording.study.bad_spans:
            valid &= ~((block_starts/sfreq < float(span["end_sec"])) &
                       ((block_starts+length)/sfreq > float(span["start_sec"])))
        if not valid.any():
            continue
        data = windows[valid].copy()
        data -= data.mean(axis=1,keepdims=True)
        psd = np.zeros((len(data),len(frequencies)),dtype=np.float64)
        for taper,weight,normalizer in zip(tapers,weights,energy):
            spectra = np.fft.rfft(data*taper,axis=1)
            psd += weight*(spectra.real**2+spectra.imag**2)/(sfreq*normalizer)
        psd *= one_sided
        db = 10*np.log10(np.maximum(psd[:,selected],1e-12))
        output[:,column+np.flatnonzero(valid)] = db.T.astype(np.float32)
        valid_total += int(valid.sum())
    if cancelled():
        raise CancelledError()
    centers = (starts+length/2)/sfreq
    if len(centers) == 1:
        time_edges = np.array([0,length/sfreq])
    else:
        time_edges = np.r_[centers-hop/sfreq/2,centers[-1]+hop/sfreq/2]
    frequency_values = frequencies[selected]
    df = sfreq/length
    frequency_edges = np.r_[frequency_values-df/2,frequency_values[-1]+df/2]
    finite = output[np.isfinite(output)]
    if finite.size:
        low,high = np.percentile(finite,[5,95])
        if high-low < 1:
            low,high = low-1,high+1
        levels = (float(low),float(high))
    else:
        levels = (-40.,40.)
    return Spectrogram(frequency_values,time_edges,frequency_edges,output,levels,
                       length/sfreq,hop/sfreq,valid_total)


def spectrogram_key(study, channel):
    source = Path(study.source)
    stat = source.stat()
    excluded = tuple(sorted((float(span["start_sec"]),float(span["end_sec"])) for span in study.bad_spans))
    return (study.id,str(source.resolve()),stat.st_size,stat.st_mtime_ns,study.sfreq,
            study.n_samples,channel,excluded)


def load_spectrogram(study, channel, cancellation):
    """Run in a Python worker thread with its own read-only recording handle."""
    from .recordings import Recording
    if cancellation.is_set():
        raise CancelledError()
    recording = Recording(study)
    try:
        return compute_spectrogram(recording,channel,cancellation.is_set)
    finally:
        recording.close()
