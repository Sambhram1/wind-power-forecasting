"""Feature groups. Every function takes past windows only, so it cannot see the future."""
import numpy as np
import pywt
from scipy.signal import butter, sosfilt, sosfilt_zi

LAGS = (0, 1, 2, 3, 4, 5, 8, 11, 17, 23, 35, 71, 143)
SPANS = (6, 18, 36, 144)
WAVELET, LEVELS = "db4", 5
MODES, VMD_ALPHA, VMD_ITERS = 5, 2000.0, 100


def _lags(x, name):
    return {f"{name}_lag{k}": x[:, -1 - k] for k in LAGS}


def univariate(split):
    return _lags(split.x[:, 0], "power")


def multivariate(split):
    power, wind, dsin, dcos, temp = split.x.transpose(1, 0, 2)
    out = _lags(wind, "wind") | {"wind_cubed": wind[:, -1] ** 3}
    for name, x in (("power", power), ("wind", wind)):
        for s in SPANS:
            out[f"{name}_mean{s}"] = x[:, -s:].mean(1)
            out[f"{name}_std{s}"] = x[:, -s:].std(1)
    for name, x in (("dir_sin", dsin), ("dir_cos", dcos), ("temp", temp)):
        out[f"{name}_now"] = x[:, -1]
        out[f"{name}_change36"] = x[:, -1] - x[:, -37]
    hour = split.times.hour + split.times.minute / 60
    for name, phase in (("hour", hour / 24), ("year", split.times.day_of_year / 365.25)):
        out[f"{name}_sin"] = np.sin(2 * np.pi * np.asarray(phase))
        out[f"{name}_cos"] = np.cos(2 * np.pi * np.asarray(phase))
    return out


def _summarise(parts, name):
    """parts: (n, components, time). Recent value, slope and strength of each component."""
    out = {}
    for k in range(parts.shape[1]):
        p = parts[:, k]
        out[f"{name}{k}_now"] = p[:, -1]
        out[f"{name}{k}_change3"] = p[:, -1] - p[:, -4]
        out[f"{name}{k}_change12"] = p[:, -1] - p[:, -13]
        out[f"{name}{k}_std36"] = p[:, -36:].std(1)
    return out


def filters(split):
    """One-sided Butterworth low-pass filters plus FFT band energies."""
    out = {}
    for name, x in (("power", split.x[:, 0]), ("wind", split.x[:, 1])):
        for hours in (1, 3, 12):
            sos = butter(2, 1 / (hours * 6), fs=1.0, output="sos")
            start = sosfilt_zi(sos)[:, None, :] * x[None, :, :1]
            low, _ = sosfilt(sos, x, axis=1, zi=start)
            out[f"{name}_lp{hours}h"] = low[:, -1]
            out[f"{name}_lp{hours}h_change6"] = low[:, -1] - low[:, -7]
        energy = np.abs(np.fft.rfft((x - x.mean(1, keepdims=True)) * np.hanning(x.shape[1]))) ** 2
        period_h = np.divide(x.shape[1] / 6, np.arange(energy.shape[1]),
                             out=np.full(energy.shape[1], np.inf), where=np.arange(energy.shape[1]) > 0)
        for low_h, high_h in ((0, 1), (1, 3), (3, 12), (12, 50)):
            band = (period_h > low_h) & (period_h <= high_h)
            out[f"{name}_fft{low_h}-{high_h}h"] = np.log1p(energy[:, band].sum(1))
    return out


def wavelet_components(x):
    """Split (n, time) into LEVELS + 1 additive components, slowest first."""
    coeffs = pywt.wavedec(x, WAVELET, level=LEVELS, axis=1)
    parts = []
    for k in range(len(coeffs)):
        only = [c if i == k else np.zeros_like(c) for i, c in enumerate(coeffs)]
        parts.append(pywt.waverec(only, WAVELET, axis=1)[:, :x.shape[1]])
    return np.stack(parts, axis=1)


def wavelets(split):
    return (_summarise(wavelet_components(split.x[:, 0]), "power_dwt")
            | _summarise(wavelet_components(split.x[:, 1]), "wind_dwt"))


def vmd_components(x, modes=MODES, alpha=VMD_ALPHA, iters=VMD_ITERS):
    """Batched variational mode decomposition of (n, time), following vmdpy (tau=0, init=1)."""
    import torch                     # only VMD needs it; keeps the deployed app light
    x = torch.as_tensor(np.asarray(x, dtype=np.float64))
    n, length = x.shape
    half = length // 2
    mirrored = torch.cat([x[:, :half].flip(1), x, x[:, half:].flip(1)], dim=1)
    # Only non-negative frequencies are optimised; the Hermitian half is implied.
    spectrum = torch.fft.fft(mirrored, dim=1)[:, :length]
    freqs = torch.arange(length, dtype=torch.float64) / (2 * length)
    u = torch.zeros(n, modes, length, dtype=torch.complex128)
    omega = (0.5 / modes * torch.arange(modes, dtype=torch.float64)).repeat(n, 1)
    total = u.sum(1)
    for _ in range(iters):
        for k in range(modes):
            others = total - u[:, k]
            new = (spectrum - others) / (1 + alpha * (freqs - omega[:, k:k + 1]) ** 2)
            weight = new.abs() ** 2
            omega[:, k] = (weight * freqs).sum(1) / weight.sum(1).clamp_min(1e-12)
            total = others + new
            u[:, k] = new
    signal = torch.fft.irfft(torch.nn.functional.pad(u, (0, 1)), n=2 * length, dim=2)
    order = omega.argsort(1)
    signal = signal[:, :, half:half + length].gather(1, order[:, :, None].expand(-1, -1, length))
    return signal.numpy(), omega.gather(1, order).numpy()


def vmd(split, batch=1024):
    out = {}
    for name, x in (("power", split.x[:, 0]), ("wind", split.x[:, 1])):
        centred = x - x.mean(1, keepdims=True)
        results = [vmd_components(centred[i:i + batch]) for i in range(0, len(x), batch)]
        out |= _summarise(np.concatenate([r[0] for r in results]), f"{name}_vmd")
        omega = np.concatenate([r[1] for r in results])
        out |= {f"{name}_vmd{k}_freq": omega[:, k] for k in range(MODES)}
    return out


GROUPS = {"univariate": univariate, "multivariate": multivariate,
          "filters": filters, "wavelets": wavelets, "vmd": vmd}
# The comparison ladder promised in the Phase 1 deck.
LADDER = {
    "Raw univariate": ("univariate",),
    "Raw multivariate": ("univariate", "multivariate"),
    "+ Filters/FFT": ("univariate", "multivariate", "filters"),
    "+ Wavelet": ("univariate", "multivariate", "wavelets"),
    "+ VMD": ("univariate", "multivariate", "vmd"),
    "+ All": ("univariate", "multivariate", "filters", "wavelets", "vmd"),
}
