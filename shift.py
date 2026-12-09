from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.io import loadmat, savemat
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from scipy.signal import hilbert


CLIP_PERCENTILE = 99.0
VENT_RANGE = (0.05, 0.75)  # Hz
PERF_RANGE = (40.0 / 60.0, float("inf"))  # Upper edge is capped at Nyquist.
PHASE_PENALTY = 50.0


@dataclass
class ShiftConfig:
    data_path: Path
    output_dir: Path | None = None
    data_key: str | None = None
    mask_key: str | None = "mask"
    dt: float = 0.25
    vent_range: tuple[float, float] = VENT_RANGE
    perf_range: tuple[float, float] = PERF_RANGE
    max_frames: int | None = None
    max_seconds: float | None = None
    phase_penalty: float = PHASE_PENALTY


def _frequency_band(bounds, dt):
    nyquist = 0.5 / dt
    low, high = bounds
    high = min(high, float(np.nextafter(nyquist, 0.0)))
    if not 0 <= low < high:
        raise ValueError(f"Invalid frequency band {bounds} for Nyquist {nyquist:.6g} Hz.")
    return low, high


def _load_input(config):
    path = Path(config.data_path)
    mask = None
    if path.suffix.lower() == ".mat":
        fields = loadmat(path, squeeze_me=True)
        key = config.data_key
        if key is None:
            candidates = ("registered_image", "image", "phantom", "dynamic_image", "data",
                          "img", "xyt", "LungPhantom_XYT")
            key = next((name for name in candidates if name in fields), None)
        if key not in fields:
            raise KeyError(f"No dynamic image field in {path.name}; pass --data-key.")
        raw = fields[key]
        mask = fields.get(config.mask_key)
    else:
        raw = np.load(path)
    if raw.ndim == 4 and raw.shape[-1] == 2:
        raw = raw[..., 0] + 1j * raw[..., 1]
    if raw.ndim != 3:
        raise ValueError("Input must have shape (height, width, frames) or (height, width, frames, 2).")
    frames = raw.shape[-1]
    if config.max_seconds is not None:
        frames = min(frames, round(config.max_seconds / config.dt))
    if config.max_frames is not None:
        frames = min(frames, config.max_frames)
    if frames < 3 or not all(raw.shape[:2]):
        raise ValueError("SHIFT needs a nonempty image with at least three frames.")
    raw = np.nan_to_num(raw[..., :frames])
    if not np.iscomplexobj(raw):
        raw = raw.astype(np.float32)
    if mask is None or mask.shape != raw.shape[:2] or not np.any(mask):
        mask = np.ones(raw.shape[:2], dtype=bool)
    return raw, mask.astype(bool)


def normalize_rows_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    x = x / (np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + 1e-6)
    return x.astype(np.float32)


def background_std(dc_map: np.ndarray) -> float:
    dc_map = np.asarray(dc_map, dtype=np.float32)
    nx, ny = dc_map.shape
    px = max(1, min(8, nx))
    py = max(1, min(8, ny))
    patch = dc_map[:px, ny - py : ny]
    vals = patch[np.isfinite(patch)]
    if vals.size == 0:
        return 0.0
    return float(np.nanstd(vals))


def fractional_ventilation_map(dc_map: np.ndarray, vent_component: np.ndarray) -> np.ndarray:
    dc_map = np.asarray(dc_map, dtype=np.float32)
    vent_component = np.asarray(vent_component, dtype=np.float32)
    bg = float(background_std(dc_map))
    eps = max(1e-8, 1e-8 * float(np.nanmax(np.abs(dc_map)) + 1.0))
    denom = dc_map + (vent_component / 2.0) - np.float32(bg)
    denom = np.maximum(denom, np.float32(eps))
    return np.divide(
        vent_component,
        denom,
        out=np.zeros_like(vent_component, dtype=np.float32),
        where=np.isfinite(denom),
    ).astype(np.float32)


def _spatial_filter(data):
    frames = np.moveaxis(np.abs(data).astype(np.float32), -1, 0)
    guide = frames.mean(axis=0)
    epsilon = (0.01 * max(float(np.percentile(guide, 99)), 1e-6)) ** 2
    mean_guide = uniform_filter(guide, 5, mode="reflect")
    variance = uniform_filter(guide * guide, 5, mode="reflect") - mean_guide * mean_guide
    mean_frame = uniform_filter(frames, (1, 5, 5), mode="reflect")
    covariance = uniform_filter(frames * guide, (1, 5, 5), mode="reflect") - mean_frame * mean_guide
    slope = covariance / (np.maximum(variance, 0) + epsilon)
    intercept = mean_frame - slope * mean_guide
    filtered = (uniform_filter(slope, (1, 5, 5), mode="reflect") * guide
                + uniform_filter(intercept, (1, 5, 5), mode="reflect"))
    return np.moveaxis(filtered.astype(np.float32, copy=False), 0, -1)


def _band_svd(samples, dt, band):
    n = samples.shape[-1]
    frequency = rfftfreq(n, dt)
    keep = (frequency >= band[0]) & (frequency <= band[1])
    filtered = irfft(rfft(samples, axis=-1) * keep, n=n, axis=-1)
    first = np.linalg.eigh(filtered.T @ filtered)[1][:, -1]
    weights = filtered @ first
    return weights @ samples / max(np.linalg.norm(weights), 1e-12)


def _center(length):
    width = max(1, length // 2)
    start = (length - width) // 2
    return slice(start, start + width)


def _harmonics(phase):
    return np.stack((np.cos(phase), np.sin(phase), np.cos(2 * phase), np.sin(2 * phase)), axis=1)


def _fft_seed(seed, dt, band):
    y = np.asarray(seed, dtype=float)
    y = (y - y.mean()) / y.std()
    analytic = hilbert(y)
    native = np.unwrap(np.angle(analytic))
    frequency = rfftfreq(len(y), dt)
    keep = (frequency >= band[0]) & (frequency <= band[1])
    if not keep.any():
        return None
    power = np.abs(rfft(y * np.hanning(len(y)))) ** 2
    peak = frequency[np.argmax(np.where(keep, power, -np.inf))]
    guide = (2 * np.pi * peak) * (np.arange(len(y)) * dt)
    rotated = np.unwrap(np.angle(analytic * np.exp(-1j * guide)))
    offsets = np.rint((rotated + guide - native) / (2 * np.pi))
    offsets -= offsets[0]
    return native + 2 * np.pi * offsets if offsets.any() else None


def _estimate_phase(wave, dt, band, penalty):
    raw_wave = np.asarray(wave)
    wave = np.asarray(wave, dtype=float)
    n = len(wave)
    frequency = np.fft.rfftfreq(n, dt)
    keep = (frequency >= band[0]) & (frequency <= band[1])

    def bandpass(signal):
        return np.fft.irfft(np.fft.rfft(signal) * keep, n=n)

    trace = bandpass(wave - wave.mean())
    spread = trace.std()
    if spread < 1e-12:
        phase = np.arange(n) * (2 * np.pi * dt * (band[0] + band[1]) / 2)
        return phase, "constant"
    seed = bandpass(raw_wave - raw_wave.mean())
    if seed[np.argmax(np.abs(seed))] < 0:
        seed = -seed
    seed = (seed - seed.mean()) / seed.std()
    guided = _fft_seed(seed, dt, band)
    fallback = np.unwrap(np.angle(hilbert(seed))) if guided is None else guided
    if spread <= np.finfo(float).eps * max(wave.std(), np.finfo(float).tiny):
        return fallback, "Hilbert" if guided is None else "Hilbert/FFT"

    # Keep the native numerical seed when the FFT implies no integer-turn change.
    y = np.array(seed, dtype=float)
    y = (y - y.mean()) / y.std()
    phase0 = np.unwrap(np.angle(hilbert(y))) if guided is None else guided
    y = trace / spread
    projected = np.column_stack([bandpass(col) for col in _harmonics(phase0).T])
    scale = np.sqrt(n)
    initial = np.r_[np.zeros(n), np.linalg.lstsq(projected, y, rcond=None)[0] * scale]

    def objective(params):
        phase = phase0 + params[:n]
        coef = params[n:] / scale
        design = _harmonics(phase)
        derivative = np.zeros(n)
        for k in (1, 2):
            i = 2 * (k - 1)
            derivative += k * (coef[i+1] * design[:, i] - coef[i] * design[:, i+1])
        error = bandpass(design @ coef) - y
        grad = bandpass(error)
        curvature = np.diff(phase, 2)
        grad_phase = grad * derivative
        grad_phase[:-2] += penalty * curvature
        grad_phase[1:-1] -= 2 * penalty * curvature
        grad_phase[2:] += penalty * curvature
        loss = 0.5 * (error @ error + penalty * (curvature @ curvature))
        return loss, np.r_[grad_phase, design.T @ grad / scale]

    options = {"maxiter": 8000, "maxfun": 14000, "ftol": 2e-10, "gtol": 1e-6}
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", options=options)
    if not fit.success or np.max(np.abs(fit.x[n:] / scale)) > 3:
        bound = 3 * scale
        bounds = [(None, None)] * n + [(-bound, bound)] * 4
        fits = [minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                         options=options) for start in (initial, fit.x)]
        valid = [result for result in fits if result.success]
        if not valid:
            return fallback, "Hilbert" if guided is None else "Hilbert/FFT"
        fit = min(valid, key=lambda result: result.fun)
    return phase0 + fit.x[:n], "K2"


def _estimate_phases(work, dt, vent_band, perf_band, penalty):
    frames = work.shape[-1]
    rows, cols = (_center(size) for size in work.shape[:2])
    center = work[rows, cols].reshape(-1, frames).astype(np.float32)
    center -= center.mean(axis=-1, keepdims=True)
    cardiac_wave = _band_svd(center, dt, perf_band)
    cardiac, cardiac_mode = _estimate_phase(cardiac_wave, dt, perf_band, penalty)

    harmonics = _harmonics(cardiac).astype(np.float32)
    harmonics -= harmonics.mean(axis=0, keepdims=True)
    q = np.linalg.qr(harmonics, mode="reduced")[0]
    full = work.reshape(-1, frames).astype(np.float32)
    full -= full.mean(axis=-1, keepdims=True)
    respiratory_wave = _band_svd(full - (full @ q) @ q.T, dt, vent_band)
    respiratory, respiratory_mode = _estimate_phase(respiratory_wave, dt, vent_band, penalty)
    frequency = rfftfreq(frames, dt)
    keep = (frequency >= vent_band[0]) & (frequency <= vent_band[1])
    waveform = irfft(rfft(respiratory_wave) * keep, n=frames)
    return respiratory, cardiac, waveform, {"respiratory": respiratory_mode, "cardiac": cardiac_mode}


def _rate_hz(phase, dt):
    positions, indices = np.unique(np.maximum.accumulate(phase), return_index=True)
    if len(positions) < 3 or positions[-1] - positions[0] <= 2 * np.pi:
        return np.gradient(phase, dt) / (2 * np.pi)
    start = np.clip(phase - np.pi, positions[0], positions[-1] - 2 * np.pi)
    seconds = indices * dt
    return 1.0 / (np.interp(start + 2 * np.pi, positions, seconds) - np.interp(start, positions, seconds))


def run_shift(config: ShiftConfig) -> dict:
    """Estimate functional maps and physiological signals from dynamic lung MRI."""
    started = time.perf_counter()
    if not np.isfinite(config.dt) or config.dt <= 0:
        raise ValueError("The frame interval must be finite and positive.")
    if not np.isfinite(config.phase_penalty) or config.phase_penalty < 0:
        raise ValueError("The phase penalty must be finite and nonnegative.")
    vent_range = _frequency_band(config.vent_range, config.dt)
    perf_range = _frequency_band(config.perf_range, config.dt)
    raw, valid_pixels = _load_input(config)
    work = _spatial_filter(raw)
    resp, card, waveform, modes = _estimate_phases(work, config.dt, vent_range, perf_range, config.phase_penalty)
    theta = resp - resp[0]
    vent = normalize_rows_np(np.stack((np.cos(theta), np.sin(theta))).astype(np.float32)).T
    perf = np.column_stack((np.cos(card), np.sin(card)))
    basis = np.column_stack((vent, perf))
    design = np.column_stack((np.ones(len(resp)), basis))
    flat = work.reshape(-1, len(resp))
    coefficients = flat @ np.linalg.pinv(design).T
    residual = np.sqrt(np.mean((flat - coefficients @ design.T) ** 2, axis=1))
    coefficients = coefficients[:, 1:].reshape(*work.shape[:2], 4)
    vent_amplitude = np.sqrt(2) * np.hypot(coefficients[..., 0], coefficients[..., 1])
    perf_amplitude = np.hypot(coefficients[..., 2], coefficients[..., 3]).astype(np.float32)
    dc = np.abs(raw.mean(axis=-1)).astype(np.float32)
    vent_amplitude = vent_amplitude.astype(np.float32)
    vent_amplitude = np.minimum(vent_amplitude, float(np.percentile(vent_amplitude, CLIP_PERCENTILE)))
    vent_map = fractional_ventilation_map(dc, vent_amplitude)
    # Normalize the display map while retaining the fitted cardiac amplitude.
    perf_scale = float(np.percentile(perf_amplitude[valid_pixels], CLIP_PERCENTILE))
    perf_map = np.clip(perf_amplitude / max(perf_scale, 1e-8), 0.0, 1.0)
    result = {
        "dc": dc,
        "vent_map": vent_map,
        "perf_map": perf_map,
        "perf_amplitude": perf_amplitude,
        "mask": valid_pixels,
        "basis": basis.astype(np.float32),
        "coeff_maps": coefficients.astype(np.float32),
        "residual_rms": residual.reshape(raw.shape[:2]).astype(np.float32),
        "respiratory_waveform": waveform.astype(np.float32),
        "respiration_rate_hz": _rate_hz(resp, config.dt).astype(np.float32),
        "heart_rate_hz": _rate_hz(card, config.dt).astype(np.float32),
        "dt": config.dt,
        "shape": raw.shape,
        "phase_modes": modes,
    }
    if config.output_dir is not None:
        folder = Path(config.output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        savemat(folder / "shift_results.mat", result, do_compression=True)
    result["elapsed_sec"] = time.perf_counter() - started
    return result


def _parse_range(text):
    try:
        low, high = map(float, text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use low,high in Hz.") from error
    if not 0 <= low < high:
        raise argparse.ArgumentTypeError("Use an increasing, nonnegative range in Hz.")
    return low, high


def main():
    parser = argparse.ArgumentParser(description="Estimate lung ventilation and perfusion with SHIFT.")
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Save shift_results.mat to this folder.")
    parser.add_argument("--data-key", help="Dynamic image field in a MAT file.")
    parser.add_argument("--mask-key", default="mask", help="2D mask field in a MAT file.")
    parser.add_argument("--dt", type=float, default=0.25, help="Frame interval in seconds.")
    parser.add_argument("--vent-range", type=_parse_range, default=VENT_RANGE)
    parser.add_argument("--perf-range", type=_parse_range, default=PERF_RANGE)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--phase-penalty", type=float, default=PHASE_PENALTY)
    config = ShiftConfig(**vars(parser.parse_args()))
    result = run_shift(config)
    print(f"SHIFT completed for {result['shape']} in {result['elapsed_sec']:.2f} s.")
    if config.output_dir is not None:
        print(f"Saved {config.output_dir / 'shift_results.mat'}")


if __name__ == "__main__":
    main()
