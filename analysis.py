"""Analysis helpers for the accelerometer take-home exercise.

Most functions consume the per-second *envelope* produced by process_data.py.
The envelope has one row per second with columns:
    window_start_unix, n, x_mean, x_std, x_min, x_max  (same for y and z)

Frequency-domain functions read short windows of the cleaned 800 Hz CSV on demand
via read_clean_window().
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Column names used in the cleaned raw CSV files
RAW_COLS = ["accel_x", "accel_y", "accel_z", "unix_timestamp"]

# Axis labels used throughout
AXES = ("x", "y", "z")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_file_envelope(stem, artifacts_dir="artifacts"):
    """Load the per-second envelope for one day's file.

    'stem' is the filename without extension, e.g. 'iov.log_2025_11_04'.
    """
    path = Path(artifacts_dir) / f"{stem}_env.parquet"
    env = pd.read_parquet(path).sort_values("window_start_unix").reset_index(drop=True)
    env["window_dt"] = pd.to_datetime(env["window_start_unix"], unit="s", utc=True)
    return env


# ---------------------------------------------------------------------------
# Part 2 — Exploratory analysis
# ---------------------------------------------------------------------------

def global_axis_stats(env):
    """Compute mean, std, min, max for each axis across the whole file.

    Uses the per-second envelope sums so the result is exact without
    reading the raw data again.
    """
    n = env["n"].to_numpy(dtype="float64")
    total = n.sum()
    rows = {}
    for ax in AXES:
        m = env[f"{ax}_mean"].to_numpy(dtype="float64")
        s = env[f"{ax}_std"].to_numpy(dtype="float64")
        # weighted mean and variance across all windows
        mean = (m * n).sum() / total
        variance = ((s**2 + m**2) * n).sum() / total - mean**2
        rows[ax] = {
            "count": int(total),
            "mean": mean,
            "std": max(variance, 0.0) ** 0.5,
            "min": float(env[f"{ax}_min"].min()),
            "max": float(env[f"{ax}_max"].max()),
        }
    return pd.DataFrame(rows).T[["count", "mean", "std", "min", "max"]]


def add_magnitude(env):
    """Add two magnitude columns to the envelope.

    mag_mean — magnitude of the per-second mean vector.
               At rest this equals gravity (~9.8). During motion the oscillations
               cancel when averaged, so it barely changes.

    mag_rms  — sqrt of the mean squared acceleration per second.
               This *does* capture the oscillation energy, so it rises above
               gravity during motion. Use this for the magnitude-over-time plot.
    """
    env = env.copy()
    env["mag_mean"] = np.sqrt(env["x_mean"]**2 + env["y_mean"]**2 + env["z_mean"]**2)
    env["mag_rms"] = np.sqrt(
        (env["x_mean"]**2 + env["x_std"]**2) +
        (env["y_mean"]**2 + env["y_std"]**2) +
        (env["z_mean"]**2 + env["z_std"]**2)
    )
    return env


def vibration_level(env):
    """Per-second vibration level: RMS of the three axis standard deviations.

    When the sensor is still, each axis std is near the noise floor, so this
    value is small. Any motion or vibration raises it. Used to separate
    stationary periods from active ones.
    """
    return np.sqrt(env["x_std"]**2 + env["y_std"]**2 + env["z_std"]**2)


def stationary_mask(env, threshold=None):
    """Return a boolean mask marking windows where the sensor looks stationary.

    The threshold is auto-detected from the quiet end of the vibration
    distribution if not provided.
    Returns: (mask, threshold_value)
    """
    level = vibration_level(env).to_numpy()
    if threshold is None:
        quiet_floor = np.percentile(level, 5)
        threshold = max(quiet_floor * 3.0, quiet_floor + 1e-6)
    mask = pd.Series(level <= threshold, index=env.index)
    return mask, float(threshold)


def orientation_from_stationary(env, mask):
    """Estimate the sensor's orientation from the gravity vector.

    During stationary windows the average acceleration equals gravity, so
    the weighted mean across those windows gives the gravity direction.
    Returns a dict with the gravity vector, its magnitude, and tilt angles.
    """
    st = env[mask]
    n = st["n"].to_numpy(dtype="float64")
    total = n.sum()

    # weighted mean acceleration for each axis -> gravity vector
    gx = (st["x_mean"].to_numpy(dtype="float64") * n).sum() / total
    gy = (st["y_mean"].to_numpy(dtype="float64") * n).sum() / total
    gz = (st["z_mean"].to_numpy(dtype="float64") * n).sum() / total
    g = np.array([gx, gy, gz])
    gmag = float(np.linalg.norm(g))

    # angle between gravity and each axis
    angle = {ax: float(np.degrees(np.arccos(np.clip(g[i] / gmag, -1, 1))))
             for i, ax in enumerate(AXES)}
    dominant = AXES[int(np.argmax(np.abs(g)))]

    return {
        "gravity_vector": {"x": gx, "y": gy, "z": gz},
        "gravity_magnitude": gmag,
        "dominant_axis": dominant,
        "angle_from_axis_deg": angle,
        "stationary_windows": int(mask.sum()),
    }


# ---------------------------------------------------------------------------
# Frequency domain — reads from the cleaned 800 Hz file
# ---------------------------------------------------------------------------

def read_clean_window(stem, start_unix, end_unix, artifacts_dir="artifacts",
                      chunksize=1_000_000):
    """Read raw 800 Hz samples between start_unix and end_unix from the clean file.

    Streams in chunks and stops as soon as it passes the end of the window,
    so short windows near the start of the file are fast to read.
    """
    path = Path(artifacts_dir) / f"{stem}_clean.gz"
    frames = []
    for chunk in pd.read_csv(path, chunksize=chunksize):
        ts = chunk["unix_timestamp"].to_numpy()
        if ts[-1] < start_unix:
            continue                          # haven't reached the window yet
        frames.append(chunk[(ts >= start_unix) & (ts < end_unix)])
        if ts[-1] >= end_unix:
            break                             # past the window, stop reading
    if not frames:
        return pd.DataFrame(columns=RAW_COLS)
    result = pd.concat(frames).reset_index(drop=True)
    # Some files contain interleaved data streams (e.g. iov.log_2025_10_26 has
    # two channels offset by ~3 s written in mixed order). Sort by timestamp so
    # all downstream callers receive chronological data.
    if not result["unix_timestamp"].is_monotonic_increasing:
        result = result.sort_values("unix_timestamp").reset_index(drop=True)
    return result


def pick_active_quiet_windows(env, search_limit=14400):
    """Find timestamps of the most and least energetic seconds in the file.

    Only searches the first search_limit seconds so the subsequent raw read
    is cheap (reading from near the start of the file is fast).
    Returns: (t_active, t_quiet) as Unix timestamps.
    """
    head = env.iloc[:search_limit] if len(env) > search_limit else env
    level = vibration_level(head).to_numpy()
    t_active = float(head["window_start_unix"].iloc[level.argmax()])
    t_quiet = float(head["window_start_unix"].iloc[level.argmin()])
    return t_active, t_quiet


# ---------------------------------------------------------------------------
# Part 3 — Transient / anomaly detection
# ---------------------------------------------------------------------------

def add_transient_scores(env):
    """Score each second by how extreme its acceleration swing is.

    Per-second peak-to-peak excursion (max − min) is computed for each axis;
    the worst axis is kept. A robust z-score (median + MAD instead of mean + std)
    converts that into a "how unusual is this second?" score that is not thrown
    off by the constant background vibration.
    """
    env = env.copy()
    for ax in AXES:
        env[f"{ax}_pp"] = env[f"{ax}_max"] - env[f"{ax}_min"]

    env["pp"] = env[["x_pp", "y_pp", "z_pp"]].max(axis=1)
    env["pp_axis"] = env[["x_pp", "y_pp", "z_pp"]].idxmax(axis=1).str[0]

    median = env["pp"].median()
    mad = (env["pp"] - median).abs().median() or 1.0
    env["pp_rz"] = 0.6745 * (env["pp"] - median) / mad   # robust z-score
    return env


def detect_transients(env, rz_thresh=6.0, merge_gap_s=5, top_n=10):
    """Find the top shock events in the file.

    1. Flag every second whose robust z-score exceeds rz_thresh.
    2. Merge flagged seconds that are within merge_gap_s of each other
       into a single event.
    3. Return the top_n events sorted by peak severity.
    """
    e = env if "pp_rz" in env.columns else add_transient_scores(env)
    ts = e["window_start_unix"].to_numpy()
    flagged = e.index[e["pp_rz"] > rz_thresh].to_numpy()

    # merge nearby flagged seconds into events
    events = []
    if len(flagged):
        start = prev = flagged[0]
        for idx in flagged[1:]:
            if ts[idx] - ts[prev] <= merge_gap_s:
                prev = idx                    # extend current event
            else:
                events.append((start, prev))  # close current event
                start = prev = idx            # start new one
        events.append((start, prev))

    # summarise each event
    rows = []
    for start, end in events:
        seg = e.loc[start:end]
        peak_idx = seg["pp"].idxmax()
        rows.append({
            "peak_dt":    e.loc[peak_idx, "window_dt"],
            "peak_unix":  float(e.loc[peak_idx, "window_start_unix"]),
            "peak_pp":    float(e.loc[peak_idx, "pp"]),
            "axis":       e.loc[peak_idx, "pp_axis"],
            "peak_rz":    float(e.loc[peak_idx, "pp_rz"]),
            "duration_s": int(ts[end] - ts[start] + 1),
        })

    ev = pd.DataFrame(rows).sort_values("peak_pp", ascending=False).reset_index(drop=True)
    return ev.head(top_n) if top_n else ev


def characterize_events(stem, events, half_window_s=2.0):
    """Read raw data around each event peak and summarise it.

    Returns a summary DataFrame and a dict of raw windows keyed by peak_unix.
    """
    wins = {}
    rows = []
    for _, r in events.iterrows():
        raw = read_clean_window(
            stem,
            r["peak_unix"] - half_window_s,
            r["peak_unix"] + half_window_s,
        )
        wins[r["peak_unix"]] = raw

        magnitude = np.sqrt(raw["accel_x"]**2 + raw["accel_y"]**2 + raw["accel_z"]**2)
        rows.append({
            "peak_dt":    r["peak_dt"],
            "axis":       r["axis"],
            "duration_s": r["duration_s"],
            "peak_abs_a": float(magnitude.max()),
            "peak_z":     float(raw["accel_z"].abs().max()),
            "peak_rz":    round(r["peak_rz"], 1),
        })
    return pd.DataFrame(rows), wins


# ---------------------------------------------------------------------------
# Cross-day comparison
# ---------------------------------------------------------------------------

def per_day_features(artifacts_dir="artifacts"):
    """Summarise each day's envelope into one row of comparable features.

    All features come from the envelope (no raw reads), so this runs fast
    across all 45 files.
    """
    from datetime import date as _date
    rows = []
    for path in sorted(Path(artifacts_dir).glob("*_env.parquet")):
        stem = path.name.replace("_env.parquet", "")
        env = add_transient_scores(load_file_envelope(stem, artifacts_dir))
        stats = global_axis_stats(env)
        mask, _ = stationary_mask(env)
        ori = orientation_from_stationary(env, mask)
        level = vibration_level(env)
        # Parse date from filename (e.g. iov.log_2025_10_26 -> 2025-10-26).
        # Using the filename avoids the UTC-vs-local-time shift that affects
        # the first sample's timestamp.
        parts = stem.replace("iov.log_", "").split("_")
        try:
            file_date = _date(int(parts[0]), int(parts[1]), int(parts[2]))
        except (ValueError, IndexError):
            file_date = env["window_dt"].iloc[0].date()
        rows.append({
            "stem":        stem,
            "date":        file_date,
            "n_seconds":   len(env),
            "g_mag":       ori["gravity_magnitude"],
            "tilt_deg":    ori["angle_from_axis_deg"][ori["dominant_axis"]],
            "z_std":       float(stats.loc["z", "std"]),
            "active_frac": float(1 - mask.mean()),
            "energy_med":  float(level.median()),
            "pp_p99":      float(env["pp"].quantile(0.99)),
            "pp_max":      float(env["pp"].max()),
        })
    return pd.DataFrame(rows)


def flag_anomalous_days(feat, z_thresh=3.5):
    """Flag days that are outliers compared to the rest of the record.

    Each feature is robust-z-scored across all days. A day is flagged if
    any single feature has |z| > z_thresh.
    """
    score_cols = ("tilt_deg", "g_mag", "z_std", "active_frac",
                  "energy_med", "pp_p99", "pp_max")
    out = feat.copy()
    worst_z = np.zeros(len(feat))

    for col in score_cols:
        x = feat[col].to_numpy(dtype="float64")
        median = np.median(x)
        mad = np.median(np.abs(x - median)) or 1.0
        rz = 0.6745 * (x - median) / mad
        out[f"{col}_z"] = rz
        worst_z = np.maximum(worst_z, np.abs(rz))

    out["max_abs_z"] = worst_z
    out["anomalous"] = worst_z > z_thresh
    return out.sort_values("max_abs_z", ascending=False).reset_index(drop=True)
