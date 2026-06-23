"""Plotting functions for the accelerometer take-home exercise.

Each function takes an envelope DataFrame (from analysis.load_file_envelope) and
produces one or more matplotlib figures. Frequency-domain functions also call
analysis.read_clean_window() to pull short windows of the cleaned 800 Hz data.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

import analysis as A

FS = 800.0  # nominal sampling rate (Hz)  Nyquist Frequncy = Fs/2 = 400 Hz

# Consistent colour per axis across all plots
AXIS_COLOR = {"x": "tab:red", "y": "tab:green", "z": "tab:blue"}


# ---------------------------------------------------------------------------
# Part 2 — Exploratory analysis
# ---------------------------------------------------------------------------

def report_stats(env):
    """Print and return per-axis statistics (mean, std, min, max)."""
    stats = A.global_axis_stats(env)
    print(stats.round(4).to_string())
    return stats


def plot_time_domain(env, stem=""):
    """Plot all three axes vs time: mean line + per-second min/max band."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    t = env["window_dt"]
    for ax_name, axp in zip(A.AXES, axes):
        axp.fill_between(t, env[f"{ax_name}_min"], env[f"{ax_name}_max"],
                         alpha=0.30, color="tab:blue", label="per-second min/max")
        axp.plot(t, env[f"{ax_name}_mean"], lw=0.5, color="tab:orange", label="mean")
        axp.set_ylabel(f"accel_{ax_name} (m/s²)")
        axp.grid(alpha=0.3)
        axp.legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"Time domain — {stem}  ({len(env):,} seconds ≈ {len(env)/3600:.1f} h)")
    axes[-1].set_xlabel("time (UTC)")
    fig.tight_layout()
    plt.show()


def plot_frequency_domain(stem, env, window_s=60):
    """PSD (active vs. quiet, per axis) and Z-axis spectrogram of the active window."""
    t_act, t_qui = A.pick_active_quiet_windows(env)
    raw_act = A.read_clean_window(stem, t_act, t_act + window_s)
    raw_qui = A.read_clean_window(stem, t_qui, t_qui + window_s)
    print(f"active window: {len(raw_act):,} samples  |  quiet window: {len(raw_qui):,} samples")

    # PSD grid: one row per axis, active on the left, quiet on the right.
    # Compute all PSDs first so each row can be given identical y-axis limits,
    # making the active vs. quiet comparison directly readable.
    psds = {}
    for ax_name in A.AXES:
        col = f"accel_{ax_name}"
        for label, raw in [("Active", raw_act), ("Quiet", raw_qui)]:
            x = raw[col].to_numpy()
            f, p = signal.welch(x - x.mean(), fs=FS, nperseg=min(8192, len(x)))
            psds[(ax_name, label)] = (f, p)

    # Global y-axis limits across all axes and both windows so every panel is
    # directly comparable.
    all_p_global = np.concatenate([p for (f, p) in psds.values()])
    pos_global = all_p_global[all_p_global > 0]
    ymin_g = pos_global.min() * 0.1 if len(pos_global) else 1e-9
    ymax_g = all_p_global.max() * 5

    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True)
    for row, ax_name in enumerate(A.AXES):
        for col_idx, label in enumerate(("Active", "Quiet")):
            panel = axes[row, col_idx]
            f, p = psds[(ax_name, label)]
            panel.semilogy(f, p, lw=0.8, color=AXIS_COLOR[ax_name])
            panel.set_ylim(ymin_g, ymax_g)
            panel.set_title(f"accel_{ax_name} — {label}")
            panel.set_ylabel("PSD ((m/s²)²/Hz)")
            panel.grid(alpha=0.3, which="both")
    for axp in axes[-1]:
        axp.set_xlabel("frequency (Hz)")
    fig.suptitle(f"PSD per axis — {stem}")
    fig.tight_layout()
    plt.show()

    # Spectrogram: Z axis only — shows *when* vibration energy appears
    z = raw_act["accel_z"].to_numpy()
    f, t, Sxx = signal.spectrogram(z - z.mean(), fs=FS, nperseg=2048, noverlap=1024)
    fig, ax = plt.subplots(figsize=(14, 4))
    pcm = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), shading="auto", cmap="magma")
    ax.set_ylabel("frequency (Hz)")
    ax.set_xlabel("seconds within active window")
    ax.set_title(f"Spectrogram — accel_z (active window, {stem})")
    fig.colorbar(pcm, ax=ax, label="dB")
    fig.tight_layout()
    plt.show()
    return raw_act, raw_qui


def plot_magnitude(env, bin_seconds=60):
    """Plot RMS acceleration magnitude over time, aggregated into bins for readability.

    Raw per-second values fluctuate too fast to plot directly; they are binned
    and a median line + min/max band is shown. The gravity baseline (|mean a|)
    is overlaid to show how far motion lifts the magnitude above rest.
    """
    env = A.add_magnitude(env)
    b = (env["window_start_unix"] // bin_seconds).astype("int64")
    agg = env.assign(_b=b).groupby("_b").agg(
        t=("window_dt", "first"),
        med=("mag_rms", "median"),
        lo=("mag_rms", "min"),
        hi=("mag_rms", "max"),
        base=("mag_mean", "median"),
    )
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.fill_between(agg["t"], agg["lo"], agg["hi"],
                    alpha=0.30, color="tab:blue", label=f"RMS |a| min–max per {bin_seconds}s")
    ax.plot(agg["t"], agg["med"], lw=0.9, color="tab:blue", label="RMS |a| median")
    ax.plot(agg["t"], agg["base"], lw=0.9, color="black", alpha=0.7, label="|mean a| (≈ gravity)")
    ax.axhline(9.81, color="red", ls="--", lw=1, label="9.81 m/s²")
    ax.set_ylabel("|a| (m/s²)")
    ax.set_xlabel("time (UTC)")
    ax.set_title(f"Acceleration magnitude over time (binned to {bin_seconds}s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()
    print(f"|mean a| median = {env['mag_mean'].median():.3f} | "
          f"RMS |a| median = {env['mag_rms'].median():.3f}, max = {env['mag_rms'].max():.3f} m/s²")


def detect_stationary(env):
    """Plot vibration level distribution and over time to show rest vs. active periods.

    The histogram shows a clear two-lobe split: the left lobe is stationary
    windows, the right lobe is active ones. The threshold sits in the valley.
    """
    level = A.vibration_level(env)
    mask, thr = A.stationary_mask(env)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7))

    axes[0].hist(np.log10(level.clip(lower=1e-4)), bins=200, color="tab:gray")
    axes[0].axvline(np.log10(thr), color="red", ls="--", label=f"threshold ({thr:.3f})")
    axes[0].set_xlabel("log10(vibration level)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Vibration level distribution (left lobe = stationary, right = active)")
    axes[0].legend()

    axes[1].plot(env["window_dt"], level.clip(lower=1e-4), lw=0.4, color="tab:blue")
    axes[1].axhline(thr, color="red", ls="--", lw=1, label="stationary threshold")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("vibration level (m/s²)")
    axes[1].set_xlabel("time (UTC)")
    axes[1].set_title("Vibration level over time (below the line = stationary)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    plt.show()

    print(f"stationary: {int(mask.sum()):,} / {len(env):,} s "
          f"({100 * mask.mean():.1f}%),  threshold = {thr:.4f} m/s²")
    return mask, thr


def estimate_orientation(env):
    """Print orientation info and plot the gravity vector as a bar chart."""
    mask, _ = A.stationary_mask(env)
    ori = A.orientation_from_stationary(env, mask)
    g = ori["gravity_vector"]

    print(f"gravity vector = ({g['x']:.3f}, {g['y']:.3f}, {g['z']:.3f}) m/s²")
    print(f"|g| = {ori['gravity_magnitude']:.3f}  (expect ~9.81)  |  "
          f"dominant axis = {ori['dominant_axis']}")
    print("angle from each axis: " +
          ", ".join(f"{k} = {v:.1f}°" for k, v in ori["angle_from_axis_deg"].items()))

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(["x", "y", "z"], [g["x"], g["y"], g["z"]],
           color=[AXIS_COLOR["x"], AXIS_COLOR["y"], AXIS_COLOR["z"]])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("gravity component (m/s²)")
    ax.set_title("Gravity vector (mean accel while stationary)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    plt.show()
    return ori


def plot_trends(env):
    """Bar chart of mean vibration level by hour-of-day."""
    level = A.vibration_level(env)
    by_hour = (env.assign(level=level.to_numpy(), hour=env["window_dt"].dt.hour)
                  .groupby("hour")["level"].mean())
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(by_hour.index, by_hour.values, color="tab:purple")
    ax.set_xlabel("hour of day (UTC)")
    ax.set_ylabel("mean vibration level (m/s²)")
    ax.set_title("Within-day activity by hour")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    plt.show()
    return by_hour


# ---------------------------------------------------------------------------
# Part 3 — Transient detection plots
# ---------------------------------------------------------------------------

def plot_transient_severity(env, events):
    """Show peak-to-peak severity over the day and mark the top events."""
    med = env["pp"].median()
    mad = (env["pp"] - med).abs().median()
    thr = med + 6 * mad / 0.6745

    b = (env["window_start_unix"] // 60).astype("int64")
    permin = env.assign(_b=b).groupby("_b").agg(
        t=("window_dt", "first"), pp=("pp", "max")
    )
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(permin["t"], permin["pp"], lw=0.6, color="tab:blue",
            label="per-minute max peak-to-peak")
    ax.axhline(thr, color="red", ls="--", lw=1, label=f"flag threshold (z=6 ≈ {thr:.0f})")
    ax.scatter(events["peak_dt"], events["peak_pp"],
               color="red", zorder=5, s=30, label="top events")
    ax.set_ylabel("peak-to-peak |Δa| (m/s²)")
    ax.set_xlabel("time (UTC)")
    ax.set_title("Transient severity over the day (worst-axis peak-to-peak)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_event_waveforms(events, wins, top_n=4):
    """Raw waveform zoom for the top_n detected events.

    t=0 is aligned to the exact sample with the highest |Z| within each
    window, not just the start of the flagged second.
    """
    top = events.head(top_n).reset_index(drop=True)
    fig, axes = plt.subplots(len(top), 1, figsize=(14, 3 * len(top)))
    if len(top) == 1:
        axes = [axes]
    for k, r in top.iterrows():
        raw = wins[r["peak_unix"]]
        actual_peak_ts = float(raw.loc[raw["accel_z"].abs().idxmax(), "unix_timestamp"])
        rel = raw["unix_timestamp"] - actual_peak_ts
        for col in ("accel_x", "accel_y", "accel_z"):
            axes[k].plot(rel, raw[col], lw=0.5, color=AXIS_COLOR[col[-1]], label=col)
        axes[k].axvline(0, color="gray", ls="--", lw=0.8)
        axes[k].set_title(
            f"Event {k+1}: {r['peak_dt']:%Y-%m-%d %H:%M:%S} UTC  "
            f"(peak pp = {r['peak_pp']:.1f} m/s²,  z-score = {r['peak_rz']:.1f})"
        )
        axes[k].set_ylabel("m/s²")
        axes[k].grid(alpha=0.3)
        axes[k].legend(loc="upper right", fontsize=7)
    axes[-1].set_xlabel("seconds relative to event peak")
    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Cross-day comparison plots
# ---------------------------------------------------------------------------

def plot_anomalous_day_events(flagged):
    """For each anomalous day, find its worst transient event and plot the raw
    800 Hz waveform around it. One subplot per flagged day, sorted by anomaly score."""
    anom = flagged[flagged["anomalous"]].sort_values("date")
    n = len(anom)
    if n == 0:
        print("No anomalous days found.")
        return

    fig, axes = plt.subplots(n, 1, figsize=(14, 3.5 * n), sharex=False)
    if n == 1:
        axes = [axes]

    for ax, (_, row) in zip(axes, anom.iterrows()):
        stem = row["stem"]
        env  = A.add_transient_scores(A.load_file_envelope(stem))
        events = A.detect_transients(env, top_n=1)

        if events.empty:
            ax.text(0.5, 0.5, f"{stem}\n(no events above threshold)",
                    ha="center", va="center", transform=ax.transAxes)
            continue

        peak_unix  = float(events.iloc[0]["peak_unix"])
        peak_rz    = float(events.iloc[0]["peak_rz"])
        peak_pp    = float(events.iloc[0]["peak_pp"])
        peak_axis  = f"accel_{events.iloc[0]['axis']}"

        # Read peak_unix-1 to peak_unix+3 so the actual sample peak (which can
        # fall anywhere within the flagged second) is always in the middle of
        # a ±2s context window after re-centering.
        raw_wide = A.read_clean_window(stem, peak_unix - 1.0, peak_unix + 3.0)
        actual_peak_ts = float(
            raw_wide.loc[raw_wide[peak_axis].abs().idxmax(), "unix_timestamp"]
        )
        raw = raw_wide[
            (raw_wide["unix_timestamp"] >= actual_peak_ts - 2.0) &
            (raw_wide["unix_timestamp"] <= actual_peak_ts + 2.0)
        ]
        rel = raw["unix_timestamp"] - actual_peak_ts
        for col in ("accel_x", "accel_y", "accel_z"):
            ax.plot(rel, raw[col], lw=0.6,
                    color=AXIS_COLOR[col[-1]], label=col)

        date_str = row["stem"].replace("iov.log_", "")
        ax.set_title(
            f"{date_str}  |  worst event: peak-to-peak = {peak_pp:.1f} m/s²,"
            f"  robust z = {peak_rz:.1f}  |  active fraction = {row['active_frac']:.2f}"
        )
        ax.set_ylabel("m/s²")
        ax.axvline(0, color="gray", ls="--", lw=0.8)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=7)

    axes[-1].set_xlabel("seconds relative to event peak")
    fig.suptitle("Worst transient event from each anomalous day (raw 800 Hz)", y=1.01)
    fig.tight_layout()
    plt.show()

def plot_day_features(feat, flagged):
    """Two-panel cross-day summary: activity fraction and vibration trend.

    Panel 1 — active fraction: highlights any day that was unusually idle or active.
    Panel 2 — median vibration level: shows the long-term trend in vibration intensity.
    Anomalous days (from flag_anomalous_days) are marked in red.
    """
    fd = feat.sort_values("date").reset_index(drop=True)
    anomalous_stems = set(flagged.loc[flagged["anomalous"], "stem"])
    mark = fd["stem"].isin(anomalous_stems)

    panels = [
        ("active_frac", "active fraction\n(fraction of day with motion)"),
        ("energy_med",  "median vibration level (m/s²)"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for (col, label), axp in zip(panels, axes):
        axp.plot(fd["date"], fd[col], "-o", ms=3, color="tab:blue")
        axp.scatter(fd.loc[mark, "date"], fd.loc[mark, col],
                    color="red", zorder=5, s=50, label="flagged day")
        axp.set_ylabel(label)
        axp.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].set_title("Cross-day comparison — activity and vibration over the full record\n"
                      "(red = day flagged as anomalous; orientation stable at 16.3° throughout)")
    axes[-1].set_xlabel("date")
    fig.autofmt_xdate()
    fig.tight_layout()
    plt.show()
