"""Generate all figures for the write-up and save them to figures/.

Run with:  uv run python generate_figures.py
The script uses the non-interactive Agg backend so no GUI window appears.
Expect ~2-4 minutes total (PSD and event waveforms require reading 800 Hz data).
"""
import matplotlib
matplotlib.use("Agg")  # must be set before importing pyplot

from pathlib import Path
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Redirect plt.show() to save figures to disk with descriptive names
# ---------------------------------------------------------------------------
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

# names assigned in call order — must match the order the plot functions fire
_NAMES = [
    "fig01_time_domain",
    "fig02_psd",
    "fig03_spectrogram",
    "fig04_magnitude",
    "fig05_stationary",
    "fig06_orientation",
    "fig07_trends",
    "fig08_transient_severity",
    "fig09_event_waveforms",
    "fig10_cross_day",
]
_counter = [0]

def _savefig(*args, **kwargs):
    name = _NAMES[_counter[0]] if _counter[0] < len(_NAMES) else f"fig{_counter[0]+1:02d}_extra"
    path = FIGURES_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  saved {path}")
    _counter[0] += 1

plt.show = _savefig

# ---------------------------------------------------------------------------
# Import analysis / plot modules after patching plt.show
# ---------------------------------------------------------------------------
import analysis as A
import plots as P

STEM = "iov.log_2025_11_04"
print(f"Loading envelope for {STEM}...")
env = A.add_magnitude(A.load_file_envelope(STEM))
print(f"  {len(env):,} one-second windows")

# ---------------------------------------------------------------------------
# Part 2 — exploratory analysis
# ---------------------------------------------------------------------------
print("\nPart 2 plots:")

print("  [1/7] time domain...")
P.plot_time_domain(env, stem=STEM)                  # -> fig01_time_domain.png

print("  [2/7] PSD + spectrogram (reads 800 Hz data, ~30 s)...")
P.plot_frequency_domain(STEM, env)                  # -> fig02_psd.png, fig03_spectrogram.png

print("  [3/7] magnitude...")
P.plot_magnitude(env)                               # -> fig04_magnitude.png

print("  [4/7] stationary detection...")
P.detect_stationary(env)                            # -> fig05_stationary.png

print("  [5/7] orientation...")
P.estimate_orientation(env)                         # -> fig06_orientation.png

print("  [6/7] within-day trends...")
P.plot_trends(env)                                  # -> fig07_trends.png

# ---------------------------------------------------------------------------
# Part 3 — anomaly detection
# ---------------------------------------------------------------------------
print("\nPart 3 plots:")

print("  [7/7] transient severity...")
env_scored = A.add_transient_scores(env)
events = A.detect_transients(env_scored)
P.plot_transient_severity(env_scored, events)       # -> fig08_transient_severity.png

print("  [8/8] event waveforms (reads 800 Hz data for 4 events, ~60 s)...")
chars, wins = A.characterize_events(STEM, events.head(4))
P.plot_event_waveforms(events.head(4), wins, top_n=4)  # -> fig09_event_waveforms.png

# ---------------------------------------------------------------------------
# Cross-day comparison
# ---------------------------------------------------------------------------
print("\nCross-day plot:")
print("  [9/9] per-day features (all 45 envelopes, ~5 s)...")
feat = A.per_day_features()
flagged = A.flag_anomalous_days(feat)
P.plot_day_features(feat, flagged)                  # -> fig10_cross_day.png

print(f"\nDone. {_counter[0]} figures saved to {FIGURES_DIR}/")
