import os 
from pathlib import Path
import gzip
import zlib
import csv
import math
import pandas as pd
from datetime import datetime, timezone

cols = ["accel_x", "accel_y", "accel_z", "unix_timestamp"]

# Plausible Unix-timestamp range. Real data is ~1.76e9 (2025-2026); values far
# outside this (e.g. truncated timestamps like 1761.0 -> 1970) are corrupt even
# though they parse as finite numbers.
TS_MIN = 1_735_689_600.0 # 2025-1-1 
TS_MAX = 1_798_761_600.0 # 2027-1-1


def summarize_accel_gz(
    input_path,
    output_dir,
    window_seconds=1.0,
    output_clean_file=False,
    bad_row_sample_limit=10,
):
    input_path = Path(input_path)

    total_rows = 0
    valid_rows = 0
    corrupt_rows = 0
    corrupt_bad_columns = 0
    corrupt_non_numeric = 0
    corrupt_bad_timestamp = 0

    min_ts = None
    max_ts = None
    prev_ts = None
    max_gap_seconds = 0.0

    truncated = False
    truncation_reason = None

    bad_row_samples = []

    # Per-window envelope accumulators (keyed by integer window index).
    # Each record: [n,
    #   sx, sxx, x_min, x_max,
    #   sy, syy, y_min, y_max,
    #   sz, szz, z_min, z_max]
    # min/max preserve transients; mean/std (from sums) describe the window.
    windows = {}

    file_name = Path(os.path.split(input_path)[1])
    clean_output_path = output_dir /  f"{Path(file_name).stem}_clean.gz"

    clean_file = None
    writer = None

    if output_clean_file:
        clean_file = gzip.open(clean_output_path, "wt", newline="")
        writer = csv.writer(clean_file)
        writer.writerow(cols)

    try:
        with gzip.open(input_path, "rt", newline="") as f:
            reader = csv.reader(f)

            for row_number, row in enumerate(reader, start=1):
                total_rows += 1

                # malformed row: wrong number of columns
                if len(row) != 4:
                    corrupt_rows += 1
                    corrupt_bad_columns += 1

                    if len(bad_row_samples) < bad_row_sample_limit:
                        bad_row_samples.append({
                            "row_number": row_number,
                            "reason": f"Expected 4 columns, got {len(row)}",
                            "row": row,
                        })

                    continue

                try:
                    accel_x = float(row[0])
                    accel_y = float(row[1])
                    accel_z = float(row[2])
                    unix_timestamp = float(row[3])

                    values = [accel_x, accel_y, accel_z, unix_timestamp]

                    # reject NaN, inf, -inf
                    if not all(math.isfinite(v) for v in values):
                        raise ValueError("Non-finite numeric value")

                except Exception as e:
                    corrupt_rows += 1
                    corrupt_non_numeric += 1

                    if len(bad_row_samples) < bad_row_sample_limit:
                        bad_row_samples.append({
                            "row_number": row_number,
                            "reason": str(e),
                            "row": row,
                        })

                    continue

                # timestamp sanity: 4 finite numbers, but an implausible (e.g. truncated)
                # timestamp would poison min/max/span -> treat as its own corrupt class
                if not (TS_MIN <= unix_timestamp <= TS_MAX):
                    corrupt_rows += 1
                    corrupt_bad_timestamp += 1

                    if len(bad_row_samples) < bad_row_sample_limit:
                        bad_row_samples.append({
                            "row_number": row_number,
                            "reason": f"Implausible timestamp: {unix_timestamp}",
                            "row": row,
                        })

                    continue

                valid_rows += 1

                # track the largest gap between consecutive samples (dropout detector)
                if prev_ts is not None:
                    gap = unix_timestamp - prev_ts
                    if gap > max_gap_seconds:
                        max_gap_seconds = gap
                prev_ts = unix_timestamp

                if min_ts is None or unix_timestamp < min_ts:
                    min_ts = unix_timestamp

                if max_ts is None or unix_timestamp > max_ts:
                    max_ts = unix_timestamp

                # accumulate into the time-aligned envelope window
                w = int(unix_timestamp // window_seconds)
                rec = windows.get(w)
                if rec is None:
                    windows[w] = [
                        1,
                        accel_x, accel_x * accel_x, accel_x, accel_x,
                        accel_y, accel_y * accel_y, accel_y, accel_y,
                        accel_z, accel_z * accel_z, accel_z, accel_z,
                    ]
                else:
                    rec[0] += 1
                    rec[1] += accel_x
                    rec[2] += accel_x * accel_x
                    if accel_x < rec[3]:
                        rec[3] = accel_x
                    if accel_x > rec[4]:
                        rec[4] = accel_x
                    rec[5] += accel_y
                    rec[6] += accel_y * accel_y
                    if accel_y < rec[7]:
                        rec[7] = accel_y
                    if accel_y > rec[8]:
                        rec[8] = accel_y
                    rec[9] += accel_z
                    rec[10] += accel_z * accel_z
                    if accel_z < rec[11]:
                        rec[11] = accel_z
                    if accel_z > rec[12]:
                        rec[12] = accel_z

                if writer is not None:
                    writer.writerow(values)

    except (EOFError, gzip.BadGzipFile, zlib.error) as e:
        # Truncated/corrupt gzip: keep every row decoded before the cutoff and flag it.
        truncated = True
        truncation_reason = str(e)
    finally:
        if clean_file is not None:
            clean_file.close()

    # Build the per-window envelope and persist it (small, transient-preserving).
    def _mean_std(s, ss, n):
        mean = s / n
        var = ss / n - mean * mean
        return mean, (math.sqrt(var) if var > 0 else 0.0)

    env_rows = []
    for w in sorted(windows):
        (n, sx, sxx, x_min, x_max,
         sy, syy, y_min, y_max,
         sz, szz, z_min, z_max) = windows[w]
        x_mean, x_std = _mean_std(sx, sxx, n)
        y_mean, y_std = _mean_std(sy, syy, n)
        z_mean, z_std = _mean_std(sz, szz, n)
        env_rows.append({
            "window_start_unix": w * window_seconds,
            "n": n,
            "x_min": x_min, "x_max": x_max, "x_mean": x_mean, "x_std": x_std,
            "y_min": y_min, "y_max": y_max, "y_mean": y_mean, "y_std": y_std,
            "z_min": z_min, "z_max": z_max, "z_mean": z_mean, "z_std": z_std,
        })

    envelope_df = pd.DataFrame(env_rows)
    envelope_path = output_dir / f"{Path(file_name).stem}_env.parquet"
    envelope_df.to_parquet(envelope_path, index=False)

    if valid_rows >= 2 and min_ts is not None and max_ts is not None:
        time_span_seconds = max_ts - min_ts
        effective_sampling_rate_hz = (
            (valid_rows - 1) / time_span_seconds
            if time_span_seconds > 0
            else None
        )
    else:
        time_span_seconds = None
        effective_sampling_rate_hz = None

    summary = {
        "dataset": input_path.name,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "corrupt_rows": corrupt_rows,
        "corrupt_bad_columns": corrupt_bad_columns,
        "corrupt_non_numeric": corrupt_non_numeric,
        "corrupt_bad_timestamp": corrupt_bad_timestamp,
        "corrupt_percent": (
            100 * corrupt_rows / total_rows
            if total_rows > 0
            else None
        ),
        "start_time_unix": min_ts,
        "end_time_unix": max_ts,
        "start_time_utc": (
            datetime.fromtimestamp(min_ts, tz=timezone.utc).isoformat()
            if min_ts is not None
            else None
        ),
        "end_time_utc": (
            datetime.fromtimestamp(max_ts, tz=timezone.utc).isoformat()
            if max_ts is not None
            else None
        ),
        "time_span_seconds": time_span_seconds,
        "effective_sampling_rate_hz": effective_sampling_rate_hz,
        "expected_sampling_rate_hz": 800,
        "max_gap_seconds": max_gap_seconds,
        "window_seconds": window_seconds,
        "envelope_path": str(envelope_path),
        "envelope_windows": len(env_rows),
        "truncated": truncated,
        "truncation_reason": truncation_reason,
        "clean_output_path": str(clean_output_path) if output_clean_file else None,
        "bad_row_samples": bad_row_samples,
    }

    return summary
