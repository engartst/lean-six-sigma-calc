from scipy.stats import shapiro
import numpy as np
import matplotlib.pyplot as plt
import argparse
import csv
import bisect
from pathlib import Path

# ===============================
# Configuration
# ===============================

SHEWHART_FILE = "lookup_tables/shewhart.csv"
ZTABLE_FILE = "lookup_tables/zTable.csv"

# ===============================
# CLI
# ===============================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Lean Six Sigma Analysis Tool"
    )

    parser.add_argument("--csv", required=True, help="Input dataset")
    parser.add_argument("--usl", type=float, required=True)
    parser.add_argument("--lsl", type=float, required=True)
    parser.add_argument("--output", default="sixsigma_output")

    return parser.parse_args()


# ===============================
# Data Loading
# ===============================

def load_shewhart_constants(path=SHEWHART_FILE):

    constants = {}

    with open(path, newline="") as csvfile:
        reader = csv.DictReader(csvfile)

        if reader.fieldnames:
            reader.fieldnames = [f.lstrip('\ufeff').strip() for f in reader.fieldnames]

        for row in reader:
            row = {k.strip(): v for k, v in row.items()}

            n = int(row["n"])

            constants[n] = {
                "A2": float(row["A2"]),
                "d2": float(row["d2"]),
                "D3": float(row["D3"]),
                "D4": float(row["D4"])
            }

    return constants


def load_ztable(path=ZTABLE_FILE):

    z_values = []
    tail_props = []

    with open(path, newline="") as csvfile:

        reader = csv.DictReader(csvfile)

        if reader.fieldnames:
            reader.fieldnames = [f.lstrip('\ufeff').strip() for f in reader.fieldnames]

        for row in reader:
            row = {k.strip(): v for k, v in row.items()}

            z_values.append(float(row["Z Value"]))
            tail_props.append(float(row["Tail Proportion"]))

    return z_values, tail_props


# ===============================
# Utilities
# ===============================

def lookup_tail_proportion(z, z_values, tail_props):

    if z <= z_values[0]:
        return tail_props[0]

    if z >= z_values[-1]:
        return tail_props[-1]

    idx = bisect.bisect_left(z_values, z)

    if z_values[idx] == z:
        return tail_props[idx]

    z0, z1 = z_values[idx - 1], z_values[idx]
    p0, p1 = tail_props[idx - 1], tail_props[idx]

    return p0 + (p1 - p0) * (z - z0) / (z1 - z0)


# ===============================
# CSV Reader
# ===============================

def read_csv_data(path):

    data = []
    detected_n = None

    with open(path, newline="") as csvfile:

        reader = csv.reader(csvfile)

        for row in reader:

            if not row or not any(c.strip() for c in row):
                continue

            try:
                values = [float(x) for x in row if x.strip()]
            except ValueError:
                continue

            if detected_n is None:
                detected_n = len(values)

            if len(values) != detected_n:
                raise ValueError("Subgroup sizes inconsistent")

            data.append(values)

    return data, detected_n


# ===============================
# Outlier Detection
# ===============================

def detect_and_remove_outliers(data, outlier_log_path=None):

    values = [x for subgroup in data for x in subgroup]

    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    cleaned = []
    logs = []

    for i, subgroup in enumerate(data):

        new_sub = []

        for j, val in enumerate(subgroup):

            if val < lower or val > upper:
                logs.append(
                    f"Removed {val} at subgroup {i+1}, position {j+1}"
                )
            else:
                new_sub.append(val)

        if new_sub:
            cleaned.append(new_sub)

    if logs and outlier_log_path is not None:
        outlier_log_path = Path(outlier_log_path)
        outlier_log_path.write_text("\n".join(logs))

    return cleaned


# ===============================
# Metrics
# ===============================

def calculate_metrics(data, usl, lsl):

    n = len(data[0])

    means = [np.mean(s) for s in data]
    ranges = [max(s) - min(s) for s in data]

    grand_avg = np.mean(means)
    avg_range = np.mean(ranges)

    constants = load_shewhart_constants()

    A2 = constants[n]["A2"]
    d2 = constants[n]["d2"]
    D3 = constants[n]["D3"]
    D4 = constants[n]["D4"]

    lcl_xbar = grand_avg - A2 * avg_range
    ucl_xbar = grand_avg + A2 * avg_range

    lcl_r = D3 * avg_range
    ucl_r = D4 * avg_range

    sigma = avg_range / d2

    zu = abs(usl - grand_avg) / sigma
    zl = abs(lsl - grand_avg) / sigma

    sigma_level = min(zu, zl)

    z_vals, tails = load_ztable()

    upper_tail = lookup_tail_proportion(zu, z_vals, tails)
    lower_tail = lookup_tail_proportion(zl, z_vals, tails)

    pnc = upper_tail + lower_tail

    return {
        "grand_avg": grand_avg,
        "avg_range": avg_range,
        "ucl_xbar": ucl_xbar,
        "lcl_xbar": lcl_xbar,
        "ucl_r": ucl_r,
        "lcl_r": lcl_r,
        "sigma": sigma,
        "cp": (usl - lsl) / (6 * sigma),
        "cpk": sigma_level / 3,
        "dpmo": pnc * 1_000_000
    }


# ===============================
# Control Charts
# ===============================

def plot_control_charts(data, metrics, output_dir):
    means = [np.mean(s) for s in data]
    ranges = [max(s) - min(s) for s in data]

    # X-bar chart
    fig, ax = plt.subplots()
    ax.plot(means, marker="o")
    ax.axhline(metrics["ucl_xbar"])
    ax.axhline(metrics["lcl_xbar"])
    ax.axhline(metrics["grand_avg"])
    ax.set_title("X-bar Control Chart")
    fig.savefig(Path(output_dir) / "xbar_chart.png")
    plt.close(fig)

    # R chart
    fig, ax = plt.subplots()
    ax.plot(ranges, marker="o")
    ax.axhline(metrics["ucl_r"])
    ax.axhline(metrics["lcl_r"])
    ax.axhline(metrics["avg_range"])
    ax.set_title("R Control Chart")
    fig.savefig(Path(output_dir) / "r_chart.png")
    plt.close(fig)

def plot_histogram_and_boxplot(data, output_dir, prefix="sixsigma"):
    values = [x for subgroup in data for x in subgroup]

    # Histogram
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(values, bins="auto", color="#4575b4", edgecolor="black", alpha=0.85)
    ax.set_title("Distribution of Measurement Values", pad=10)
    ax.set_xlabel("Measurement Value", labelpad=6)
    ax.set_ylabel("Count", labelpad=6)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.3, alpha=0.7)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    fig.tight_layout()
    fig.savefig(str(Path(output_dir) / f"{prefix}_histogram.png"), dpi=300)
    plt.close(fig)

    # Boxplot
    fig2, ax2 = plt.subplots(figsize=(5, 2.5))
    box = ax2.boxplot(
        values,
        vert=False,
        patch_artist=True,
        boxprops=dict(facecolor="#91bfdb", color="black", linewidth=1.2),
        medianprops=dict(color="#d73027", linewidth=1.5),
        whiskerprops=dict(color="black", linewidth=1.2),
        capprops=dict(color="black", linewidth=1.2),
        flierprops=dict(marker="o", markerfacecolor="#fc8d59", markersize=4, linestyle="none", markeredgecolor="black")
    )
    ax2.set_title("Measurement Value Spread (Boxplot)", pad=10)
    ax2.set_xlabel("Measurement Value", labelpad=6)
    ax2.set_yticks([])
    ax2.grid(True, axis="x", linestyle="--", linewidth=0.3, alpha=0.7)
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)
    fig2.tight_layout()
    fig2.savefig(str(Path(output_dir) / f"{prefix}_boxplot.png"), dpi=300)
    plt.close(fig2)

# ===============================
# Main
# ===============================

def main():

    args = parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    data, _ = read_csv_data(args.csv)

    OUTLIER_LOG = output_dir / "sixsigma_outlier_log.txt"
    NORMALITY_LOG = output_dir / "sixsigma_normality_log.txt"

    cleaned = detect_and_remove_outliers(data, OUTLIER_LOG)

    values = [x for s in cleaned for x in s]

    if len(values) >= 3:
        stat, p = shapiro(values)
        Path(NORMALITY_LOG).write_text(f"W={stat}, p={p}")

    metrics = calculate_metrics(cleaned, args.usl, args.lsl)


    plot_control_charts(cleaned, metrics, output_dir)
    plot_histogram_and_boxplot(cleaned, output_dir, prefix="sixsigma")

    print("\n===== Six Sigma Results =====")
    for k, v in metrics.items():
        print(f"{k:20} : {v:.4f}")
    print("=============================\n")
    print("Six Sigma analysis complete.")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()