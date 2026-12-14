"""Generate all custom CIE26 educational figures and infographics with Inter typography."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from scipy.signal import find_peaks

# Canonical Palette #1 + dark neutral
TEAL = "#236B77"
TERRA = "#B66B53"
RUST = "#844438"
SLATE = "#568A98"
OLIVE = "#9BA13B"
GREEN = "#319E79"
DARK = "#23211E"
LIGHT_BG = "#F6F8F8"
WARM_BG = "#FBF5F3"
BORDER = "#CBD4D6"


def configure_inter_style() -> None:
    """Apply canonical Inter font defaults and clean axis styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            "axes.edgecolor": "#7A868A",
            "axes.linewidth": 0.9,
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    """Save dual 300 DPI PNG and vector PDF, then close figure."""
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_course_big_picture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def draw_card(x: float, y: float, w: float, h: float, title: str, subtitle: str, bullets: list[str], color: str) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.16",
            facecolor="#FFFFFF",
            edgecolor=color,
            linewidth=2.0,
        )
        ax.add_patch(box)
        hdr = FancyBboxPatch(
            (x, y + h - 0.82),
            w,
            0.82,
            boxstyle="round,pad=0.05,rounding_size=0.16",
            facecolor=color,
            edgecolor=color,
            linewidth=1.0,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.27, title, ha="center", va="center", fontsize=11.0, fontweight="bold", color="white")
        ax.text(x + w / 2, y + h - 0.60, subtitle, ha="center", va="center", fontsize=8.4, color="#EEF4F5", style="italic")
        y_cursor = y + h - 1.06
        for b in bullets:
            ax.text(x + 0.14, y_cursor, f"• {b}", ha="left", va="top", fontsize=8.2, color=DARK, linespacing=1.24)
            y_cursor -= 0.44 if "\n" not in b else 0.62

    draw_card(
        0.22,
        0.25,
        3.28,
        3.60,
        "1. Sensors & Data Cleanup",
        "Lecture AI I  +  Exercise 1 (IMU)",
        [
            "How physical sensors measure\n  motion, heat, sound & bending",
            "Cleaning messy signals:\n  interpolation, filtering, scaling",
            "Golden Rule: Zero Data Leakage\n  (split by run, scale train only)",
            "Feature engineering & PCA",
        ],
        TEAL,
    )
    draw_card(
        4.11,
        0.25,
        3.28,
        3.60,
        "2. ML & Neural Networks",
        "Lecture AI II  +  Exercise 2 (Houses)",
        [
            "Supervised learning: Classification\n  (Yes/No) vs. Regression (numbers)",
            "Classical ML: Trees, Random Forest,\n  SVM/SVR, Logistic & Ridge",
            "Neural Networks (MLP): layers,\n  ReLU, loss, backpropagation",
            "Underfitting → Overfitting,\n  Recall vs. Precision, ROC-AUC",
        ],
        SLATE,
    )
    draw_card(
        8.00,
        0.25,
        3.28,
        3.60,
        "3. Project A: Power Poles",
        "Structural Health Monitoring (SHM)",
        [
            "8 FEM simulations of steel towers\n  (2 heights, 2 loads, 2 states)",
            "Task 1: Detect damage (99.5% Acc,\n  100% Recall, 0 missed breaks!)",
            "Task 2: Prove why localization is\n  impossible with only 2 sensors",
            "Task 3: Predict top movement\n  (Ridge wins: 0.61 mm error)",
        ],
        TERRA,
    )
    for x0, x1 in [(3.58, 4.03), (7.47, 7.92)]:
        ax.add_patch(
            FancyArrowPatch(
                (x0, 2.05),
                (x1, 2.05),
                arrowstyle="-|>,head_length=8,head_width=5",
                linewidth=2.2,
                color=DARK,
            )
        )
    ax.text(5.75, 4.18, "How Everything in CIE26 Fits Together", ha="center", va="center", fontsize=13.2, fontweight="bold", color=DARK)
    plt.tight_layout(pad=0.2)
    save_fig(fig, out_dir, "course_big_picture")


def build_ex1_figures(out_dir: Path) -> None:
    # 1. Missing values
    t = np.linspace(0, 2.0, 41)
    sig = 1.0 + 0.85 * np.sin(2 * np.pi * 1.15 * t) + 0.18 * np.cos(4 * np.pi * 1.15 * t)
    gap_idx = np.arange(15, 20)

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.2), sharey=True)
    titles = [
        "Wrong: Delete Missing Rows",
        "Wrong: Fill With Column Mean",
        "Right: Local Linear Interpolation",
    ]
    for idx, (ax, title) in enumerate(zip(axes, titles)):
        ax.plot(t, sig, color="#BCC6C9", linestyle="--", linewidth=1.3, label="True motion")
        valid_mask = np.ones(len(t), dtype=bool)
        valid_mask[gap_idx] = False
        ax.axvspan(t[gap_idx[0]] - 0.02, t[gap_idx[-1]] + 0.02, color="#FBEAE5", alpha=0.75)

        if idx == 0:
            t_del = np.arange(valid_mask.sum()) * (t[1] - t[0])
            ax.plot(t_del, sig[valid_mask], color=RUST, linewidth=2.0, marker="o", markersize=3.2, label="Deleted-row signal")
            ax.annotate(
                "Broken clock!\nSignal shifts left",
                xy=(1.25, sig[30]),
                xytext=(1.02, 2.15),
                arrowprops=dict(arrowstyle="->", color=RUST, lw=1.4),
                fontsize=8.0,
                fontweight="bold",
                color=RUST,
            )
        elif idx == 1:
            sig_mean = sig.copy()
            sig_mean[gap_idx] = np.mean(sig[valid_mask])
            ax.plot(t, sig_mean, color=TERRA, linewidth=2.0, marker="o", markersize=3.2, label="Mean-filled signal")
            ax.scatter(t[gap_idx], sig_mean[gap_idx], color=RUST, s=28, zorder=5)
            ax.annotate(
                "Unphysical cliff!",
                xy=(t[17], sig_mean[17]),
                xytext=(0.95, 2.15),
                arrowprops=dict(arrowstyle="->", color=RUST, lw=1.4),
                fontsize=8.0,
                fontweight="bold",
                color=RUST,
            )
        else:
            sig_interp = sig.copy()
            sig_interp[gap_idx] = np.interp(t[gap_idx], t[valid_mask], sig[valid_mask])
            ax.plot(t, sig_interp, color=TEAL, linewidth=2.1, marker="o", markersize=3.2, label="Interpolated signal")
            ax.scatter(t[gap_idx], sig_interp[gap_idx], color=GREEN, s=34, zorder=5, edgecolor=DARK, linewidth=0.6)
            ax.annotate(
                "Smooth & keeps\nuniform time step",
                xy=(t[17], sig_interp[17]),
                xytext=(0.90, 2.12),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4),
                fontsize=8.0,
                fontweight="bold",
                color=TEAL,
            )

        ax.set_title(title, fontsize=9.6, fontweight="bold", color=DARK, pad=7)
        ax.set_xlabel("Time [s]", fontsize=8.6)
        ax.set_ylim(-0.25, 2.65)
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Acceleration [m/s²]", fontsize=8.6)
    plt.tight_layout(pad=0.7)
    save_fig(fig, out_dir, "ex1_missing_values")

    # 2. Feature scaling comparison
    rng = np.random.default_rng(42)
    n_pts = 80
    t_s = np.linspace(0, 4, n_pts)
    ax_raw = 0.6 * np.sin(2 * np.pi * t_s) + rng.normal(0, 0.12, n_pts)
    az_raw = 9.81 + 0.9 * np.sin(2 * np.pi * t_s + 0.5) + rng.normal(0, 0.12, n_pts)
    az_raw_spike = az_raw.copy()
    az_raw_spike[38] = 26.0

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.2))

    ax = axes[0]
    ax.plot(t_s, az_raw_spike, color=TERRA, linewidth=1.8, label="Vertical az (~9.81 + spike)")
    ax.plot(t_s, ax_raw, color=TEAL, linewidth=1.8, label="Horizontal ax (~0)")
    ax.set_title("1. Raw Channels + 1 Glitch Spike", fontsize=9.5, fontweight="bold", color=DARK, pad=7)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.set_ylabel("Value [m/s²]", fontsize=8.5)
    ax.set_ylim(-3, 29)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper right", framealpha=0.92)

    ax = axes[1]
    az_mm = (az_raw_spike - az_raw_spike.min()) / (az_raw_spike.max() - az_raw_spike.min())
    ax_mm = (ax_raw - ax_raw.min()) / (ax_raw.max() - ax_raw.min())
    ax.plot(t_s, az_mm, color=TERRA, linewidth=1.8, label="az (Min-Max)")
    ax.plot(t_s, ax_mm, color=TEAL, linewidth=1.8, label="ax (Min-Max)")
    ax.annotate(
        "Normal az squished\ninto narrow band!",
        xy=(2.9, 0.12),
        xytext=(1.55, 0.72),
        arrowprops=dict(arrowstyle="->", color=RUST, lw=1.4),
        fontsize=7.9,
        fontweight="bold",
        color=RUST,
    )
    ax.set_title("2. Min-Max Scaling [0, 1]", fontsize=9.5, fontweight="bold", color=DARK, pad=7)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.set_ylabel("Scaled Value", fontsize=8.5)
    ax.set_ylim(-0.08, 1.12)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper left", framealpha=0.92)

    ax = axes[2]
    az_z = (az_raw_spike - az_raw_spike.mean()) / az_raw_spike.std()
    ax_z = (ax_raw - ax_raw.mean()) / ax_raw.std()
    ax.plot(t_s, az_z, color=TERRA, linewidth=1.8, label="az (z-score)")
    ax.plot(t_s, ax_z, color=TEAL, linewidth=1.8, label="ax (z-score)")
    ax.axhline(0, color=DARK, linestyle="--", linewidth=0.9, alpha=0.7)
    ax.annotate(
        "Both centered at 0\n& gravity removed",
        xy=(3.0, 0.0),
        xytext=(1.70, 4.5),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4),
        fontsize=7.9,
        fontweight="bold",
        color=TEAL,
    )
    ax.set_title("3. Standardization (z-score)", fontsize=9.5, fontweight="bold", color=DARK, pad=7)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.set_ylabel("Standard Deviations (z)", fontsize=8.5)
    ax.set_ylim(-3.2, 9.2)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper left", framealpha=0.92)

    plt.tight_layout(pad=0.7)
    save_fig(fig, out_dir, "ex1_scaling_comparison")

    # 3. Digital filtering & adaptive peak detection
    rng = np.random.default_rng(42)
    t_f = np.linspace(0, 3.0, 301)
    gait_clean = 1.6 * np.sin(2 * np.pi * 1.5 * t_f)
    noise_hi = 0.45 * np.sin(2 * np.pi * 16 * t_f) + rng.normal(0, 0.22, len(t_f))
    raw_mag = 9.81 + 0.55 * t_f + gait_clean + noise_hi
    env = np.abs(gait_clean)
    med = np.median(env)
    mad = np.median(np.abs(env - med))
    thresh = med + 0.55 * mad
    peak_idx, _ = find_peaks(env, height=thresh, distance=15)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.3))
    ax = axes[0]
    ax.plot(t_f, raw_mag, color=SLATE, linewidth=1.1, alpha=0.85, label="Raw magnitude: drift + high-freq noise")
    ax.plot(t_f, 9.81 + gait_clean, color=TEAL, linewidth=2.2, label="Clean walking rhythm: 0.5–6 Hz")
    ax.set_title("A. Band-Pass Filtering Removes Drift & Jitter", fontsize=9.7, fontweight="bold", color=DARK, pad=7)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.set_ylabel("Acceleration Magnitude [m/s²]", fontsize=8.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.93)

    ax = axes[1]
    ax.plot(t_f, env, color=TEAL, linewidth=2.0, label="Rectified envelope |a_filtered|")
    ax.axhline(thresh, color=RUST, linestyle="--", linewidth=1.6, label="Adaptive threshold: median + k·MAD")
    ax.scatter(
        t_f[peak_idx],
        env[peak_idx],
        color=TERRA,
        s=60,
        zorder=5,
        edgecolor=DARK,
        linewidth=0.8,
        label="Detected heel-strike steps",
    )
    ax.set_title("B. Envelope & Adaptive Heel-Strike Detection", fontsize=9.7, fontweight="bold", color=DARK, pad=7)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.set_ylabel("Filtered Envelope [m/s²]", fontsize=8.5)
    ax.set_ylim(-0.1, 2.38)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.93)

    plt.tight_layout(pad=0.8)
    save_fig(fig, out_dir, "ex1_filtering_and_peaks")


def build_ml_infographics(out_dir: Path) -> None:
    # 4. Data leakage infographic
    fig, ax = plt.subplots(figsize=(11.5, 4.75))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.82)
    ax.axis("off")

    ax.add_patch(
        FancyBboxPatch(
            (0.2, 2.40),
            11.1,
            1.85,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor="#FDF4F2",
            edgecolor=RUST,
            linewidth=1.8,
        )
    )
    ax.text(0.45, 3.98, "WRONG: Random Row Shuffling + Scaling Before Splitting", fontsize=10.0, fontweight="bold", color=RUST, va="center")
    dot_xs = np.linspace(0.7, 6.2, 22)
    dot_ys = 3.25 + 0.24 * np.sin(np.linspace(0, 2.8 * np.pi, 22))
    ax.plot(dot_xs, dot_ys, color="#A8B0B2", linewidth=1.3, zorder=1)
    for i, (dx, dy) in enumerate(zip(dot_xs, dot_ys)):
        col = TEAL if i % 3 != 1 else TERRA
        ax.scatter(dx, dy, color=col, s=52, zorder=3, edgecolor=DARK, linewidth=0.6)
    ax.text(3.45, 2.66, "Adjacent timesteps mixed into Train (teal) & Test (terracotta) → model cheats!", ha="center", fontsize=8.0, color=DARK)
    ax.add_patch(
        FancyBboxPatch(
            (6.85, 2.88),
            4.15,
            0.78,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor="white",
            edgecolor=RUST,
            linewidth=1.4,
            linestyle="--",
        )
    )
    ax.text(8.92, 3.38, "Scaler fitted on ALL data: Train + Val + Test", ha="center", va="center", fontsize=8.0, fontweight="bold", color=RUST)
    ax.text(8.92, 3.06, "Test mean & std leak into Training!", ha="center", va="center", fontsize=7.9, color=DARK)

    ax.add_patch(
        FancyBboxPatch(
            (0.2, 0.20),
            11.1,
            1.92,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor="#F2F8F8",
            edgecolor=TEAL,
            linewidth=1.8,
        )
    )
    ax.text(0.45, 1.86, "RIGHT: Whole-Run Grouped Partitioning + Train-Only Standardization", fontsize=10.0, fontweight="bold", color=TEAL, va="center")
    blocks = [
        (0.55, 0.50, 2.55, 0.96, "TRAINING SET\n4 Whole Runs, 400 steps\nTextbook & Homework", TEAL, "white"),
        (3.45, 0.50, 1.75, 0.96, "VALIDATION\n2 Runs, 200 steps\nPractice Exam", SLATE, "white"),
        (5.55, 0.50, 1.75, 0.96, "TEST SET\n2 Runs, 200 steps\nLocked Final", TERRA, "white"),
    ]
    for bx, by, bw, bh, btxt, bcol, tcol in blocks:
        ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor=bcol, edgecolor=DARK, linewidth=1.0))
        ax.text(bx + bw / 2, by + bh / 2, btxt, ha="center", va="center", fontsize=7.8, fontweight="bold", color=tcol, linespacing=1.22)

    ax.add_patch(
        FancyBboxPatch(
            (7.65, 0.50),
            3.40,
            0.96,
            boxstyle="round,pad=0.03,rounding_size=0.10",
            facecolor="white",
            edgecolor=TEAL,
            linewidth=1.5,
        )
    )
    ax.text(9.35, 1.16, "Fit StandardScaler on TRAIN ONLY", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL)
    ax.text(9.35, 0.76, "Reuse exact Train μ and σ\nto transform Val & Test", ha="center", va="center", fontsize=7.7, color=DARK, linespacing=1.2)
    ax.text(5.75, 4.58, "How Data Leakage Happens & How Project A Prevents It", ha="center", va="center", fontsize=11.4, fontweight="bold", color=DARK)
    plt.tight_layout(pad=0.15)
    save_fig(fig, out_dir, "data_leakage_infographic")

    # 5. Classification vs Regression
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6))
    ax = axes[0]
    r_c = np.random.default_rng(12)
    c0_x = r_c.normal(0.30, 0.14, 24)
    c0_y = r_c.normal(0.68, 0.14, 24)
    c1_x = r_c.normal(0.72, 0.14, 24)
    c1_y = r_c.normal(0.32, 0.14, 24)
    xx = np.linspace(0, 1, 100)
    ax.fill_between(xx, xx, 1.05, color=TEAL, alpha=0.10)
    ax.fill_between(xx, -0.05, xx, color=TERRA, alpha=0.10)
    ax.plot(xx, xx, color=DARK, linestyle="--", linewidth=1.9, label="Decision Boundary")
    ax.scatter(c0_x, c0_y, color=TEAL, s=46, marker="o", edgecolor=DARK, linewidth=0.6, label="Class 0: Healthy Tower")
    ax.scatter(c1_x, c1_y, color=TERRA, s=54, marker="^", edgecolor=DARK, linewidth=0.6, label="Class 1: Damaged Tower")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("A. Classification: Predict a Category (0 or 1)", fontsize=10.0, fontweight="bold", color=DARK, pad=8)
    ax.set_xlabel("Feature 1 (e.g., Out-of-Plane Twist)", fontsize=8.6)
    ax.set_ylabel("Feature 2 (e.g., Compliance Ratio)", fontsize=8.6)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=7.7, loc="lower left", framealpha=0.94)

    ax = axes[1]
    r_r = np.random.default_rng(21)
    xr = np.linspace(0.5, 9.5, 28)
    yr = 1.28 * xr + 0.4 + r_r.normal(0, 0.55, len(xr))
    x_line = np.linspace(0, 10, 100)
    y_line = 1.28 * x_line + 0.4
    ax.scatter(xr, yr, color=SLATE, s=42, edgecolor=DARK, linewidth=0.6, label="Observed Data Points")
    ax.plot(x_line, y_line, color=TERRA, linewidth=2.4, label="Learned Continuous Prediction")
    ax.plot([xr[16], xr[16]], [yr[16], 1.28 * xr[16] + 0.4], color=RUST, linestyle=":", linewidth=1.8)
    ax.annotate(
        "Prediction error\n(minimized by MSE)",
        xy=(xr[16], (yr[16] + 1.28 * xr[16] + 0.4) / 2),
        xytext=(6.0, 4.2),
        arrowprops=dict(arrowstyle="->", color=RUST, lw=1.4),
        fontsize=7.9,
        fontweight="bold",
        color=RUST,
    )
    ax.set_title("B. Regression: Predict a Continuous Number", fontsize=10.0, fontweight="bold", color=DARK, pad=8)
    ax.set_xlabel("Input Sensor Value (e.g., Cross-Arm Bend [cm])", fontsize=8.6)
    ax.set_ylabel("Continuous Output (e.g., Top Bend [cm])", fontsize=8.6)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=7.7, loc="upper left", framealpha=0.94)

    plt.tight_layout(pad=0.9)
    save_fig(fig, out_dir, "classification_vs_regression")

    # 6. Six models infographic
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.2))

    def node(ax_obj: plt.Axes, x: float, y: float, w: float, h: float, txt: str, fc: str, tc: str = "white") -> None:
        b = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.25", facecolor=fc, edgecolor=DARK, lw=1.1)
        ax_obj.add_patch(b)
        ax_obj.text(x, y, txt, ha="center", va="center", fontsize=7.8, fontweight="bold", color=tc)

    ax = axes[0, 0]
    r6 = np.random.default_rng(5)
    x6 = np.linspace(0.5, 4.5, 18)
    y6 = 1.5 * x6 + 0.5 + r6.normal(0, 0.5, len(x6))
    ax.scatter(x6, y6, color=SLATE, s=34, edgecolor=DARK, lw=0.5)
    ax.plot([0, 5], [0.5, 8.0], color=TEAL, lw=2.5, label="Best straight line")
    ax.plot([0, 5], [1.4, 7.1], color=TERRA, lw=1.6, ls="--", label="High α, flatter")
    ax.set_title("1. Linear / Ridge Regression", fontsize=10.0, fontweight="bold", color=TEAL, pad=6)
    ax.text(
        0.96,
        0.05,
        "Knob: α penalizes steep weights\nBest for linear Hooke's law",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor=BORDER),
    )
    ax.set_xlim(0, 5)
    ax.set_ylim(-0.4, 9.2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=7.1, loc="upper left", framealpha=0.92)

    ax = axes[0, 1]
    z = np.linspace(-6, 6, 200)
    sig_z = 1.0 / (1.0 + np.exp(-z))
    ax.plot(z, sig_z, color=TEAL, lw=2.6, label="Sigmoid S-curve")
    ax.axhline(0.5, color=DARK, ls="--", lw=1.2, label="Threshold τ = 0.5")
    ax.scatter([-4.5, -3.2, -2.1, -1.3], [0.02] * 4, color=SLATE, s=36, edgecolor=DARK, lw=0.5)
    ax.scatter([1.4, 2.3, 3.6, 4.7], [0.98] * 4, color=TERRA, s=42, marker="^", edgecolor=DARK, lw=0.5)
    ax.set_title("2. Logistic Regression", fontsize=10.0, fontweight="bold", color=TEAL, pad=6)
    ax.set_ylabel("Damage Prob.", fontsize=8.0)
    ax.text(
        0.96,
        0.05,
        "Knob: C controls regularization\nOutputs 0%–100% probability",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor=BORDER),
    )
    ax.set_ylim(-0.15, 1.15)
    ax.set_xticks([])
    ax.legend(fontsize=7.1, loc="upper left", framealpha=0.92)

    ax = axes[0, 2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("3. Decision Tree", fontsize=10.0, fontweight="bold", color=TEAL, pad=6)
    node(ax, 5.0, 8.2, 4.5, 1.5, "Is twist γ < 0 ?", TEAL)
    node(ax, 2.4, 4.8, 3.4, 1.3, "Damaged: 1", TERRA)
    node(ax, 7.4, 4.8, 3.8, 1.3, "Is κ > 1.28 ?", SLATE)
    node(ax, 5.8, 2.2, 2.7, 1.1, "Healthy: 0", GREEN)
    node(ax, 8.8, 2.2, 2.5, 1.1, "Damaged", TERRA)
    for x0, y0, x1, y1, lbl, lx, ly in [
        (3.8, 7.4, 2.6, 5.5, "Yes", 2.6, 6.6),
        (6.2, 7.4, 7.2, 5.5, "No", 7.2, 6.6),
        (6.6, 4.1, 5.9, 2.8, "No", 5.6, 3.5),
        (8.1, 4.1, 8.7, 2.8, "Yes", 8.9, 3.5),
    ]:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5,head_width=3.5", lw=1.3, color=DARK))
        ax.text(lx, ly, lbl, fontsize=7.4, fontweight="bold", color=DARK, ha="center")
    ax.text(
        5.0,
        0.55,
        "Knob: max_depth limits split levels",
        ha="center",
        fontsize=7.4,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor=BORDER),
    )

    ax = axes[1, 0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("4. Random Forest: Tree Committee", fontsize=10.0, fontweight="bold", color=TEAL, pad=6)
    for idx, (tx, vote, vcol) in enumerate([(1.8, "Damaged", TERRA), (5.0, "Damaged", TERRA), (8.2, "Healthy", TEAL)]):
        ax.add_patch(FancyBboxPatch((tx - 1.3, 5.6), 2.6, 3.1, boxstyle="round,pad=0.05,rounding_size=0.2", facecolor="#FFFFFF", edgecolor=SLATE, lw=1.4))
        ax.text(tx, 8.15, f"Tree {idx + 1}", ha="center", fontsize=7.9, fontweight="bold", color=DARK)
        ax.plot([tx, tx - 0.65], [7.5, 6.6], color=DARK, lw=1.1)
        ax.plot([tx, tx + 0.65], [7.5, 6.6], color=DARK, lw=1.1)
        ax.scatter([tx, tx - 0.65, tx + 0.65], [7.5, 6.6, 6.6], color=SLATE, s=26, zorder=4)
        ax.text(tx, 5.95, vote, ha="center", fontsize=7.4, fontweight="bold", color=vcol)
        ax.add_patch(FancyArrowPatch((tx, 5.5), (5.0, 3.9), arrowstyle="-|>,head_length=5,head_width=3.5", lw=1.3, color=DARK))
    node(ax, 5.0, 3.0, 5.8, 1.5, "Majority Vote → Damaged", TERRA)
    ax.text(
        5.0,
        0.72,
        "Knobs: n_estimators, max_depth\nAlso ranks Feature Importance!",
        ha="center",
        fontsize=7.4,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor=BORDER),
    )

    ax = axes[1, 1]
    c0x = np.array([0.8, 1.2, 1.7, 2.1, 1.4, 2.4])
    c0y = np.array([3.6, 4.2, 3.9, 4.5, 2.9, 3.8])
    c1x = np.array([3.3, 3.8, 4.1, 4.5, 3.6, 4.3])
    c1y = np.array([1.2, 1.7, 1.0, 2.1, 2.2, 1.5])
    xs = np.linspace(0.6, 4.8, 100)
    ax.fill_between(xs, xs - 0.55, xs + 0.55, color=OLIVE, alpha=0.18, label="Widest street / margin")
    ax.plot(xs, xs, color=DARK, lw=2.2, label="Decision boundary")
    ax.plot(xs, xs + 0.55, color=DARK, ls="--", lw=1.1)
    ax.plot(xs, xs - 0.55, color=DARK, ls="--", lw=1.1)
    ax.scatter(c0x, c0y, color=TEAL, s=42, edgecolor=DARK, lw=0.6)
    ax.scatter(c1x, c1y, color=TERRA, s=46, marker="^", edgecolor=DARK, lw=0.6)
    ax.scatter([1.4, 2.4, 3.6], [2.9, 3.8, 2.2], facecolors="none", edgecolors=RUST, s=130, lw=1.7, label="Support vectors")
    ax.set_title("5. Support Vector Machine: SVM / SVR", fontsize=10.0, fontweight="bold", color=TEAL, pad=6)
    ax.text(
        0.50,
        0.04,
        "Knobs: C (margin vs errors), ε (SVR tube)\nRBF kernel bends curved boundaries",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor=BORDER),
    )
    ax.set_xlim(0.3, 4.9)
    ax.set_ylim(-0.85, 5.2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=6.9, loc="upper left", framealpha=0.92)

    ax = axes[1, 2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("6. Neural Network: MLP", fontsize=10.0, fontweight="bold", color=TEAL, pad=6)
    layers = [
        (1.4, [7.6, 5.7, 3.8], TEAL, "Input"),
        (4.2, [8.2, 6.6, 5.0, 3.4], SLATE, "Hidden 1\nReLU"),
        (6.8, [7.3, 5.7, 4.1], OLIVE, "Hidden 2\nReLU"),
        (9.0, [5.7], TERRA, "Output"),
    ]
    for l_i in range(len(layers) - 1):
        x0, ys0, _, _ = layers[l_i]
        x1, ys1, _, _ = layers[l_i + 1]
        for y0 in ys0:
            for y1 in ys1:
                ax.plot([x0, x1], [y0, y1], color="#A6B2B6", lw=0.85, zorder=1)
    for lx, ys, col, lbl in layers:
        for y in ys:
            ax.add_patch(Circle((lx, y), 0.36, facecolor=col, edgecolor=DARK, lw=0.9, zorder=3))
        ax.text(lx, 2.35, lbl, ha="center", va="top", fontsize=7.4, fontweight="bold", color=DARK)
    ax.text(
        5.0,
        0.65,
        "Knobs: widths 32-16, lr, l2_reg, batch_size",
        ha="center",
        fontsize=7.3,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor=BORDER),
    )
    plt.tight_layout(pad=0.9)
    save_fig(fig, out_dir, "six_models_infographic")

    # 7. Single Neuron
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    inputs = [(1.1, 4.4, r"$x_1$", r"$w_1$"), (1.1, 2.8, r"$x_2$", r"$w_2$"), (1.1, 1.2, r"$x_3$", r"$w_3$")]
    for ix, iy, lbl, wlbl in inputs:
        ax.add_patch(Circle((ix, iy), 0.48, facecolor="#EEF4F5", edgecolor=TEAL, lw=2.0))
        ax.text(ix, iy, lbl, ha="center", va="center", fontsize=11, fontweight="bold", color=TEAL)
        end_y = 2.8 + (iy - 2.8) * 0.25
        ax.add_patch(FancyArrowPatch((ix + 0.50, iy), (4.05, end_y), arrowstyle="-|>,head_length=7,head_width=4.5", lw=1.7, color=DARK))
        ax.text((ix + 4.05) / 2, (iy + end_y) / 2 + 0.32, wlbl, ha="center", fontsize=9.6, fontweight="bold", color=RUST)

    ax.add_patch(Circle((4.95, 2.8), 0.85, facecolor=TEAL, edgecolor=DARK, lw=1.6))
    ax.text(4.95, 3.05, r"$\Sigma\, w_i x_i$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="white")
    ax.text(4.95, 2.42, r"$+\, b$", ha="center", va="center", fontsize=10.0, color="#EEF4F5")
    ax.add_patch(FancyBboxPatch((6.65, 1.90), 2.35, 1.80, boxstyle="round,pad=0.06,rounding_size=0.18", facecolor=OLIVE, edgecolor=DARK, lw=1.5))
    ax.text(7.82, 3.12, "Activation Function", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white")
    ax.text(7.82, 2.40, "ReLU / Sigmoid / Linear", ha="center", va="center", fontsize=8.0, color="white")
    ax.add_patch(FancyArrowPatch((5.85, 2.8), (6.60, 2.8), arrowstyle="-|>,head_length=7,head_width=4.5", lw=1.9, color=DARK))
    ax.add_patch(FancyArrowPatch((9.08, 2.8), (10.10, 2.8), arrowstyle="-|>,head_length=7,head_width=4.5", lw=1.9, color=DARK))
    ax.text(10.55, 2.8, r"$\hat{y}$", ha="center", va="center", fontsize=14, fontweight="bold", color=TERRA)
    ax.text(5.6, 5.25, "How a Single Artificial Neuron Computes an Output", ha="center", fontsize=11.2, fontweight="bold", color=DARK)
    ax.text(
        5.6,
        0.35,
        "Training adjusts weights (w) and bias (b) via backpropagation to minimize the loss function",
        ha="center",
        fontsize=8.5,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=LIGHT_BG, edgecolor=BORDER),
    )
    plt.tight_layout(pad=0.2)
    save_fig(fig, out_dir, "fig_single_neuron")

    # 8. Underfitting vs Good Fit vs Overfitting
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.2), sharey=True)
    rng_u = np.random.default_rng(7)
    xu = np.linspace(0, 1, 14)
    yu = np.sin(np.pi * xu) + rng_u.normal(0, 0.10, len(xu))
    xd = np.linspace(0, 1, 200)
    specs = [
        ("Underfitting (High Bias)", np.poly1d(np.polyfit(xu, yu, 1)), TERRA, "Too simple: misses the curve\nHigh Train & High Val error"),
        ("Good Fit (Balanced)", np.poly1d(np.polyfit(xu, yu, 2)), TEAL, "Captures true physical trend\nLow Train & Low Val error"),
        ("Overfitting (High Variance)", np.poly1d(np.polyfit(xu, yu, 11)), RUST, "Memorizes random noise\nTiny Train, Huge Val error"),
    ]
    for ax, (ttl, poly, col, note) in zip(axes, specs):
        ax.scatter(xu, yu, color=DARK, s=30, zorder=5)
        ax.plot(xd, np.clip(poly(xd), -0.30, 1.40), color=col, lw=2.5)
        ax.set_title(ttl, fontsize=9.6, fontweight="bold", color=col, pad=7)
        ax.set_xlabel("Input Feature x", fontsize=8.5)
        ax.set_ylim(-0.35, 1.48)
        ax.grid(True, alpha=0.25)
        ax.text(
            0.5,
            0.08,
            note,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=DARK,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor=BORDER),
        )
    axes[0].set_ylabel("Target Output y", fontsize=8.5)
    plt.tight_layout(pad=0.7)
    save_fig(fig, out_dir, "fig_underfit_overfit")


def build_mechanics_and_project_a_figures(out_dir: Path) -> None:
    # 9. Raw bending confounding
    fig, ax = plt.subplots(figsize=(7.8, 3.7))
    labels = ["Healthy\n1 MN", "Damaged\n1 MN", "Healthy\n2 MN", "Damaged\n2 MN"]
    vals_cm = [9.05, 9.40, 18.00, 18.70]
    colors = [TEAL, TERRA, TEAL, TERRA]
    xp = np.arange(len(labels))
    bars = ax.bar(xp, vals_cm, color=colors, width=0.52, edgecolor=DARK, lw=1.0)
    for bar, v in zip(bars, vals_cm):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.2f} cm", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=DARK)
    ax.annotate(
        "Damage only adds +3.9% bending,\nbut doubling load adds +100%!",
        xy=(2.0, 20.5),
        xytext=(0.02, 22.2),
        arrowprops=dict(arrowstyle="->", color=RUST, lw=1.7, connectionstyle="arc3,rad=-0.10"),
        fontsize=8.3,
        fontweight="bold",
        color=RUST,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=WARM_BG, edgecolor=TERRA, lw=1.0),
    )
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Peak Sideways Top Displacement |U1| [cm]", fontsize=8.8)
    ax.set_ylim(0, 27.0)
    ax.set_title("Why Raw Deflection Amplitude Cannot Separate Damage From Load: Long Tower", fontsize=9.8, fontweight="bold", color=DARK, pad=8)
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout(pad=0.5)
    save_fig(fig, out_dir, "fig_raw_bending_confounding")

    # 10. Structural Mechanics & Rytter's 4 SHM Levels
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.8))
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("A. Rytter's 4 Levels of Structural Health Monitoring", fontsize=9.8, fontweight="bold", color=DARK, pad=6)
    lvls = [
        (0.8, "Level 1: Detection", "Is anything damaged?  Solved in Task 1", TEAL),
        (3.0, "Level 2: Localization", "Where is the defect?  Unsolvable in Task 2", TERRA),
        (5.2, "Level 3: Assessment", "How severe is the stiffness loss?", SLATE),
        (7.4, "Level 4: Life Prediction", "How many years until failure?", OLIVE),
    ]
    for y0, ltitle, ldesc, col in lvls:
        ax.add_patch(FancyBboxPatch((0.4, y0), 9.2, 1.65, boxstyle="round,pad=0.04,rounding_size=0.18", facecolor=col, edgecolor=DARK, lw=1.0))
        ax.text(0.8, y0 + 1.10, ltitle, fontsize=8.8, fontweight="bold", color="white", va="center")
        ax.text(0.8, y0 + 0.48, ldesc, fontsize=7.8, color="#F3F7F8", va="center")

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("B. Solid Mechanics Basics: Bar Pull & 3D Displacements", fontsize=9.8, fontweight="bold", color=DARK, pad=6)
    ax.add_patch(Rectangle((0.6, 6.0), 0.35, 2.4, facecolor=DARK))
    ax.add_patch(Rectangle((0.95, 6.7), 4.6, 1.0, facecolor="#DDE7EA", edgecolor=TEAL, lw=1.8))
    ax.add_patch(Rectangle((5.55, 6.7), 1.0, 1.0, facecolor="#F5DCD5", edgecolor=TERRA, lw=1.5, ls="--"))
    ax.add_patch(FancyArrowPatch((6.65, 7.2), (8.6, 7.2), arrowstyle="-|>,head_length=8,head_width=5", lw=2.4, color=RUST))
    ax.text(7.65, 7.80, "Force F", ha="center", fontsize=9.2, fontweight="bold", color=RUST)
    ax.text(3.25, 7.2, "Steel Bar: L, A, E", ha="center", va="center", fontsize=8.3, fontweight="bold", color=TEAL)
    ax.text(6.05, 6.18, "stretch u", ha="center", fontsize=8.0, fontweight="bold", color=TERRA)

    ax.add_patch(FancyBboxPatch((0.35, 0.55), 9.3, 4.85, boxstyle="round,pad=0.06,rounding_size=0.18", facecolor=LIGHT_BG, edgecolor=BORDER, lw=1.3))
    ax.text(5.0, 4.78, "Stress:  σ = F / A     |     Strain:  ε = du / dx     |     Hooke:  Ku = F", ha="center", va="center", fontsize=7.9, fontweight="bold", color=DARK)
    ax.text(5.0, 3.72, "Tower Dynamics:   M ü(t) + C u̇(t) + K u(t) = F(t)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=TEAL)
    ax.text(
        5.0,
        2.05,
        "Measured 3D Displacements at Each Node:\nU1 along X: Main sideways bend (~18 cm)\nU2 along Y: Tiny out-of-plane twist (<1 mm)  |  U3 along Z: Vertical",
        ha="center",
        va="center",
        fontsize=7.4,
        color=DARK,
        linespacing=1.35,
    )
    plt.tight_layout(pad=0.6)
    save_fig(fig, out_dir, "mechanics_shm_visual")

    # 11. Task 2 Underobservability
    fig, ax = plt.subplots(figsize=(10.8, 3.8))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.55)
    ax.axis("off")

    def draw_mini_tower(cx: float, broken_seg: int, title: str) -> None:
        pts = [
            (cx - 0.75, 0.65),
            (cx + 0.75, 0.65),
            (cx - 0.52, 1.55),
            (cx + 0.52, 1.55),
            (cx - 0.28, 2.45),
            (cx + 0.28, 2.45),
            (cx, 3.25),
        ]
        segs = [(0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6), (2, 3), (4, 5), (0, 3), (1, 2), (2, 5), (3, 4)]
        for i, (a, b) in enumerate(segs):
            col = RUST if i == broken_seg else SLATE
            lw = 2.6 if i == broken_seg else 1.3
            ls = ":" if i == broken_seg else "-"
            ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=col, lw=lw, ls=ls)
        ax.plot([cx - 1.0, cx + 1.0], [2.45, 2.45], color=SLATE, lw=1.6)
        ax.scatter([cx, cx + 1.0], [3.25, 2.45], color=TEAL, s=60, zorder=5, edgecolor=DARK, lw=0.8)
        ax.text(cx, 0.22, title, ha="center", fontsize=8.1, fontweight="bold", color=DARK)

    draw_mini_tower(1.5, 8, "Defect Case A:\nBroken lower brace")
    draw_mini_tower(4.5, 10, "Defect Case B:\nBroken upper brace")
    ax.add_patch(FancyArrowPatch((1.65, 3.40), (6.60, 3.10), connectionstyle="arc3,rad=-0.16", arrowstyle="-|>,head_length=7,head_width=4.5", lw=1.7, color=TEAL))
    ax.add_patch(FancyArrowPatch((5.65, 2.35), (6.60, 2.35), arrowstyle="-|>,head_length=7,head_width=4.5", lw=1.7, color=TEAL))
    ax.add_patch(FancyBboxPatch((6.70, 0.85), 4.50, 2.60, boxstyle="round,pad=0.05,rounding_size=0.16", facecolor=WARM_BG, edgecolor=TERRA, lw=1.8))
    ax.text(8.95, 3.00, "IDENTICAL 2-Node Readout!", ha="center", fontsize=9.6, fontweight="bold", color=RUST)
    ax.text(
        8.95,
        2.02,
        "Only 2 sensors (teal dots) = 6 channels\nvs. hundreds of unknown steel bars\n\nrank(C) ≤ 6  <<  N_dof\nNon-unique inverse problem!",
        ha="center",
        va="center",
        fontsize=8.0,
        color=DARK,
        linespacing=1.32,
    )
    ax.text(5.75, 4.30, "Why Task 2 Defect Localization Is Mathematically Unsolvable With Only 2 Sensors", ha="center", fontsize=10.5, fontweight="bold", color=DARK)
    plt.tight_layout(pad=0.2)
    save_fig(fig, out_dir, "task2_underobservability")


def main() -> None:
    configure_inter_style()
    out_dir = Path(__file__).resolve().parent / "guide_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    build_course_big_picture(out_dir)
    build_ex1_figures(out_dir)
    build_ml_infographics(out_dir)
    build_mechanics_and_project_a_figures(out_dir)
    print(f"Rendered all 12 custom Inter-font figures/infographics into {out_dir}")


if __name__ == "__main__":
    main()
