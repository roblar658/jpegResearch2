import os
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from codec import CompressionResult
from constants import ALL_BLOCK_SIZES

SIZE_COLORS = {
    4: "#d62728",   # Rød: 4x4 (fineste detaljer)
    8: "#ff7f0e",   # Oransje: 8x8 (standard detalj)
    16: "#2ca02c",  # Grønn: 16x16 (middels/rolig)
    32: "#1f77b4",  # Blå: 32x32 (store flater/gradienter)
}
SIZE_CMAP = ListedColormap([SIZE_COLORS[s] for s in ALL_BLOCK_SIZES])


def _safe_psnr_values(psnrs: list[float]) -> tuple[list[float], list[str]]:
    finite = [p for p in psnrs if np.isfinite(p)]
    cap = (max(finite) + 4.0) if finite else 60.0
    vals = [p if np.isfinite(p) else cap for p in psnrs]
    labels = [f"{p:.2f} dB" if np.isfinite(p) else "∞ dB" for p in psnrs]
    return vals, labels


def _size_map_to_index(size_map: np.ndarray) -> np.ndarray:
    idx_map = np.zeros_like(size_map, dtype=np.int32)
    for idx, s in enumerate(ALL_BLOCK_SIZES):
        idx_map[size_map == s] = idx
    return idx_map


def build_block_comparison_fig(results: list[CompressionResult]) -> Figure:
    """Figur 1: Bitrate (BPP), prosentvis besparelse mot Baseline 8x8 og PSNR."""
    baseline = results[0]
    names = [r.name for r in results]
    bpps = [r.bpp for r in results]
    psnr_vals, psnr_labels = _safe_psnr_values([r.psnr_db for r in results])
    savings = [(1.0 - r.total_bytes / max(1, baseline.total_bytes)) * 100.0 for r in results]

    fig = Figure(figsize=(12.6, 5.2), dpi=110)
    ax1, ax2 = fig.subplots(1, 2)
    y_pos = np.arange(len(results))

    colors = []
    for i, r in enumerate(results):
        if i == 0:
            colors.append("#4c72b0")
        elif r.is_adaptive:
            colors.append("#1f8a4c")
        else:
            colors.append("#55a868" if savings[i] > 0 else "#c44e52")

    bars = ax1.barh(y_pos, bpps, color=colors, edgecolor="#222222", linewidth=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Bitrate (bits per piksel, lavere er bedre)")
    ax1.set_title(f"Faste blokkstørrelser vs. Adaptiv blanding (Q={baseline.quality})")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, max(bpps) * 1.40 + 1e-6)

    for bar, bpp, sav in zip(bars, bpps, savings):
        label = f"{bpp:.3f} bpp (ref)" if abs(sav) < 1e-6 else f"{bpp:.3f} bpp ({sav:+.1f}%)"
        ax1.text(
            bar.get_width() + max(bpps) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=8.5,
            fontweight="bold" if sav > 5 else "normal",
        )

    ax2.barh(y_pos, psnr_vals, color=colors, edgecolor="#222222", linewidth=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("PSNR (dB, høyere er bedre)")
    ax2.set_title(f"Bildekvalitet ved Q={baseline.quality}")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    p_min, p_max = min(psnr_vals), max(psnr_vals)
    pad = max(1.5, (p_max - p_min) * 0.25)
    ax2.set_xlim(max(0.0, p_min - pad), p_max + pad * 1.4)

    for i, (p, txt) in enumerate(zip(psnr_vals, psnr_labels)):
        ax2.text(p + pad * 0.08, i, txt, va="center", fontsize=8.5)

    fig.tight_layout()
    return fig


def build_rd_curves_fig(rd_data: dict[str, list[CompressionResult]]) -> Figure:
    """Figur 2: Rate-Distortion-kurver (PSNR vs BPP over 5 kvalitetsnivåer)."""
    fig = Figure(figsize=(9.2, 5.6), dpi=110)
    ax = fig.subplots(1, 1)
    palette = [
        ("-o", "#4c72b0", 2.2),
        ("--^", "#dd8452", 1.8),
        ("-s", "#1f8a4c", 2.6),
    ]

    all_finite = [r.psnr_db for lst in rd_data.values() for r in lst if np.isfinite(r.psnr_db)]
    psnr_cap = (max(all_finite) + 4.0) if all_finite else 60.0

    items = list(rd_data.items())
    for idx, (label, res_list) in enumerate(items):
        bpps = [r.bpp for r in res_list]
        psnrs = [r.psnr_db if np.isfinite(r.psnr_db) else psnr_cap for r in res_list]
        fmt, col, lw = palette[min(idx, len(palette) - 1)]

        ax.plot(bpps, psnrs, fmt, color=col, linewidth=lw, markersize=6, label=label)
        if idx == 0 or idx == len(items) - 1:
            for r, p_plot in zip(res_list, psnrs):
                offset_y = 7 if idx == len(items) - 1 else -12
                ax.annotate(
                    f"Q{r.quality}",
                    (r.bpp, p_plot),
                    textcoords="offset points",
                    xytext=(0, offset_y),
                    ha="center",
                    fontsize=7.5,
                    color=col,
                )

    ax.set_xlabel("Bitrate (bits per piksel)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Rate-Distortion-kurve: Baseline JPEG (8×8) vs. Adaptiv Blokkstørrelse")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    return fig


def build_visual_and_quadtree_fig(
    original: np.ndarray,
    baseline: CompressionResult,
    adaptive: CompressionResult,
) -> Figure:
    """Figur 3: Original, Baseline, Adaptiv rekonstruksjon, Kvadtre-rutenett, Blokkstørrelseskart og Feilkart."""
    fig = Figure(figsize=(13.8, 8.2), dpi=110)
    axes = fig.subplots(2, 3)
    h, w = original.shape[:2]

    axes[0, 0].imshow(original)
    axes[0, 0].set_title(f"Original ({w}×{h})", fontsize=10)
    axes[0, 0].axis("off")

    b_psnr = f"{baseline.psnr_db:.2f} dB" if np.isfinite(baseline.psnr_db) else "∞ dB"
    axes[0, 1].imshow(baseline.reconstructed)
    axes[0, 1].set_title(
        f"Baseline JPEG (Fast 8×8, Q={baseline.quality})\n"
        f"{baseline.total_bytes:,} B | {baseline.bpp:.3f} bpp | {b_psnr}",
        fontsize=9.2,
    )
    axes[0, 1].axis("off")

    delta_pct = (adaptive.total_bytes / max(1, baseline.total_bytes) - 1.0) * 100.0
    a_psnr = f"{adaptive.psnr_db:.2f} dB" if np.isfinite(adaptive.psnr_db) else "∞ dB"
    axes[0, 2].imshow(adaptive.reconstructed)
    axes[0, 2].set_title(
        f"{adaptive.name} ({delta_pct:+.1f}% bytes)\n"
        f"{adaptive.total_bytes:,} B | {adaptive.bpp:.3f} bpp | {a_psnr}",
        fontsize=9.2,
    )
    axes[0, 2].axis("off")

    # Nederst venstre: Kvadtre-rutenett lagt direkte over bildet
    axes[1, 0].imshow(adaptive.reconstructed)
    for lr, lc, lsz in adaptive.y_block_list:
        if lr >= h or lc >= w:
            continue
        bw_draw = min(lsz, w - lc)
        bh_draw = min(lsz, h - lr)
        rect = Rectangle(
            (lc - 0.5, lr - 0.5),
            bw_draw,
            bh_draw,
            linewidth=0.75 if lsz >= 16 else 0.45,
            edgecolor=SIZE_COLORS[lsz],
            facecolor="none",
            alpha=0.88,
        )
        axes[1, 0].add_patch(rect)
    axes[1, 0].set_xlim(-0.5, w - 0.5)
    axes[1, 0].set_ylim(h - 0.5, -0.5)
    axes[1, 0].set_title(
        f"Adaptivt kvadtre-rutenett ({len(adaptive.y_block_list)} Y-blokker)\n"
        f"Farge viser blokkstørrelse per region",
        fontsize=9.0,
    )
    axes[1, 0].axis("off")

    # Nederst midt: Fargekodet blokkstørrelseskart med prosentandel
    idx_map = _size_map_to_index(adaptive.y_block_size_map)
    im_sz = axes[1, 1].imshow(idx_map, cmap=SIZE_CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
    axes[1, 1].set_title("Valgt blokkstørrelse per region (Y-kanal)", fontsize=9.2)
    axes[1, 1].axis("off")
    cbar_sz = fig.colorbar(im_sz, ax=axes[1, 1], ticks=range(4), fraction=0.046, pad=0.04)
    cbar_sz.ax.set_yticklabels(
        [f"{s}×{s} ({adaptive.y_size_area_pct[s]:.1f}%)" for s in ALL_BLOCK_SIZES],
        fontsize=8.2,
    )

    # Nederst høyre: Absolutt rekonstruksjonsfeil
    err_map = np.mean(
        np.abs(original.astype(np.float64) - adaptive.reconstructed.astype(np.float64)),
        axis=-1,
    )
    vmax = max(5.0, float(np.percentile(err_map, 99)))
    im_e = axes[1, 2].imshow(err_map, cmap="magma", vmin=0.0, vmax=vmax)
    axes[1, 2].set_title(
        f"Rekonstruksjonsfeil |Orig - Adaptiv|\n"
        f"MAE: {float(np.mean(err_map)):.2f} | MSE: {adaptive.mse:.1f}",
        fontsize=9.0,
    )
    axes[1, 2].axis("off")
    fig.colorbar(im_e, ax=axes[1, 2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig


def build_fixed_sizes_overview_fig(
    original: np.ndarray,
    fixed_results: list[CompressionResult],
    baseline: CompressionResult,
) -> Figure:
    """Figur 4: Side-ved-side sammenligning av fast 4x4, 8x8, 16x16 og 32x32 (rekonstruksjon + feilkart)."""
    n_cols = len(fixed_results)
    fig = Figure(figsize=(3.5 * n_cols, 6.2), dpi=110)
    axes = fig.subplots(2, n_cols)
    if n_cols == 1:
        axes = axes.reshape(2, 1)

    all_errs = [
        np.mean(np.abs(original.astype(np.float64) - r.reconstructed.astype(np.float64)), axis=-1)
        for r in fixed_results
    ]
    vmax = max(5.0, max(float(np.percentile(e, 99)) for e in all_errs))

    for col, (res, err) in enumerate(zip(fixed_results, all_errs)):
        sav = (1.0 - res.total_bytes / max(1, baseline.total_bytes)) * 100.0
        psnr_txt = f"{res.psnr_db:.2f} dB" if np.isfinite(res.psnr_db) else "∞ dB"
        axes[0, col].imshow(res.reconstructed)
        axes[0, col].set_title(
            f"{res.name}\n{res.bpp:.3f} bpp ({sav:+.1f}%) | {psnr_txt}",
            fontsize=8.6,
        )
        axes[0, col].axis("off")

        axes[1, col].imshow(err, cmap="magma", vmin=0.0, vmax=vmax)
        axes[1, col].set_title(f"Absolutt feil (MAE={float(np.mean(err)):.2f})", fontsize=8.4)
        axes[1, col].axis("off")

    fig.suptitle(
        f"Sammenligning av faste blokkstørrelser alene (Q={baseline.quality})",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def save_all_figures(figs: dict[str, Figure], out_dir: str) -> list[str]:
    """Lagre alle figurer som PNG-filer i valgt mappe."""
    saved = []
    for filename, fig in figs.items():
        path = os.path.join(out_dir, filename)
        fig.savefig(path, dpi=150)
        saved.append(path)
    return saved
