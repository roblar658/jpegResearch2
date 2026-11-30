import argparse
import os
import time
import numpy as np

from codec import compress_image
from constants import ALL_BLOCK_SIZES
from test_images import load_image
from visualize import (
    build_block_comparison_fig,
    build_fixed_sizes_overview_fig,
    build_rd_curves_fig,
    build_visual_and_quadtree_fig,
    save_all_figures,
)


def print_summary_table(results) -> None:
    base = results[0]
    header = (
        f"{'Konfigurasjon':<28} | {'Bytes':>8} | {'BPP':>7} | {'Endring':>8} | "
        f"{'PSNR':>8} | {'Y-bl.':>6} | {'Fordeling (4/8/16/32)':<25} | {'OK'}"
    )
    print("\n" + header)
    print("-" * len(header))
    for i, r in enumerate(results):
        sav = (1.0 - r.total_bytes / max(1, base.total_bytes)) * 100.0
        sav_str = "ref" if i == 0 else f"{sav:+.2f}%"
        psnr_str = f"{r.psnr_db:>8.2f}" if np.isfinite(r.psnr_db) else f"{'inf':>8}"
        p = r.y_size_area_pct
        dist = f"{p[4]:4.0f}%/{p[8]:4.0f}%/{p[16]:4.0f}%/{p[32]:4.0f}%"
        ok_str = "OK" if r.roundtrip_verified else "FEIL"
        print(
            f"{r.name:<28} | {r.total_bytes:>8,} | {r.bpp:>7.3f} | {sav_str:>8} | "
            f"{psnr_str} | {len(r.y_block_list):>6,} | {dist:<25} | {ok_str}"
        )


def run_cli(
    image_path: str | None,
    quality: int,
    min_block_size: int = 8,
    max_block_size: int = 32,
    max_size: int = 384,
) -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    img = load_image(image_path, max_size=max_size)
    label = os.path.basename(image_path) if image_path else "syntetisk testbilde"
    print(
        f"Kjører adaptiv blokkstørrelse-analyse på {label} ({img.shape[1]}x{img.shape[0]}) "
        f"ved Q={quality}, blokker={min_block_size}x{min_block_size}..{max_block_size}x{max_block_size} ..."
    )

    t0 = time.perf_counter()

    baseline_8 = compress_image(img, quality=quality, min_block_size=8, max_block_size=8)
    fixed_map = {8: baseline_8}
    for s in (4, 16, 32):
        fixed_map[s] = compress_image(img, quality=quality, min_block_size=s, max_block_size=s)
    fixed_ordered = [fixed_map[s] for s in ALL_BLOCK_SIZES]

    adaptive_main = compress_image(img, quality=quality, min_block_size=min_block_size, max_block_size=max_block_size)
    all_results = [baseline_8, fixed_map[4], fixed_map[16], fixed_map[32], adaptive_main]
    print_summary_table(all_results)

    qualities = [15, 30, 50, 75, 90]
    rd_data = {
        "Baseline JPEG (Fast 8×8)": [compress_image(img, q, 8, 8) for q in qualities],
        "Fast 16×16": [compress_image(img, q, 16, 16) for q in qualities],
        adaptive_main.name: [compress_image(img, q, min_block_size, max_block_size) for q in qualities],
    }

    figs = {
        "fig1_block_comparison.png": build_block_comparison_fig(all_results),
        "fig2_rd_curve.png": build_rd_curves_fig(rd_data),
        "fig3_visual_and_quadtree.png": build_visual_and_quadtree_fig(img, baseline_8, adaptive_main),
        "fig4_fixed_sizes_overview.png": build_fixed_sizes_overview_fig(img, fixed_ordered, baseline_8),
    }
    saved = save_all_figures(figs, out_dir)

    elapsed = time.perf_counter() - t0
    print(f"\nFerdig på {elapsed:.2f} s. Lagrede visualiseringer:")
    for f in saved:
        print(f"  - {os.path.basename(f)}")


def main():
    parser = argparse.ArgumentParser(
        description="JPEG med adaptiv blanding av blokkstørrelser (4x4, 8x8, 16x16, 32x32)."
    )
    parser.add_argument("file", nargs="?", default=None, help="Valgfri bildefil direkte som posisjonelt argument.")
    parser.add_argument("--image", type=str, default=None, help="Sti til eget bilde (valgfritt).")
    parser.add_argument("--quality", type=int, default=50, help="JPEG-kvalitet 1..100 (standard: 50).")
    parser.add_argument(
        "--min-block",
        type=int,
        choices=ALL_BLOCK_SIZES,
        default=8,
        help="Minste blokkstørrelse i adaptiv blanding: 4, 8, 16 eller 32 (standard: 8).",
    )
    parser.add_argument(
        "--max-block",
        type=int,
        choices=ALL_BLOCK_SIZES,
        default=32,
        help="Største blokkstørrelse i adaptiv blanding: 4, 8, 16 eller 32 (standard: 32).",
    )
    parser.add_argument("--max-size", type=int, default=384, help="Maks bredde/høyde i piksler (standard: 384).")
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Kjør uten GUI og lagre kun PNG-figurer + terminaltabell.",
    )
    args = parser.parse_args()
    img_arg = args.image or args.file
    mn, mx = min(args.min_block, args.max_block), max(args.min_block, args.max_block)

    if args.no_gui:
        run_cli(img_arg, args.quality, min_block_size=mn, max_block_size=mx, max_size=args.max_size)
    else:
        from gui import launch_gui

        launch_gui(image_path=img_arg, quality=args.quality, min_block_size=mn, max_block_size=mx)


if __name__ == "__main__":
    main()
