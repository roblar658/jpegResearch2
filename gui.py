import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from codec import compress_image
from constants import ALL_BLOCK_SIZES
from test_images import clean_file_path, load_image
from visualize import (
    build_block_comparison_fig,
    build_fixed_sizes_overview_fig,
    build_rd_curves_fig,
    build_visual_and_quadtree_fig,
    save_all_figures,
)

_BS_DISPLAY_TO_INT = {f"{n}×{n}": n for n in ALL_BLOCK_SIZES}


class AdaptiveBlockJpegGUI(tk.Tk):
    """Interaktivt GUI for JPEG med adaptiv blanding av blokkstørrelser (4x4, 8x8, 16x16, 32x32)."""

    def __init__(
        self,
        initial_image: str | None = None,
        initial_quality: int = 50,
        initial_min_bs: int = 8,
        initial_max_bs: int = 32,
    ):
        super().__init__()
        self.title("Adaptiv Blokk-JPEG — Blandede Blokkstørrelser (4×4, 8×8, 16×16, 32×32)")
        self.geometry("1360x880")
        self.minsize(1040, 700)

        self.image_path: str | None = clean_file_path(initial_image) if initial_image else None
        self.current_figs: dict = {}
        self.canvas_widgets: dict[str, tuple[FigureCanvasTkAgg, NavigationToolbar2Tk]] = {}
        self._cancel_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._run_id = 0

        self.quality_var = tk.IntVar(value=int(initial_quality))
        self.max_size_var = tk.IntVar(value=384)
        self.min_bs_str = tk.StringVar(value=f"{initial_min_bs}×{initial_min_bs}")
        self.max_bs_str = tk.StringVar(value=f"{initial_max_bs}×{initial_max_bs}")
        self.rd_sweep_var = tk.BooleanVar(value=True)
        self.path_entry_var = tk.StringVar(value=self.image_path or "")
        self.status_var = tk.StringVar(value="Klar. Last opp en bildefil eller kjør analysen.")

        self._build_layout()
        self.after(120, self.start_analysis)

    def _build_layout(self):
        # --- Rad 1: Filopplasting og filstifelt ---
        file_bar = ttk.Frame(self, padding=(10, 8, 10, 4))
        file_bar.pack(side=tk.TOP, fill=tk.X)

        self.btn_upload = ttk.Button(file_bar, text="Last opp bilde...", command=self._choose_image)
        self.btn_upload.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_synth = ttk.Button(file_bar, text="Syntetisk testbilde", command=self._use_synthetic)
        self.btn_synth.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(file_bar, text="Bildefil:").pack(side=tk.LEFT, padx=(0, 4))
        self.entry_path = ttk.Entry(file_bar, textvariable=self.path_entry_var)
        self.entry_path.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.entry_path.bind("<Return>", lambda _e: self._load_from_entry())

        self.btn_load_path = ttk.Button(file_bar, text="Åpne sti", command=self._load_from_entry)
        self.btn_load_path.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(file_bar, text="Maks oppløsning:").pack(side=tk.LEFT, padx=(4, 4))
        self.size_combo = ttk.Combobox(
            file_bar,
            values=[256, 384, 512, 768],
            width=5,
            state="readonly",
            textvariable=self.max_size_var,
        )
        self.size_combo.pack(side=tk.LEFT)

        # --- Rad 2: Minste/største blokk, kvalitet og kjøreknapper ---
        ctrl = ttk.Frame(self, padding=(10, 2, 10, 6))
        ctrl.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl, text="Minste blokk:").pack(side=tk.LEFT)
        self.min_bs_combo = ttk.Combobox(
            ctrl,
            values=list(_BS_DISPLAY_TO_INT.keys()),
            width=6,
            state="readonly",
            textvariable=self.min_bs_str,
        )
        self.min_bs_combo.pack(side=tk.LEFT, padx=(4, 10))

        ttk.Label(ctrl, text="Største blokk:").pack(side=tk.LEFT)
        self.max_bs_combo = ttk.Combobox(
            ctrl,
            values=list(_BS_DISPLAY_TO_INT.keys()),
            width=6,
            state="readonly",
            textvariable=self.max_bs_str,
        )
        self.max_bs_combo.pack(side=tk.LEFT, padx=(4, 16))

        ttk.Label(ctrl, text="JPEG-kvalitet (Q):").pack(side=tk.LEFT)
        self.q_val_lbl = ttk.Label(ctrl, text=str(self.quality_var.get()), width=3, font=("Segoe UI", 9, "bold"))
        self.q_scale = ttk.Scale(
            ctrl,
            from_=10,
            to=95,
            orient=tk.HORIZONTAL,
            length=160,
            command=self._on_quality_slide,
        )
        self.q_scale.set(self.quality_var.get())
        self.q_scale.pack(side=tk.LEFT, padx=(6, 4))
        self.q_val_lbl.pack(side=tk.LEFT, padx=(0, 14))

        self.chk_rd = ttk.Checkbutton(
            ctrl,
            text="Beregn RD-kurve (5 kvaliteter)",
            variable=self.rd_sweep_var,
        )
        self.chk_rd.pack(side=tk.LEFT, padx=(0, 12))

        self.btn_run = ttk.Button(ctrl, text="Kjør analyse", command=self.start_analysis)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_cancel = ttk.Button(ctrl, text="Avbryt", command=self._cancel_analysis, state=tk.DISABLED)
        self.btn_cancel.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_save = ttk.Button(ctrl, text="Lagre figurer (PNG)", command=self._save_figures, state=tk.DISABLED)
        self.btn_save.pack(side=tk.LEFT)

        # --- KPI-kort for rask oversikt ---
        kpi_bar = ttk.Frame(self, padding=(10, 4))
        kpi_bar.pack(side=tk.TOP, fill=tk.X)

        self.kpi_vars = {
            "saving": tk.StringVar(value="—"),
            "bpp": tk.StringVar(value="—"),
            "psnr": tk.StringVar(value="—"),
            "mix": tk.StringVar(value="—"),
            "verified": tk.StringVar(value="—"),
        }
        kpi_defs = [
            ("Filstørrelse (Adaptiv vs Baseline 8×8)", "saving"),
            ("Bitrate (Baseline → Adaptiv)", "bpp"),
            ("PSNR (Baseline → Adaptiv)", "psnr"),
            ("Blokkfordeling (4 / 8 / 16 / 32)", "mix"),
            ("Bit-eksakt dekoding", "verified"),
        ]
        for title, key in kpi_defs:
            box = ttk.LabelFrame(kpi_bar, text=title, padding=(10, 4))
            box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
            ttk.Label(box, textvariable=self.kpi_vars[key], font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)

        # --- Faner (Notebook) ---
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(6, 4))

        self.tab_visual = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_visual, text="Visuell & Blokkstørrelseskart")

        self.tab_comp = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_comp, text="Komprimering (BPP & PSNR)")

        self.tab_fixed = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_fixed, text="Faste blokkstørrelser (4–32)")

        self.tab_rd = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_rd, text="Rate-Distortion-kurve")

        self.tab_table = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_table, text="Resultattabell")
        self._build_table_tab()

        # --- Statuslinje nederst ---
        bottom = ttk.Frame(self, padding=(10, 6))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)

        self.progress = ttk.Progressbar(bottom, mode="determinate", maximum=100, length=260)
        self.progress.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(bottom, textvariable=self.status_var).pack(side=tk.LEFT)

    def _build_table_tab(self):
        cols = ("konfig", "bytes", "bpp", "endring", "psnr", "blokker", "fordeling", "verifisert")
        headings = {
            "konfig": "Konfigurasjon",
            "bytes": "Bytes",
            "bpp": "BPP",
            "endring": "vs Baseline 8×8",
            "psnr": "PSNR (dB)",
            "blokker": "Y-blokker",
            "fordeling": "Arealfordeling (4 / 8 / 16 / 32)",
            "verifisert": "Dekoding",
        }
        widths = {
            "konfig": 230, "bytes": 95, "bpp": 85, "endring": 120,
            "psnr": 95, "blokker": 90, "fordeling": 270, "verifisert": 85,
        }

        frame = ttk.Frame(self.tab_table, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        self.tree = ttk.Treeview(frame, columns=cols, show="headings", height=12)
        for c in cols:
            self.tree.heading(c, text=headings[c])
            anchor = tk.W if c in ("konfig", "fordeling") else tk.E
            self.tree.column(c, width=widths[c], anchor=anchor)

        self.tree.tag_configure("baseline", background="#e8eff8")
        self.tree.tag_configure("adaptive", background="#dff3e3", font=("Segoe UI", 9, "bold"))

        vsb = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

    def _on_quality_slide(self, value: str):
        q = int(round(float(value)))
        self.quality_var.set(q)
        self.q_val_lbl.config(text=str(q))

    def _choose_image(self):
        initial_dir = (
            os.path.dirname(self.image_path)
            if self.image_path and os.path.exists(os.path.dirname(self.image_path))
            else os.path.expanduser("~")
        )
        path = filedialog.askopenfilename(
            parent=self,
            title="Velg bildefil",
            initialdir=initial_dir,
            filetypes=[
                (
                    "Bildefiler",
                    "*.png *.PNG *.jpg *.JPG *.jpeg *.JPEG *.bmp *.BMP *.tif *.TIF *.tiff *.TIFF *.webp *.WEBP *.gif *.GIF",
                ),
                ("Alle filer", "*.*"),
            ],
        )
        if not path:
            return
        self._select_and_run_path(path)

    def _load_from_entry(self):
        raw = self.path_entry_var.get().strip()
        if not raw:
            self._use_synthetic()
            return
        self._select_and_run_path(raw)

    def _select_and_run_path(self, raw_path: str):
        cleaned = clean_file_path(raw_path)
        if not os.path.isfile(cleaned):
            messagebox.showerror("Fil ikke funnet", f"Kunne ikke finne filen:\n{cleaned}")
            return
        try:
            _ = load_image(cleaned, max_size=int(self.max_size_var.get()))
        except Exception as exc:
            messagebox.showerror("Ugyldig bildefil", f"Kunne ikke lese bildet:\n{cleaned}\n\nFeil: {exc}")
            return

        self.image_path = cleaned
        self.path_entry_var.set(cleaned)
        self.start_analysis()

    def _use_synthetic(self):
        self.image_path = None
        self.path_entry_var.set("")
        self.start_analysis()

    def _cancel_analysis(self):
        self._cancel_event.set()
        self.status_var.set("Avbryter pågående beregning...")
        self.btn_cancel.config(state=tk.DISABLED)

    def _update_progress(self, run_id: int, pct: float, msg: str):
        def _apply():
            if run_id == self._run_id:
                self.progress.configure(value=pct)
                self.status_var.set(msg)
        self.after(0, _apply)

    def start_analysis(self):
        min_bs = _BS_DISPLAY_TO_INT.get(self.min_bs_str.get(), 8)
        max_bs = _BS_DISPLAY_TO_INT.get(self.max_bs_str.get(), 32)
        if min_bs > max_bs:
            min_bs, max_bs = max_bs, min_bs
            self.min_bs_str.set(f"{min_bs}×{min_bs}")
            self.max_bs_str.set(f"{max_bs}×{max_bs}")

        self._cancel_event.set()
        self._run_id += 1
        run_id = self._run_id

        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev

        quality = int(self.quality_var.get())
        max_size = int(self.max_size_var.get())
        do_rd = bool(self.rd_sweep_var.get())
        img_path = self.image_path

        self.btn_cancel.config(state=tk.NORMAL)
        self.progress.configure(value=0)
        self.status_var.set(f"Starter analyse ({min_bs}×{min_bs}–{max_bs}×{max_bs}, Q={quality})...")

        thread = threading.Thread(
            target=self._run_worker,
            args=(run_id, cancel_ev, img_path, quality, max_size, min_bs, max_bs, do_rd),
            daemon=True,
        )
        self._worker_thread = thread
        thread.start()

    def _run_worker(
        self,
        run_id: int,
        cancel_ev: threading.Event,
        img_path: str | None,
        quality: int,
        max_size: int,
        min_bs: int,
        max_bs: int,
        do_rd: bool,
    ):
        try:
            t0 = time.perf_counter()
            self._update_progress(run_id, 2, "Laster bilde...")
            img = load_image(img_path, max_size=max_size)
            if cancel_ev.is_set():
                return

            total_steps = 5 + (15 if do_rd else 0)
            step = 0

            self._update_progress(run_id, 5, f"Koder Baseline JPEG (Fast 8×8, Q={quality})...")
            baseline_8 = compress_image(img, quality=quality, min_block_size=8, max_block_size=8)
            step += 1
            if cancel_ev.is_set():
                return

            fixed_map = {8: baseline_8}
            for s in (4, 16, 32):
                if cancel_ev.is_set():
                    return
                self._update_progress(run_id, (step / total_steps) * 92.0, f"Koder Fast {s}×{s} (Q={quality})...")
                fixed_map[s] = compress_image(img, quality=quality, min_block_size=s, max_block_size=s)
                step += 1

            fixed_ordered = [fixed_map[s] for s in ALL_BLOCK_SIZES]

            if cancel_ev.is_set():
                return
            self._update_progress(
                run_id,
                (step / total_steps) * 92.0,
                f"Koder Adaptiv blanding ({min_bs}×{min_bs}–{max_bs}×{max_bs})...",
            )
            adaptive_main = compress_image(img, quality=quality, min_block_size=min_bs, max_block_size=max_bs)
            step += 1

            all_results = [baseline_8, fixed_map[4], fixed_map[16], fixed_map[32], adaptive_main]

            rd_data = None
            if do_rd:
                qualities = [15, 30, 50, 75, 90]
                rd_base, rd_16, rd_adap = [], [], []
                for q in qualities:
                    if cancel_ev.is_set():
                        return
                    self._update_progress(run_id, (step / total_steps) * 92.0, f"RD-kurve: Baseline 8×8 ved Q={q}...")
                    rd_base.append(compress_image(img, q, min_block_size=8, max_block_size=8))
                    step += 1

                    if cancel_ev.is_set():
                        return
                    self._update_progress(run_id, (step / total_steps) * 92.0, f"RD-kurve: Fast 16×16 ved Q={q}...")
                    rd_16.append(compress_image(img, q, min_block_size=16, max_block_size=16))
                    step += 1

                    if cancel_ev.is_set():
                        return
                    self._update_progress(run_id, (step / total_steps) * 92.0, f"RD-kurve: {adaptive_main.name} ved Q={q}...")
                    rd_adap.append(compress_image(img, q, min_block_size=min_bs, max_block_size=max_bs))
                    step += 1

                rd_data = {
                    "Baseline JPEG (Fast 8×8)": rd_base,
                    "Fast 16×16": rd_16,
                    adaptive_main.name: rd_adap,
                }

            if cancel_ev.is_set():
                return

            elapsed = time.perf_counter() - t0
            src_name = os.path.basename(img_path) if img_path else "Syntetisk testbilde"
            self.after(
                0,
                lambda: self._apply_results(
                    run_id, src_name, img, all_results, baseline_8, fixed_ordered, adaptive_main, rd_data, elapsed
                ),
            )
        except Exception as exc:
            self.after(0, lambda err=exc: self._handle_error(run_id, err))

    def _embed_figure(self, tab: ttk.Frame, key: str, fig):
        for child in tab.winfo_children():
            child.destroy()

        if fig is None:
            ttk.Label(
                tab,
                text="RD-kurve ble hoppet over. Huk av 'Beregn RD-kurve' og trykk 'Kjør analyse'.",
                padding=20,
            ).pack()
            return

        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, tab, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas_widgets[key] = (canvas, toolbar)

    def _apply_results(
        self,
        run_id: int,
        src_name: str,
        img,
        all_results,
        baseline,
        fixed_ordered,
        adaptive,
        rd_data,
        elapsed: float,
    ):
        if run_id != self._run_id:
            return

        figs = {
            "fig1_block_comparison.png": build_block_comparison_fig(all_results),
            "fig3_visual_and_quadtree.png": build_visual_and_quadtree_fig(img, baseline, adaptive),
            "fig4_fixed_sizes_overview.png": build_fixed_sizes_overview_fig(img, fixed_ordered, baseline),
        }
        if rd_data is not None:
            figs["fig2_rd_curve.png"] = build_rd_curves_fig(rd_data)

        self.current_figs = figs

        sav_pct = (1.0 - adaptive.total_bytes / max(1, baseline.total_bytes)) * 100.0
        all_ok = all(r.roundtrip_verified for r in all_results)
        b_psnr = f"{baseline.psnr_db:.2f}" if np.isfinite(baseline.psnr_db) else "∞"
        a_psnr = f"{adaptive.psnr_db:.2f}" if np.isfinite(adaptive.psnr_db) else "∞"
        pct = adaptive.y_size_area_pct

        self.kpi_vars["saving"].set(f"{sav_pct:+.1f}% ({baseline.total_bytes:,} → {adaptive.total_bytes:,} B)")
        self.kpi_vars["bpp"].set(f"{baseline.bpp:.3f} → {adaptive.bpp:.3f} bpp")
        self.kpi_vars["psnr"].set(f"{b_psnr} → {a_psnr} dB")
        self.kpi_vars["mix"].set(f"{pct[4]:.0f}% / {pct[8]:.0f}% / {pct[16]:.0f}% / {pct[32]:.0f}%")
        self.kpi_vars["verified"].set(f"{len(all_results)}/{len(all_results)} OK" if all_ok else "FEIL")

        for item in self.tree.get_children():
            self.tree.delete(item)
        for i, r in enumerate(all_results):
            sav = (1.0 - r.total_bytes / max(1, baseline.total_bytes)) * 100.0
            sav_str = "referanse" if i == 0 else f"{sav:+.2f}%"
            psnr_str = f"{r.psnr_db:.2f}" if np.isfinite(r.psnr_db) else "∞"
            p = r.y_size_area_pct
            dist_str = f"4×4: {p[4]:4.1f}% | 8×8: {p[8]:4.1f}% | 16×16: {p[16]:4.1f}% | 32×32: {p[32]:4.1f}%"
            tag = (
                ("baseline",)
                if i == 0
                else (("adaptive",) if r.is_adaptive else ())
            )
            self.tree.insert(
                "",
                tk.END,
                values=(
                    r.name,
                    f"{r.total_bytes:,}",
                    f"{r.bpp:.3f}",
                    sav_str,
                    psnr_str,
                    f"{len(r.y_block_list):,}",
                    dist_str,
                    "OK" if r.roundtrip_verified else "FEIL",
                ),
                tags=tag,
            )

        self._embed_figure(self.tab_visual, "visual", figs.get("fig3_visual_and_quadtree.png"))
        self._embed_figure(self.tab_comp, "comp", figs.get("fig1_block_comparison.png"))
        self._embed_figure(self.tab_fixed, "fixed", figs.get("fig4_fixed_sizes_overview.png"))
        self._embed_figure(self.tab_rd, "rd", figs.get("fig2_rd_curve.png"))

        self.progress.configure(value=100)
        self.status_var.set(
            f"Ferdig på {elapsed:.2f} s — {src_name} ({img.shape[1]}×{img.shape[0]}), "
            f"{adaptive.name}, Q={baseline.quality}."
        )
        self.btn_cancel.config(state=tk.DISABLED)
        self.btn_save.config(state=tk.NORMAL)

    def _handle_error(self, run_id: int, exc: Exception):
        if run_id != self._run_id:
            return
        self.progress.configure(value=0)
        self.status_var.set(f"Feil: {exc}")
        self.btn_cancel.config(state=tk.DISABLED)
        messagebox.showerror("Feil under kjøring", str(exc))

    def _save_figures(self):
        if not self.current_figs:
            return
        out_dir = filedialog.askdirectory(
            parent=self,
            title="Velg mappe for å lagre PNG-figurer",
            initialdir=os.path.dirname(os.path.abspath(__file__)),
        )
        if not out_dir:
            return
        saved = save_all_figures(self.current_figs, out_dir)
        names = "\n".join(os.path.basename(p) for p in saved)
        messagebox.showinfo("Figurer lagret", f"Lagret {len(saved)} PNG-filer i:\n{out_dir}\n\n{names}")


def launch_gui(
    image_path: str | None = None,
    quality: int = 50,
    min_block_size: int = 8,
    max_block_size: int = 32,
):
    app = AdaptiveBlockJpegGUI(
        initial_image=image_path,
        initial_quality=quality,
        initial_min_bs=min_block_size,
        initial_max_bs=max_block_size,
    )
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
