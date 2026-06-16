from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import pandas as pd
from PIL import ImageTk

from wha.curate.parquet_ops import (
    load_rejected_review_queue,
    load_valid_review_queue,
    move_valid_to_invalid,
    restore_invalid_to_valid,
    row_to_sample,
)
from wha.viz.strokes import render_sample_pil


def review_valid_gui(
    source_parquet: str | Path,
    rejected_parquet: str | Path,
    excluded_parquet: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Browse valid samples; reject moves them to rejected + excluded overlays."""
    df = load_valid_review_queue(source_parquet, excluded_parquet, max_samples=max_samples, seed=seed)
    return _run_review_loop(
        df=df,
        title="WHA Curate — Valid dataset",
        keep_label="Keep valid",
        move_label="Mark invalid",
        on_keep=lambda _row: None,
        on_move=lambda row: move_valid_to_invalid(row, rejected_parquet, excluded_parquet),
        counts_keys=("kept", "moved_invalid"),
    )


def review_rejected_gui(
    rejected_parquet: str | Path,
    restored_parquet: str | Path,
    excluded_parquet: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Browse rejected samples; restore moves them back to the valid pool."""
    df = load_rejected_review_queue(rejected_parquet, max_samples=max_samples, seed=seed)
    return _run_review_loop(
        df=df,
        title="WHA Curate — Rejected / invalid",
        keep_label="Keep rejected",
        move_label="Restore valid",
        on_keep=lambda _row: None,
        on_move=lambda row: restore_invalid_to_valid(row, rejected_parquet, restored_parquet, excluded_parquet),
        counts_keys=("kept_rejected", "restored_valid"),
    )


def _run_review_loop(
    df: pd.DataFrame,
    title: str,
    keep_label: str,
    move_label: str,
    on_keep,
    on_move,
    counts_keys: tuple[str, str],
) -> dict[str, int]:
    keep_key, move_key = counts_keys
    counts = {keep_key: 0, move_key: 0, "skipped": 0}
    if df.empty:
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo(title, "No samples to review.")
        root.destroy()
        return counts

    state = {"index": 0, "closed": False}
    root = tk.Tk()
    root.title(title)
    root.minsize(520, 620)
    root.configure(padx=12, pady=12)

    progress_var = tk.StringVar()
    sign_var = tk.StringVar()
    meta_var = tk.StringVar()
    counts_var = tk.StringVar()

    ttk.Label(root, textvariable=progress_var, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))
    canvas_frame = ttk.Frame(root, relief="groove", borderwidth=1)
    canvas_frame.pack(fill="both", expand=True)
    image_label = ttk.Label(canvas_frame)
    image_label.pack(expand=True, padx=8, pady=8)
    image_label.image = None  # type: ignore[attr-defined]

    info = ttk.Frame(root)
    info.pack(fill="x", pady=10)
    ttk.Label(info, textvariable=sign_var, font=("Segoe UI", 14, "bold")).pack(anchor="w")
    ttk.Label(info, textvariable=meta_var).pack(anchor="w")
    ttk.Label(info, textvariable=counts_var).pack(anchor="w", pady=(6, 0))

    buttons = ttk.Frame(root)
    buttons.pack(fill="x", pady=(4, 0))

    def update_counts_label() -> None:
        counts_var.set(
            f"{keep_label}: {counts[keep_key]}  |  {move_label}: {counts[move_key]}  |  "
            f"Remaining: {len(df) - state['index']}"
        )

    def show_current() -> None:
        row = df.iloc[state["index"]]
        sample = row_to_sample(row)
        photo = ImageTk.PhotoImage(render_sample_pil(sample, size=480))
        image_label.configure(image=photo)
        image_label.image = photo
        progress_var.set(f"Sample {state['index'] + 1} / {len(df)}")
        sign_var.set(f"Sign: {sample.get('sign', '?')}")
        meta_var.set(f"ID: {sample.get('id', '?')}  ·  Strokes: {len(sample.get('data', []))}")
        update_counts_label()

    def finish() -> None:
        if state["closed"]:
            return
        state["closed"] = True
        root.destroy()

    def advance() -> None:
        state["index"] += 1
        if state["index"] >= len(df):
            messagebox.showinfo(title, f"Review complete.\n\n{keep_label}: {counts[keep_key]}\n{move_label}: {counts[move_key]}")
            finish()
        else:
            show_current()

    def on_keep_action(_event=None) -> None:
        if state["closed"]:
            return
        on_keep(df.iloc[state["index"]])
        counts[keep_key] += 1
        advance()

    def on_move_action(_event=None) -> None:
        if state["closed"]:
            return
        on_move(df.iloc[state["index"]])
        counts[move_key] += 1
        advance()

    def on_quit() -> None:
        if state["closed"]:
            return
        remaining = len(df) - state["index"]
        if remaining > 0 and not messagebox.askyesno("Quit review", f"Quit now? {remaining} sample(s) remain."):
            return
        counts["skipped"] = remaining
        finish()

    ttk.Button(buttons, text=keep_label, command=on_keep_action).pack(side="left", expand=True, fill="x", padx=(0, 6), ipady=8)
    ttk.Button(buttons, text=move_label, command=on_move_action).pack(side="left", expand=True, fill="x", padx=(6, 0), ipady=8)
    ttk.Button(root, text="Quit", command=on_quit).pack(fill="x", pady=(10, 0))

    root.bind("<Return>", on_keep_action)
    root.bind("<a>", on_keep_action)
    root.bind("<A>", on_keep_action)
    root.bind("<r>", on_move_action)
    root.bind("<R>", on_move_action)
    root.bind("<Escape>", lambda _e: on_quit())
    root.protocol("WM_DELETE_WINDOW", on_quit)

    show_current()
    root.mainloop()
    return counts
