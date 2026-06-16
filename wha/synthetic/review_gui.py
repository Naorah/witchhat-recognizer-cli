from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import ImageTk

from wha.synthetic.review_actions import accept_sample, load_pending_files, load_sample, reject_and_store_sample
from wha.viz.strokes import render_sample_pil


def review_pending_gui(
    pending_dir: str | Path,
    accepted_parquet_path: str | Path,
    rejected_parquet_path: str | Path,
    move_reviewed: bool = True,
) -> dict[str, int]:
    """Graphical review UI with stroke preview and Accept / Reject buttons."""
    pending_dir = Path(pending_dir)
    accepted_parquet_path = Path(accepted_parquet_path)
    rejected_parquet_path = Path(rejected_parquet_path)
    reviewed_dir = pending_dir.parent / "reviewed"
    reviewed_dir.mkdir(parents=True, exist_ok=True)

    counts = {"accepted": 0, "rejected": 0, "skipped": 0, "previewed": 0}
    files = load_pending_files(pending_dir)
    if not files:
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo("WHA Synthetic Review", "No pending synthetic samples to review.")
        root.destroy()
        return counts

    state = {"index": 0, "closed": False}

    root = tk.Tk()
    root.title("WHA Synthetic Review")
    root.minsize(520, 620)
    root.configure(padx=12, pady=12)

    progress_var = tk.StringVar()
    sign_var = tk.StringVar()
    source_var = tk.StringVar()
    meta_var = tk.StringVar()
    counts_var = tk.StringVar()

    header = ttk.Label(root, textvariable=progress_var, font=("Segoe UI", 11, "bold"))
    header.pack(anchor="w", pady=(0, 8))

    canvas_frame = ttk.Frame(root, relief="groove", borderwidth=1)
    canvas_frame.pack(fill="both", expand=True)
    image_label = ttk.Label(canvas_frame)
    image_label.pack(expand=True, padx=8, pady=8)
    image_label.image = None  # type: ignore[attr-defined]

    info = ttk.Frame(root)
    info.pack(fill="x", pady=10)
    ttk.Label(info, textvariable=sign_var, font=("Segoe UI", 14, "bold")).pack(anchor="w")
    ttk.Label(info, textvariable=source_var).pack(anchor="w")
    ttk.Label(info, textvariable=meta_var).pack(anchor="w")
    ttk.Label(info, textvariable=counts_var).pack(anchor="w", pady=(6, 0))

    buttons = ttk.Frame(root)
    buttons.pack(fill="x", pady=(4, 0))

    def update_counts_label() -> None:
        counts_var.set(
            f"Accepted: {counts['accepted']}  |  Rejected: {counts['rejected']}  |  Remaining: {len(files) - state['index']}"
        )

    def show_current() -> None:
        path = files[state["index"]]
        sample = load_sample(path)
        pil_image = render_sample_pil(sample, size=480)
        photo = ImageTk.PhotoImage(pil_image)
        image_label.configure(image=photo)
        image_label.image = photo  # keep reference

        progress_var.set(f"Sample {state['index'] + 1} / {len(files)}")
        sign_var.set(f"Sign: {sample.get('sign', '?')}")
        source_var.set(f"Source: {sample.get('source_id', '?')}")
        meta_var.set(f"Strokes: {len(sample.get('data', []))}  ·  File: {path.name}")
        update_counts_label()

    def finish() -> None:
        if state["closed"]:
            return
        state["closed"] = True
        root.destroy()

    def advance() -> None:
        state["index"] += 1
        if state["index"] >= len(files):
            messagebox.showinfo(
                "WHA Synthetic Review",
                f"Review complete.\n\nAccepted: {counts['accepted']}\nRejected: {counts['rejected']}",
            )
            finish()
        else:
            show_current()

    def on_accept(_event=None) -> None:
        if state["closed"]:
            return
        path = files[state["index"]]
        sample = load_sample(path)
        accept_sample(path, sample, accepted_parquet_path, reviewed_dir, move_reviewed=move_reviewed)
        counts["accepted"] += 1
        advance()

    def on_reject(_event=None) -> None:
        if state["closed"]:
            return
        path = files[state["index"]]
        sample = load_sample(path)
        reject_and_store_sample(
            path, sample, rejected_parquet_path, reviewed_dir, move_reviewed=move_reviewed
        )
        counts["rejected"] += 1
        advance()

    def on_quit() -> None:
        if state["closed"]:
            return
        remaining = len(files) - state["index"]
        if remaining > 0:
            if not messagebox.askyesno("Quit review", f"Quit now? {remaining} sample(s) will remain pending."):
                return
            counts["skipped"] = remaining
        finish()

    accept_btn = ttk.Button(buttons, text="Accept", command=on_accept)
    accept_btn.pack(side="left", expand=True, fill="x", padx=(0, 6), ipady=8)
    reject_btn = ttk.Button(buttons, text="Reject", command=on_reject)
    reject_btn.pack(side="left", expand=True, fill="x", padx=(6, 0), ipady=8)

    quit_btn = ttk.Button(root, text="Quit", command=on_quit)
    quit_btn.pack(fill="x", pady=(10, 0))

    root.bind("<Return>", on_accept)
    root.bind("<a>", on_accept)
    root.bind("<A>", on_accept)
    root.bind("<r>", on_reject)
    root.bind("<R>", on_reject)
    root.bind("<Escape>", lambda _e: on_quit())
    root.protocol("WM_DELETE_WINDOW", on_quit)

    show_current()
    root.mainloop()
    return counts
