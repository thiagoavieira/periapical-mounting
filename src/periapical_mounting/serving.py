"""Checks on the exported ONNX model: parity with the PyTorch checkpoint and CPU latency.

Both need images and weights. They use the same preprocessing as training evaluation (letterbox,
bilinear resize to 224, ImageNet normalization).
"""
import collections
import time

import numpy as np

from periapical_mounting import paths
from periapical_mounting.config import load_config
from periapical_mounting.constants import SLOTS
from periapical_mounting.data import preprocess, read_csv


def _session(threads: int | None = None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    return ort.InferenceSession(str(paths.onnx_path()), options, providers=["CPUExecutionProvider"])


def onnx_parity(arch: str = "convnext_tiny", threads: int = 4) -> str:
    """Compare ONNX and PyTorch top-1 and logits on every held-out image."""
    import torch

    from periapical_mounting.model import load_checkpoint

    torch.set_num_threads(threads)
    cfg = load_config("region")
    rows = read_csv(paths.splits_dir() / "test.csv")
    model = load_checkpoint(cfg, arch, paths.checkpoint_path())
    session = _session()
    name = session.get_inputs()[0].name
    agree = correct_pt = correct_ox = 0
    max_abs = 0.0
    for r in rows:
        x = preprocess(paths.data_root() / r["path"])[None]
        with torch.no_grad():
            logits_pt = model(torch.from_numpy(x)).numpy()[0]
        logits_ox = session.run(None, {name: x})[0][0]
        max_abs = max(max_abs, float(np.max(np.abs(logits_pt - logits_ox))))
        p_pt, p_ox = int(np.argmax(logits_pt)), int(np.argmax(logits_ox))
        agree += p_pt == p_ox
        correct_pt += SLOTS[p_pt] == r["area"]
        correct_ox += SLOTS[p_ox] == r["area"]
    n = len(rows)
    return "\n".join([f"images: {n}",
                      f"same top-1 slot, ONNX vs PyTorch: {agree}/{n}",
                      f"max absolute logit difference: {max_abs:.2e}",
                      f"accuracy PyTorch: {correct_pt}/{n} = {correct_pt / n:.4f}",
                      f"accuracy ONNX:    {correct_ox}/{n} = {correct_ox / n:.4f}"])


def latency(repeats: int = 3, threads: int = 4, chunk: int = 4) -> str:
    """Wall-clock time of preprocessing plus inference for each pilot series, CPU only.

    Images go to the model in chunks of four. Network, queueing and storage are not included, so
    the figure is a lower bound of the latency of a deployed service.
    """
    rows = read_csv(paths.results_dir() / "pilot" / "pilot_rows.csv")
    images = paths.pilot_images_dir()
    by_series = collections.defaultdict(list)
    for r in rows:
        by_series[r["series_id"]].append(images / f"{r['image_id']}.jpg")
    session = _session(threads)
    name = session.get_inputs()[0].name
    first = next(iter(by_series.values()))[0]
    session.run(None, {name: np.stack([preprocess(first)] * chunk)})  # warm-up
    times, sizes, per_image = [], [], []
    for _ in range(repeats):
        for files in by_series.values():
            t0 = time.perf_counter()
            x = np.stack([preprocess(f) for f in files])
            for i in range(0, len(x), chunk):
                session.run(None, {name: x[i:i + chunk]})
            dt = time.perf_counter() - t0
            times.append(dt)
            sizes.append(len(files))
            per_image.append(dt / len(files))
    times, sizes = np.array(times), np.array(sizes)
    full = times[sizes == 14]
    return "\n".join([f"series timed: {len(times)} ({len(by_series)} series x {repeats} repeats), {threads} CPU threads",
                      f"complete series (14 images): median {np.median(full):.2f} s, max {full.max():.2f} s",
                      f"per image: median {np.median(per_image) * 1000:.0f} ms"])
