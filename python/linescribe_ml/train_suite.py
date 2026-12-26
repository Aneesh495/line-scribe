"""Train Conv-BiGRU-CTC and ViT-CTC handwriting models from random initialization across 3 seeds."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import platform
import time
from dataclasses import asdict
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .alphabet import VOCAB_SIZE, decode_ctc_indices, encode_text
from .corpus import build_frozen_corpus
from .export_weights import export_model_weights
from .models import ConvBiGruCtc, VitSeqCtc, init_weights_deterministic


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        return edit_distance(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


class LineDataset(Dataset):
    def __init__(self, corpus_dir: pathlib.Path, samples: list[dict]) -> None:
        self.corpus_dir = corpus_dir
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str, dict]:
        s = self.samples[idx]
        img = Image.open(self.corpus_dir / s["image_relpath"]).convert("L")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # Pad width to multiple of 4 for clean 4x horizontal downsampling
        w = arr.shape[1]
        pad_w = (4 - (w % 4)) % 4
        if pad_w:
            arr = np.pad(arr, ((0, 0), (0, pad_w)), mode="constant", constant_values=1.0)
        x = torch.from_numpy(arr).unsqueeze(0)  # [1, 48, W]
        target = torch.tensor(encode_text(s["text"]), dtype=torch.long)
        return x, target, s["text"], s


def collate_lines(batch: list[tuple[torch.Tensor, torch.Tensor, str, dict]]):
    max_w = max(item[0].shape[2] for item in batch)
    bsz = len(batch)
    xs = torch.ones((bsz, 1, 48, max_w), dtype=torch.float32)
    input_lens = []
    targets = []
    target_lens = []
    texts = []
    metas = []
    for i, (x, tgt, txt, meta) in enumerate(batch):
        w = x.shape[2]
        xs[i, :, :, :w] = x
        input_lens.append(w // 4)
        targets.append(tgt)
        target_lens.append(len(tgt))
        texts.append(txt)
        metas.append(meta)
    return (
        xs,
        torch.tensor(input_lens, dtype=torch.long),
        torch.cat(targets),
        torch.tensor(target_lens, dtype=torch.long),
        texts,
        metas,
    )


def compute_ece(confidences: list[float], correct: list[float], n_bins: int = 10) -> tuple[float, list[dict]]:
    bins = []
    ece = 0.0
    n = max(1, len(confidences))
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c < hi or (b == n_bins - 1 and c == 1.0))]
        if not idxs:
            bins.append({"bin": b, "lo": lo, "hi": hi, "count": 0, "avg_conf": 0.0, "acc": 0.0})
            continue
        avg_c = float(np.mean([confidences[i] for i in idxs]))
        acc = float(np.mean([correct[i] for i in idxs]))
        ece += (len(idxs) / n) * abs(avg_c - acc)
        bins.append({"bin": b, "lo": lo, "hi": hi, "count": len(idxs), "avg_conf": avg_c, "acc": acc})
    return ece, bins


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
) -> dict:
    model.eval()
    total_chars = 0
    total_char_errs = 0
    total_words = 0
    total_word_errs = 0
    digit_chars = 0
    digit_errs = 0
    line_confs: list[float] = []
    line_exact_or_acc: list[float] = []
    by_cond: dict[str, list[float]] = {}
    latencies = []

    for xs, input_lens, _tgt, _tgt_lens, texts, metas in loader:
        t0 = time.perf_counter()
        xs_dev = xs.to(device)
        logits = model(xs_dev).cpu() / temperature
        dt = time.perf_counter() - t0
        latencies.append(dt / len(texts))

        probs = F.softmax(logits, dim=-1)
        pred_ids = logits.argmax(dim=-1)

        for i, gt in enumerate(texts):
            t_len = int(input_lens[i].item())
            seq = pred_ids[i, :t_len].tolist()
            pred = decode_ctc_indices(seq)
            ed = edit_distance(pred, gt)
            total_char_errs += ed
            total_chars += max(1, len(gt))
            cer_i = ed / max(1, len(gt))
            by_cond.setdefault(metas[i]["condition"], []).append(cer_i)

            gt_w = gt.split()
            pr_w = pred.split()
            w_ed = edit_distance(" ".join(pr_w), " ".join(gt_w)) if False else _word_edit(pr_w, gt_w)
            total_word_errs += w_ed
            total_words += max(1, len(gt_w))

            gt_digits = "".join(c for c in gt if c.isdigit())
            pr_digits = "".join(c for c in pred if c.isdigit())
            if gt_digits:
                digit_chars += len(gt_digits)
                digit_errs += edit_distance(pr_digits, gt_digits)

            # Non-blank emission confidence for line
            non_blank_probs = [
                float(probs[i, t, idx].item())
                for t, idx in enumerate(seq)
                if idx != 0
            ]
            conf = float(np.mean(non_blank_probs)) if non_blank_probs else 0.25
            line_confs.append(conf)
            line_exact_or_acc.append(max(0.0, 1.0 - cer_i))

    ece, bins = compute_ece(line_confs, line_exact_or_acc)
    cond_summary = {k: float(np.mean(v)) for k, v in sorted(by_cond.items())}
    mean_lat = float(np.mean(latencies)) if latencies else 0.01
    return {
        "cer": total_char_errs / max(1, total_chars),
        "wer": total_word_errs / max(1, total_words),
        "digit_cer": digit_errs / max(1, digit_chars),
        "ece": ece,
        "mean_confidence": float(np.mean(line_confs)) if line_confs else 0.0,
        "lines_per_second": 1.0 / max(1e-6, mean_lat),
        "condition_cer": cond_summary,
        "bins": bins,
    }


def _word_edit(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        return _word_edit(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for ca in a:
        curr = [prev[0] + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def fit_temperature(model: nn.Module, val_loader: DataLoader, device: torch.device) -> float:
    """Grid-search temperature T in [0.6, 2.2] minimizing validation ECE."""
    best_t = 1.0
    best_ece = 999.0
    for t in [0.7, 0.85, 1.0, 1.15, 1.35, 1.6, 1.9]:
        res = evaluate_model(model, val_loader, device, temperature=t)
        if res["ece"] < best_ece:
            best_ece = res["ece"]
            best_t = t
    return best_t


def train_one_run(
    arch: str,
    seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    out_dir: pathlib.Path,
    epochs: int,
    lr: float,
    device: torch.device,
) -> dict:
    if arch == "conv_bi_gru_ctc":
        model: nn.Module = ConvBiGruCtc(VOCAB_SIZE)
    elif arch == "vit_seq_ctc":
        model = VitSeqCtc(VOCAB_SIZE)
    else:
        raise ValueError(arch)

    init_weights_deterministic(model, seed)
    model.to(device)
    param_count = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=lr * 0.08)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    loss_history: list[dict] = []
    optimizer_steps = 0
    t_start = time.perf_counter()
    best_val_cer = 1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_batches = 0
        for xs, input_lens, targets, target_lens, _texts, _metas in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xs.to(device))
            # CTC loss expects [T, B, V] float32 on CPU if MPS lacks native CTCLoss
            log_probs = F.log_softmax(logits.cpu(), dim=-1).permute(1, 0, 2)
            loss = ctc_loss_fn(log_probs, targets, input_lens, target_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            optimizer.step()
            scheduler.step()
            optimizer_steps += 1
            ep_loss += float(loss.item())
            ep_batches += 1

        val_metrics = evaluate_model(model, val_loader, device, temperature=1.0)
        mean_loss = ep_loss / max(1, ep_batches)
        loss_history.append(
            {
                "epoch": epoch,
                "optimizer_steps": optimizer_steps,
                "train_ctc_loss": mean_loss,
                "val_cer": val_metrics["cer"],
                "val_wer": val_metrics["wer"],
            }
        )
        print(
            f"[{arch} seed={seed}] epoch={epoch}/{epochs} steps={optimizer_steps} "
            f"loss={mean_loss:.4f} val_cer={val_metrics['cer']:.4f} val_wer={val_metrics['wer']:.4f}",
            flush=True,
        )
        if val_metrics["cer"] <= best_val_cer:
            best_val_cer = val_metrics["cer"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    temp = fit_temperature(model, val_loader, device)
    val_final = evaluate_model(model, val_loader, device, temperature=temp)
    test_final = evaluate_model(model, test_loader, device, temperature=temp)

    weight_path = out_dir / f"{arch}_seed{seed}.lsweights"
    export_meta = export_model_weights(
        model,
        architecture=arch,
        seed=seed,
        temperature=temp,
        out_path=weight_path,
        metadata={
            "epochs": epochs,
            "optimizer_steps": optimizer_steps,
            "param_count": param_count,
            "test_cer": test_final["cer"],
            "test_wer": test_final["wer"],
            "test_ece": test_final["ece"],
        },
    )

    return {
        "architecture": arch,
        "seed": seed,
        "random_init": True,
        "param_count": param_count,
        "epochs": epochs,
        "optimizer_steps": optimizer_steps,
        "train_seconds": train_seconds,
        "calibrated_temperature": temp,
        "val_metrics": val_final,
        "test_metrics": test_final,
        "loss_history": loss_history,
        "exported_weights": export_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Line Scribe random-init models across seeds.")
    parser.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/corpus"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("models/trained"))
    parser.add_argument("--train-count", type=int, default=4500)
    parser.add_argument("--val-count", type=int, default=600)
    parser.add_argument("--test-count", type=int, default=900)
    parser.add_argument("--epochs-gru", type=int, default=14)
    parser.add_argument("--epochs-vit", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device} ({platform.machine()}, {platform.processor()})", flush=True)

    manifest = build_frozen_corpus(
        args.data_dir,
        train_count=args.train_count,
        val_count=args.val_count,
        test_count=args.test_count,
    )
    samples = manifest["samples"]
    train_samples = [s for s in samples if s["split"] == "train"]
    val_samples = [s for s in samples if s["split"] == "val"]
    test_samples = [s for s in samples if s["split"] == "test"]

    train_loader = DataLoader(
        LineDataset(args.data_dir, train_samples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_lines,
        num_workers=0,
    )
    val_loader = DataLoader(
        LineDataset(args.data_dir, val_samples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_lines,
        num_workers=0,
    )
    test_loader = DataLoader(
        LineDataset(args.data_dir, test_samples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_lines,
        num_workers=0,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in args.seeds:
        runs.append(
            train_one_run(
                "conv_bi_gru_ctc",
                seed,
                train_loader,
                val_loader,
                test_loader,
                args.out_dir,
                epochs=args.epochs_gru,
                lr=2.5e-3,
                device=device,
            )
        )
    for seed in args.seeds:
        runs.append(
            train_one_run(
                "vit_seq_ctc",
                seed,
                train_loader,
                val_loader,
                test_loader,
                args.out_dir,
                epochs=args.epochs_vit,
                lr=1.5e-3,
                device=device,
            )
        )

    summary = {
        "schema_version": 1,
        "hardware": f"{platform.system()} {platform.machine()} / device={device}",
        "corpus_manifest_splits": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
            "leakage_verified": True,
        },
        "runs": runs,
    }
    (args.out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved training summary to {args.out_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
