"""Обучение CRNN + CTC.

    python -m src.training.train_crnn                          # полное обучение (GPU, если есть)
    python -m src.training.train_crnn --epochs 1 --limit-train 2000 --limit-val 300 --device cpu   # короткий прогон на CPU

Валидация каждую эпоху: CER/WER (greedy) на val; early stopping по val CER; лучший чекпойнт →
models/crnn_best.pt, журнал → models/training_log.csv. Тестовая выборка здесь НЕ используется.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import get_device, load_alphabet, load_config, resolve, set_seed
from src.eval.metrics import cer, wer
from src.pipeline.decode import greedy_decode
from src.training.crnn_model import CRNN, count_params
from src.training.dataset import BucketSampler, CharCodec, LineDataset, collate


@torch.no_grad()
def evaluate(model: CRNN, loader: DataLoader, codec: CharCodec, device: str, ctc: nn.CTCLoss) -> dict:
    model.eval()
    refs, hyps, losses = [], [], []
    for x, widths, targets, lengths, texts, ids in loader:
        x = x.to(device)
        logits = model(x).float()
        lp = logits.log_softmax(2)
        out_len = CRNN.output_lengths(widths)
        losses.append(float(ctc(lp, targets, out_len, lengths)))
        lp = lp.cpu().numpy()
        for b in range(lp.shape[1]):
            ids_, _ = greedy_decode(lp[: out_len[b], b])
            hyps.append(codec.decode(ids_))
        refs += texts
    id2src = {r["id"]: r["source"] for r in loader.dataset.recs}
    return {"loss": float(np.mean(losses)), "cer": cer(refs, hyps), "wer": wer(refs, hyps),
            "refs": refs, "hyps": hyps, "_id2src": id2src}


def eval_by_source(model, loader, codec, device, ctc) -> dict:
    model.eval()
    res = {"all": evaluate(model, loader, codec, device, ctc)}
    # CER отдельно по источникам
    order_ids = []
    for _, _, _, _, _, ids in loader:
        order_ids += ids
    id2src = res["all"]["_id2src"]
    for src in sorted(set(id2src.values())):
        idx = [i for i, rid in enumerate(order_ids) if id2src[rid] == src]
        res[src] = {"cer": cer([res["all"]["refs"][i] for i in idx], [res["all"]["hyps"][i] for i in idx])}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init", default=None, help="инициализировать веса из чекпойнта (дообучение), счётчики с нуля")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    seed = set_seed(args.seed)
    device = get_device(args.device)
    rc = cfg["recognize"]["crnn"]
    out_path = resolve(args.out or rc["checkpoint"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.parent / "training_log.csv"

    alphabet = load_alphabet()
    codec = CharCodec(alphabet)
    H, MAXW = cfg["data"]["line_height"], cfg["data"]["max_line_width"]
    splits = resolve(cfg["paths"]["splits"])
    train_ds = LineDataset(splits / "train.jsonl", codec, H, MAXW, train=True, seed=seed, limit=args.limit_train)
    val_ds = LineDataset(splits / "val.jsonl", codec, H, MAXW, train=False, seed=seed, limit=args.limit_val)
    train_dl = DataLoader(train_ds, batch_sampler=BucketSampler(train_ds.approx_w, args.batch_size, True, seed),
                          collate_fn=collate, num_workers=args.workers, persistent_workers=args.workers > 0,
                          pin_memory=device == "cuda")
    val_dl = DataLoader(val_ds, batch_sampler=BucketSampler(val_ds.approx_w, args.batch_size, False, seed),
                        collate_fn=collate, num_workers=args.workers)

    if device == "cuda":
        # переполнение памяти → явная ошибка OOM, а не «тихий» откат в системную память (WDDM)
        torch.cuda.set_per_process_memory_fraction(0.92)
    model = CRNN(codec.n_classes, rc["hidden"], rc["lstm_layers"], rc["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    start_epoch, best_cer, bad = 1, float("inf"), 0
    if args.init:
        ck0 = torch.load(resolve(args.init), map_location=device, weights_only=False)
        model.load_state_dict(ck0["model"])
        print(f"веса инициализированы из {args.init} (эпоха {ck0['epoch']}, val CER {ck0['val_cer']:.4f} на старой валидации)")
    if args.resume:
        ck = torch.load(resolve(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_epoch, best_cer = ck["epoch"] + 1, ck["val_cer"]

    hparams = {"hidden": rc["hidden"], "lstm_layers": rc["lstm_layers"], "dropout": rc["dropout"], "lr": args.lr,
               "batch_size": args.batch_size, "line_height": H, "max_width": MAXW, "optimizer": "AdamW(wd=1e-4)",
               "scheduler": "ReduceLROnPlateau(0.5, patience=2)", "amp": device == "cuda", "seed": seed,
               "init_from": args.init, "train_sources": sorted({r["source"] for r in train_ds.recs})}
    print(f"device={device} params={count_params(model):,} train={len(train_ds)} val={len(val_ds)} classes={codec.n_classes}")
    new_log = not log_path.exists() or args.resume is None
    with open(log_path, "w" if new_log else "a", newline="", encoding="utf-8") as f:
        if new_log:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_cer", "val_wer", "val_cer_notebooks",
                                    "val_cer_synth", "val_cer_kohtd", "lr", "epoch_time_s", "timestamp"])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for step, (x, widths, targets, lengths, _, _) in enumerate(train_dl):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(x)
            lp = logits.float().log_softmax(2)
            loss = ctc(lp, targets, CRNN.output_lengths(widths), lengths)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss))
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_dl)} loss {np.mean(losses[-200:]):.3f}", flush=True)
        ev = eval_by_source(model, val_dl, codec, device, ctc)
        val_cer = ev["all"]["cer"]
        sched.step(val_cer)
        lr = opt.param_groups[0]["lr"]
        dt = time.time() - t0
        row = [epoch, round(float(np.mean(losses)), 4), round(ev["all"]["loss"], 4), round(val_cer, 4),
               round(ev["all"]["wer"], 4), round(ev.get("school_notebooks_ru", {}).get("cer", float("nan")), 4),
               round(ev.get("synthetic_kk", {}).get("cer", float("nan")), 4),
               round(ev.get("kohtd", {}).get("cer", float("nan")), 4), lr, round(dt, 1),
               datetime.now().isoformat(timespec="seconds")]
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        print(f"epoch {epoch}: train_loss {row[1]} val_loss {row[2]} val_CER {row[3]} val_WER {row[4]} "
              f"(notebooks {row[5]}, synth {row[6]}, kohtd {row[7]}) lr {lr:.2e} {dt:.0f}s", flush=True)
        for r, h in list(zip(ev["all"]["refs"], ev["all"]["hyps"]))[:3]:
            print(f"    ref: {r}\n    hyp: {h}")
        if val_cer < best_cer:
            best_cer, bad = val_cer, 0
            ck = {"model": model.state_dict(), "alphabet": alphabet, "hparams": hparams, "epoch": epoch,
                  "val_cer": val_cer, "val_wer": ev["all"]["wer"], "date": datetime.now().isoformat(timespec="seconds"),
                  "train_size": len(train_ds), "val_size": len(val_ds), "arch": "CRNN(VGG-BN + 2xBiLSTM) + CTC"}
            torch.save(ck, out_path)
            sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:12]
            json.dump({k: v for k, v in ck.items() if k != "model"} | {"sha256_12": sha, "params": count_params(model)},
                      open(out_path.with_suffix(".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"  ✓ новый лучший чекпойнт {out_path.name} (val CER {val_cer:.4f}, sha {sha})")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping: val CER не улучшается {args.patience} эпох")
                break
    print(f"готово. лучший val CER = {best_cer:.4f}")


if __name__ == "__main__":
    main()
