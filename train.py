import os
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import average_precision_score, confusion_matrix
from dotenv import load_dotenv

# Importiere dein Dataset und deine Modellarchitektur aus deinen lokalen Modulen
from dataset import SDOFlareDataset
from model import SolarFlareNet


def compute_tss(
    y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.5
) -> dict:
    """
    Berechnet True Skill Statistic (TSS = TPR - FPR) und Heidke Skill Score (HSS).
    """
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tss = tpr - fpr

    # Heidke Skill Score (ebenfalls Standard in der Weltraumwetter-Forschung)
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = (2.0 * (tp * tn - fn * fp) / denom) if denom > 0 else 0.0

    return {"tss": tss, "hss": hss, "tpr": tpr, "fpr": fpr}


def find_best_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, dict]:
    """
    Sucht auf dem Validierungsset den Wahrscheinlichkeits-Threshold mit dem höchsten TSS.
    """
    best_thresh = 0.5
    best_metrics = {"tss": -1.0}

    for thresh in np.linspace(0.1, 0.9, 81):
        metrics = compute_tss(y_true, y_probs, threshold=float(thresh))
        if metrics["tss"] > best_metrics["tss"]:
            best_metrics = metrics
            best_thresh = float(thresh)

    return best_thresh, best_metrics


def save_checkpoint(
    state: dict, checkpoint_dir: str, epoch: int, is_best: bool, keep_last_n: int = 2
):
    """
    Speichert den aktuellen Checkpoint auf Google Drive, sichert das beste Modell
    separat und löscht ältere Checkpoints, um Speicherplatz zu sparen.
    """
    ckpt_path = os.path.join(checkpoint_dir, f"ckpt_epoch_{epoch:03d}.pt")
    torch.save(state, ckpt_path)

    if is_best:
        best_path = os.path.join(checkpoint_dir, "best_model.pt")
        torch.save(state, best_path)

    # Ältere reguläre Checkpoints aufräumen
    all_ckpts = sorted(glob.glob(os.path.join(checkpoint_dir, "ckpt_epoch_*.pt")))
    if len(all_ckpts) > keep_last_n:
        for old_ckpt in all_ckpts[:-keep_last_n]:
            os.remove(old_ckpt)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
) -> float:
    model.train()
    running_loss = 0.0

    for videos, labels in loader:
        videos = videos.to(device, non_blocking=True)  # [B, T, C, H, W]
        labels = labels.to(device, non_blocking=True)  # [B]

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(videos).squeeze(-1)
            loss = criterion(logits, labels)

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            # BF16 benötigt keinen GradScaler
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        running_loss += loss.item() * videos.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[float, float, float, dict]:
    model.eval()
    running_loss = 0.0
    all_probs = []
    all_labels = []

    for videos, labels in loader:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(videos).squeeze(-1)
            loss = criterion(logits, labels)

        probs = torch.sigmoid(logits).float().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy())
        running_loss += loss.item() * videos.size(0)

    y_probs = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels).astype(int)

    val_loss = running_loss / len(loader.dataset)
    pr_auc = average_precision_score(y_true, y_probs)
    best_thresh, metrics = find_best_threshold(y_true, y_probs)

    return val_loss, pr_auc, best_thresh, metrics


def main():
    parser = argparse.ArgumentParser(description="Solar Flare Forecasting Training")
    parser.add_argument(
        "--data_path", type=str, required=True, help="Pfad zur lokalen .h5 Datei"
    )
    parser.add_argument(
        "--index_csv", type=str, required=True, help="Pfad zur aligned_samples.csv"
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, required=True, help="Zielordner auf Google Drive"
    )
    parser.add_argument(
        "--env_file",
        type=str,
        default="/content/drive/MyDrive/solar_flare_project/.env",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--precision", type=str, default="bf16", choices=["bf16", "fp16"]
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Pfad zum Checkpoint für Fortsetzung",
    )
    args = parser.parse_args()

    # 1. Optionale .env-Datei von Google Drive laden
    if os.path.exists(args.env_file):
        load_dotenv(args.env_file)
        print(f"Umgebungsvariablen geladen aus: {args.env_file}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Precision-Setup (BF16 auf A100/L4, automatischer Fallback auf FP16 bei T4)
    if args.precision == "bf16" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
        print("Nutze bfloat16 (BF16) Mixed Precision.")
    else:
        amp_dtype = torch.float16
        use_scaler = True
        print("Nutze float16 (FP16) Mixed Precision mit GradScaler.")

    # 2. Daten & DataLoader initialisieren
    df = pd.read_csv(args.index_csv, converters={"seq_times": pd.eval})
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    channels = ["HMI_Bx", "AIA_94", "AIA_131", "AIA_171"]
    train_dataset = SDOFlareDataset(args.data_path, train_df, channels, augment=True)
    val_dataset = SDOFlareDataset(args.data_path, val_df, channels, augment=False)

    # WeightedRandomSampler gegen starkes Klassen-Ungleichgewicht (~25% positive Samples pro Batch)
    labels = train_df["label"].values
    pos_count = np.sum(labels == 1)
    neg_count = np.sum(labels == 0)
    sample_weights = np.where(labels == 1, 0.25 / pos_count, 0.75 / neg_count)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(train_dataset),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    # 3. Modell, Loss, Optimizer & Scheduler
    model = SolarFlareNet(in_channels=len(channels), num_frames=12).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_tss = -1.0

    # 4. Optional: Checkpoint wiederherstellen
    if args.resume_from and os.path.exists(args.resume_from):
        ckpt = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_tss = ckpt.get("best_tss", -1.0)
        print(
            f"Checkpoint geladen (Epoche {ckpt['epoch']}). Fahre fort ab Epoche {start_epoch}."
        )

    # TensorBoard Writer direkt auf Google Drive
    log_dir = os.path.join(os.path.dirname(args.checkpoint_dir), "logs")
    writer = SummaryWriter(log_dir=log_dir)

    # 5. Training Loop
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            amp_dtype,
            use_scaler,
        )
        val_loss, pr_auc, best_thresh, val_metrics = evaluate(
            model, val_loader, criterion, device, amp_dtype
        )
        scheduler.step()

        curr_tss = val_metrics["tss"]
        is_best = curr_tss > best_tss
        if is_best:
            best_tss = curr_tss

        print(
            f"Epoche {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"PR-AUC: {pr_auc:.4f} | TSS: {curr_tss:.4f} (Thresh: {best_thresh:.2f}) | "
            f"HSS: {val_metrics['hss']:.4f}"
        )

        # TensorBoard Logging
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Metrics/PR_AUC", pr_auc, epoch)
        writer.add_scalar("Metrics/TSS", curr_tss, epoch)
        writer.add_scalar("Metrics/HSS", val_metrics["hss"], epoch)
        writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

        # Checkpoint auf Google Drive sichern
        save_checkpoint(
            state={
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_tss": best_tss,
                "best_threshold": best_thresh,
            },
            checkpoint_dir=args.checkpoint_dir,
            epoch=epoch,
            is_best=is_best,
        )

    writer.close()
    print(f"Training beendet. Bester Validierungs-TSS: {best_tss:.4f}")


if __name__ == "__main__":
    main()
