"""
VAE Training Script — Layer 3.
Trains the SMILES VAE on ZINC-250K for high-quality molecule generation.
Run from the project root:
    python scripts/train_vae.py --epochs 30 --batch_size 256
"""
import argparse
import sys
import json
import random
import zipfile
import urllib.request
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))
from backend.ml_core.molecule_generator import (
    MoleculeVAE, encode, decode, CHAR2IDX, VOCAB_SIZE, MAX_LEN
)

try:
    from rdkit import Chem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


# ── Dataset ───────────────────────────────────────────────────────────────────

ZINC_URL = "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"


def download_zinc(data_dir: Path) -> Path:
    """Download ZINC-250K SMILES dataset if not already present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "zinc_250k.csv"

    if out_path.exists():
        logger.info(f"ZINC-250K already downloaded: {out_path}")
        return out_path

    logger.info("Downloading ZINC-250K (~12 MB)…")
    try:
        urllib.request.urlretrieve(ZINC_URL, out_path)
        logger.info(f"Downloaded: {out_path}")
    except Exception as e:
        logger.error(f"Download failed: {e}")
        logger.info("Alternatively, download manually from:")
        logger.info("  https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv")
        raise

    return out_path


def load_smiles(csv_path: Path, limit: int = None) -> list[str]:
    """Load and validate SMILES from ZINC CSV."""
    smiles_list = []
    with open(csv_path) as f:
        header = f.readline()   # skip header
        for line in f:
            parts = line.strip().split(",")
            if parts:
                smi = parts[0].strip().strip('"')
                if RDKIT_AVAILABLE:
                    if Chem.MolFromSmiles(smi) is not None:
                        smiles_list.append(smi)
                else:
                    smiles_list.append(smi)
            if limit and len(smiles_list) >= limit:
                break

    logger.info(f"Loaded {len(smiles_list):,} valid SMILES from {csv_path.name}")
    return smiles_list


class SMILESDataset(Dataset):
    def __init__(self, smiles_list: list[str], max_len: int = MAX_LEN):
        self.smiles  = smiles_list
        self.max_len = max_len

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        smi    = self.smiles[idx]
        tokens = encode(smi)
        # Pad or truncate to max_len
        tokens = tokens[:self.max_len]
        tokens += [CHAR2IDX["<PAD>"]] * (self.max_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)


# ── VAE Loss ──────────────────────────────────────────────────────────────────

def vae_loss(recon_logits, target, mu, logvar, kl_weight: float = 1.0):
    """
    ELBO loss = Reconstruction loss + β * KL divergence.
    recon_logits: (B, T, V)
    target:       (B, T)
    """
    B, T, V = recon_logits.shape
    recon = F.cross_entropy(
        recon_logits.reshape(-1, V),
        target.reshape(-1),
        ignore_index=CHAR2IDX["<PAD>"],
        reduction="mean",
    )
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + kl_weight * kl, recon.item(), kl.item()


def kl_annealing(epoch: int, total_epochs: int, k: float = 10.0) -> float:
    """Cyclical KL annealing: ramps from 0 → 1 over training."""
    cycle_len = total_epochs // 4
    pos = epoch % cycle_len
    return min(1.0, pos / (cycle_len / 2))


# ── Validity Checker ──────────────────────────────────────────────────────────

@torch.no_grad()
def compute_validity(model: MoleculeVAE, n: int = 200, device="cpu") -> float:
    """Sample n molecules from prior and compute % chemically valid."""
    model.eval()
    valid = 0
    for _ in range(n):
        z = torch.randn(1, model.latent_dim).to(device)
        smi = model.decode_latent(z, temperature=1.0)
        if RDKIT_AVAILABLE and smi and Chem.MolFromSmiles(smi):
            valid += 1
        elif not RDKIT_AVAILABLE and smi:
            valid += 1
    return valid / n


# ── Training Loop ─────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    data_dir  = Path(args.data_dir)
    zinc_path = download_zinc(data_dir)
    smiles    = load_smiles(zinc_path, limit=args.limit)
    random.shuffle(smiles)

    split      = int(len(smiles) * 0.9)
    train_smi  = smiles[:split]
    val_smi    = smiles[split:]

    train_ds = SMILESDataset(train_smi)
    val_ds   = SMILESDataset(val_smi)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    logger.info(f"Train: {len(train_smi):,} | Val: {len(val_smi):,}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model     = MoleculeVAE(latent_dim=args.latent_dim).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"VAE parameters: {n_params:,}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        kl_w = kl_annealing(epoch, args.epochs)

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_losses = []
        for batch in train_dl:
            batch = batch.to(device)
            src   = batch[:, :-1]     # input (without last token)
            tgt   = batch[:, 1:]      # target (shifted by 1)

            recon_logits, mu, logvar = model(src, target=tgt)
            loss, recon_l, kl_l = vae_loss(recon_logits, tgt, mu, logvar, kl_weight=kl_w)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_dl:
                batch = batch.to(device)
                src   = batch[:, :-1]
                tgt   = batch[:, 1:]
                recon_logits, mu, logvar = model(src, target=None, teacher_forcing=0.0)
                loss, _, _ = vae_loss(recon_logits, tgt, mu, logvar, kl_weight=kl_w)
                val_losses.append(loss.item())

        train_l = np.mean(train_losses)
        val_l   = np.mean(val_losses)
        scheduler.step()

        # ── Checkpoint ────────────────────────────────────────────────────────
        if val_l < best_val_loss:
            best_val_loss = val_l
            torch.save(model.state_dict(), out_dir / "vae_best.pt")

        # ── Validity check (every 5 epochs) ───────────────────────────────────
        validity = None
        if epoch % 5 == 0:
            validity = compute_validity(model, n=100, device=device)
            logger.info(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"Train: {train_l:.4f} | Val: {val_l:.4f} | "
                f"KL-w: {kl_w:.3f} | Validity: {validity:.1%}"
            )
        else:
            if epoch % 1 == 0:
                logger.info(
                    f"Epoch {epoch:03d}/{args.epochs} | "
                    f"Train: {train_l:.4f} | Val: {val_l:.4f} | "
                    f"KL-w: {kl_w:.3f}"
                )

        history.append({
            "epoch": epoch, "train_loss": train_l,
            "val_loss": val_l, "kl_weight": kl_w,
            "validity": validity,
        })

    # ── Save final ────────────────────────────────────────────────────────────
    torch.save(model.state_dict(), out_dir / "vae_final.pt")
    with open(out_dir / "vae_history.json", "w") as f:
        json.dump({
            "best_val_loss": best_val_loss,
            "epochs":        args.epochs,
            "latent_dim":    args.latent_dim,
            "trained_at":    datetime.utcnow().isoformat(),
            "history":       history,
        }, f, indent=2)

    logger.info(f"\nBest Val Loss: {best_val_loss:.4f}")
    logger.info(f"Checkpoints saved to: {out_dir}")
    logger.info("VAE training complete ✅")
    logger.info(f"To use in pipeline: set MODEL_CHECKPOINT_DIR={out_dir} in .env")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train SMILES VAE on ZINC-250K")
    parser.add_argument("--epochs",     default=30,    type=int,   help="Training epochs")
    parser.add_argument("--batch_size", default=256,   type=int,   help="Batch size")
    parser.add_argument("--lr",         default=1e-3,  type=float, help="Learning rate")
    parser.add_argument("--latent_dim", default=256,   type=int,   help="VAE latent dimension")
    parser.add_argument("--limit",      default=50000, type=int,   help="Max SMILES to use (None=all 250K)")
    parser.add_argument("--data_dir",   default="data",            help="Where to save ZINC dataset")
    parser.add_argument("--out_dir",    default="checkpoints",     help="Where to save checkpoints")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
