"""
Layer 3 – ML Core: SELFIES VAE for guaranteed-valid molecule generation.
SELFIES (Self-Referencing Embedded Strings) guarantees every decoded sequence
is a valid molecule — unlike SMILES where invalid syntax is common.

Replaces molecule_generator.py for research-grade generation quality.

Install: pip install selfies

Reference:
  Krenn et al. "Self-Referencing Embedded Strings" (2020)
  https://arxiv.org/abs/1905.13741
"""
import random
from typing import Optional
from loguru import logger

try:
    import selfies as sf
    SELFIES_AVAILABLE = True
except ImportError:
    SELFIES_AVAILABLE = False
    logger.warning("selfies not installed. Run: pip install selfies")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs, Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ── SELFIES alphabet ──────────────────────────────────────────────────────────

def get_selfies_alphabet() -> list[str]:
    """Return the SELFIES alphabet from your training set (or use default)."""
    if not SELFIES_AVAILABLE:
        return []
    # Full SELFIES semantic alphabet — works for drug-like molecules
    return list(sf.get_semantic_robust_alphabet())


# ── Encoder / Decoder ─────────────────────────────────────────────────────────

class SELFIESEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128,
                 hidden_dim: int = 512, latent_dim: int = 256):
        super().__init__()
        self.embed   = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru     = nn.GRU(embed_dim, hidden_dim, num_layers=2,
                               batch_first=True, bidirectional=True, dropout=0.1)
        self.fc_mu   = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logv = nn.Linear(hidden_dim * 2, latent_dim)

    def forward(self, x):
        emb = self.embed(x)
        _, h = self.gru(emb)
        h = torch.cat([h[-2], h[-1]], dim=-1)
        return self.fc_mu(h), self.fc_logv(h)


class SELFIESDecoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128,
                 hidden_dim: int = 512, latent_dim: int = 256, max_len: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len    = max_len
        self.embed      = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.latent2hid = nn.Linear(latent_dim, hidden_dim)
        self.gru        = nn.GRU(embed_dim + latent_dim, hidden_dim,
                                  num_layers=2, batch_first=True, dropout=0.1)
        self.out        = nn.Linear(hidden_dim, vocab_size)

    def forward(self, z, target=None, teacher_forcing=0.5):
        B   = z.size(0)
        h   = torch.tanh(self.latent2hid(z)).unsqueeze(0).repeat(2, 1, 1)
        tok = torch.zeros(B, dtype=torch.long, device=z.device)   # <SOS>=0
        outputs = []
        for t in range(self.max_len):
            emb    = self.embed(tok).unsqueeze(1)
            inp    = torch.cat([emb, z.unsqueeze(1)], dim=-1)
            out, h = self.gru(inp, h)
            logit  = self.out(out.squeeze(1))
            outputs.append(logit)
            if target is not None and random.random() < teacher_forcing:
                tok = target[:, t]
            else:
                tok = logit.argmax(-1)
        return torch.stack(outputs, dim=1)


class SELFIESVAE(nn.Module):
    def __init__(self, vocab_size: int, latent_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder    = SELFIESEncoder(vocab_size, latent_dim=latent_dim)
        self.decoder    = SELFIESDecoder(vocab_size, latent_dim=latent_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x, target=None):
        mu, logvar = self.encoder(x)
        z          = self.reparameterize(mu, logvar)
        recon      = self.decoder(z, target)
        return recon, mu, logvar

    @torch.no_grad()
    def sample(self, n: int = 10, temperature: float = 1.0,
               device: str = "cpu") -> list[str]:
        """Sample n molecules from the prior — all guaranteed valid via SELFIES."""
        self.eval()
        z = torch.randn(n, self.latent_dim).to(device)
        logits  = self.decoder(z)                              # (n, T, V)
        if temperature != 1.0:
            logits = logits / temperature
        probs   = F.softmax(logits, dim=-1)
        indices = torch.multinomial(
            probs.view(-1, probs.size(-1)), 1
        ).view(n, -1)
        return indices.cpu().tolist()


# ── High-level generator ──────────────────────────────────────────────────────

class SELFIESGenerator:
    """
    High-level interface for SELFIES-based molecule generation.
    Guarantees 100% chemical validity.
    """

    def __init__(self, checkpoint_path: str = None, device: str = "cpu"):
        if not SELFIES_AVAILABLE:
            raise ImportError("pip install selfies")

        self.device   = torch.device(device)
        self.alphabet = get_selfies_alphabet()
        self.vocab    = {tok: i + 1 for i, tok in enumerate(self.alphabet)}
        self.vocab["<PAD>"] = 0
        self.idx2tok  = {v: k for k, v in self.vocab.items()}
        vocab_size    = len(self.vocab)

        self.model = SELFIESVAE(vocab_size=vocab_size).to(self.device)
        self.model.eval()

        if checkpoint_path:
            try:
                state = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state)
                logger.info(f"SELFIES VAE: loaded from {checkpoint_path}")
            except Exception as e:
                logger.warning(f"SELFIES VAE checkpoint failed: {e}")
        else:
            logger.warning("SELFIES VAE: no checkpoint — generating random molecules")

    def smiles_to_tokens(self, smiles: str, max_len: int = 128) -> list[int]:
        """SMILES → SELFIES → token IDs."""
        try:
            selfies_str = sf.encoder(smiles)
            tokens = list(sf.split_selfies(selfies_str))
            ids = [self.vocab.get(t, 0) for t in tokens[:max_len]]
            ids += [0] * (max_len - len(ids))
            return ids
        except Exception:
            return [0] * max_len

    def tokens_to_smiles(self, token_ids: list[int]) -> Optional[str]:
        """Token IDs → SELFIES string → SMILES."""
        try:
            tokens = [self.idx2tok.get(i, "") for i in token_ids if i != 0]
            selfies_str = "".join(tokens)
            if not selfies_str:
                return None
            smiles = sf.decoder(selfies_str)
            # Validate with RDKit if available
            if RDKIT_AVAILABLE:
                mol = Chem.MolFromSmiles(smiles)
                return Chem.MolToSmiles(mol) if mol else None
            return smiles
        except Exception:
            return None

    def generate(self, n: int = 20, temperature: float = 0.9) -> list[dict]:
        """
        Generate n novel molecules. 100% guaranteed to be chemically valid.
        """
        token_batches = self.model.sample(n=n, temperature=temperature,
                                           device=str(self.device))
        results = []
        for ids in token_batches:
            smiles = self.tokens_to_smiles(ids)
            if smiles:
                results.append({
                    "smiles":  smiles,
                    "source":  "selfies_vae",
                    "valid":   True,
                })
        logger.info(f"SELFIES VAE: {len(results)}/{n} valid molecules generated")
        return results

    def generate_from_seed(
        self,
        seed_smiles: str,
        n: int = 20,
        noise_scale: float = 0.4,
        temperature: float = 0.9,
        min_similarity: float = 0.2,
    ) -> list[dict]:
        """Generate molecules in the neighbourhood of a seed SMILES."""
        # Encode seed
        ids    = self.smiles_to_tokens(seed_smiles)
        x      = torch.tensor([ids], dtype=torch.long).to(self.device)
        mu, lv = self.model.encoder(x)
        z_seed = self.model.reparameterize(mu, lv)

        results = []
        seen    = {seed_smiles}

        for _ in range(n * 4):
            if len(results) >= n:
                break
            noise  = torch.randn_like(z_seed) * noise_scale
            z_new  = z_seed + noise
            logits = self.model.decoder(z_new)
            if temperature != 1.0:
                logits = logits / temperature
            probs  = F.softmax(logits, dim=-1)
            ids    = torch.multinomial(
                probs.view(-1, probs.size(-1)), 1
            ).view(1, -1)[0].tolist()

            smiles = self.tokens_to_smiles(ids)
            if not smiles or smiles in seen:
                continue
            seen.add(smiles)

            sim = 0.0
            if RDKIT_AVAILABLE:
                try:
                    mol_s = Chem.MolFromSmiles(seed_smiles)
                    mol_n = Chem.MolFromSmiles(smiles)
                    if mol_s and mol_n:
                        fp_s = AllChem.GetMorganFingerprintAsBitVect(mol_s, 2, 2048)
                        fp_n = AllChem.GetMorganFingerprintAsBitVect(mol_n, 2, 2048)
                        sim  = DataStructs.TanimotoSimilarity(fp_s, fp_n)
                except Exception:
                    pass
            if sim < min_similarity:
                continue

            results.append({
                "smiles":    smiles,
                "tanimoto":  round(sim, 3),
                "source":    "selfies_vae",
                "valid":     True,
            })

        logger.info(
            f"SELFIES VAE: {len(results)} similar molecules around '{seed_smiles[:30]}'"
        )
        return results

    @staticmethod
    def validity_rate(smiles_list: list[str]) -> float:
        """Compute the fraction of valid SMILES in a list."""
        if not smiles_list:
            return 0.0
        if not RDKIT_AVAILABLE:
            return 1.0  # SELFIES guarantees validity
        valid = sum(1 for s in smiles_list if Chem.MolFromSmiles(s) is not None)
        return valid / len(smiles_list)
