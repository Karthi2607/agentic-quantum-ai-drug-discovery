"""
Layer 3 – ML Core: Molecule Generation via SMILES VAE + chemical validity filter.
Generates novel candidate molecules around a seed SMILES,
then scores them with the GNN and filters by drug-likeness.

Fallback (no trained checkpoint): an untrained VAE has random weights and
decodes to near-100% invalid, often nonsensical character strings — this
both floods logs with RDKit "SMILES Parse Error" output and wastes the
generation budget on garbage. Whenever MoleculeGenerator is constructed
without a checkpoint_path (or the checkpoint fails to load), it uses
GeneticOptimizer's existing RDKit-validated mutation/crossover operators
(ml_core/molecular_optimizer.py) to generate structural neighbors instead —
every candidate is explicitly validated with Chem.MolFromSmiles before
being returned. The public API (generate_from_smiles/generate_random,
their arguments, and their return shape) is unchanged either way, so
callers (agents/orchestrator.py) don't need to know which path ran.
"""
import re
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
import numpy as np
from loguru import logger
from typing import Optional


# ── SMILES Character Vocabulary ───────────────────────────────────────────────

SMILES_CHARS = [
    '<PAD>', '<SOS>', '<EOS>',
    'C','c','N','n','O','o','S','s','F','Cl','Br','I','P','p',
    'B','[',']','(',')','/','\\','+','-','#','=','@','%','0',
    '1','2','3','4','5','6','7','8','9','H',
]
CHAR2IDX = {c: i for i, c in enumerate(SMILES_CHARS)}
IDX2CHAR = {i: c for c, i in CHAR2IDX.items()}
VOCAB_SIZE = len(SMILES_CHARS)
MAX_LEN    = 120


def smiles_tokenize(smiles: str) -> list[str]:
    """Tokenise a SMILES string into character tokens."""
    pattern = r'Cl|Br|[BCFINOPSbcnosp\[\]()=#@+\-\\\/0-9%]'
    return re.findall(pattern, smiles)

def encode(smiles: str) -> list[int]:
    tokens = ['<SOS>'] + smiles_tokenize(smiles) + ['<EOS>']
    return [CHAR2IDX.get(t, CHAR2IDX['<PAD>']) for t in tokens]

def decode(indices: list[int]) -> str:
    chars = []
    for idx in indices:
        ch = IDX2CHAR.get(idx, '')
        if ch in ('<SOS>', '<PAD>'):
            continue
        if ch == '<EOS>':
            break
        chars.append(ch)
    return ''.join(chars)


# ── VAE Architecture ──────────────────────────────────────────────────────────

class SMILESEncoder(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=128, hidden_dim=512, latent_dim=256):
        super().__init__()
        self.embed   = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru     = nn.GRU(embed_dim, hidden_dim, num_layers=2,
                               batch_first=True, bidirectional=True, dropout=0.1)
        self.fc_mu   = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logv = nn.Linear(hidden_dim * 2, latent_dim)

    def forward(self, x):
        emb = self.embed(x)
        _, h = self.gru(emb)
        h = torch.cat([h[-2], h[-1]], dim=-1)   # bidir last hidden
        return self.fc_mu(h), self.fc_logv(h)


class SMILESDecoder(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=128,
                 hidden_dim=512, latent_dim=256, max_len=MAX_LEN):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_len    = max_len
        self.embed      = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.latent2hid = nn.Linear(latent_dim, hidden_dim)
        self.gru        = nn.GRU(embed_dim + latent_dim, hidden_dim,
                                  num_layers=2, batch_first=True, dropout=0.1)
        self.out        = nn.Linear(hidden_dim, vocab_size)

    def forward(self, z, target=None, teacher_forcing=0.5):
        batch = z.size(0)
        h = torch.tanh(self.latent2hid(z)).unsqueeze(0).repeat(2, 1, 1)
        token = torch.full((batch,), CHAR2IDX['<SOS>'], dtype=torch.long, device=z.device)
        outputs = []

        for t in range(self.max_len):
            emb = self.embed(token).unsqueeze(1)
            gru_in = torch.cat([emb, z.unsqueeze(1)], dim=-1)
            out, h = self.gru(gru_in, h)
            logit = self.out(out.squeeze(1))
            outputs.append(logit)
            if target is not None and random.random() < teacher_forcing:
                token = target[:, t]
            else:
                token = logit.argmax(-1)

        return torch.stack(outputs, dim=1)


class MoleculeVAE(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = SMILESEncoder(latent_dim=latent_dim)
        self.decoder = SMILESDecoder(latent_dim=latent_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, target=None):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z, target)
        return recon, mu, logvar

    @torch.no_grad()
    def encode(self, x):
        self.eval()
        mu, logvar = self.encoder(x)
        return self.reparameterize(mu, logvar)

    @torch.no_grad()
    def decode_latent(self, z: torch.Tensor, temperature: float = 1.0) -> str:
        self.eval()
        logits = self.decoder(z)
        if temperature != 1.0:
            logits = logits / temperature
        probs   = F.softmax(logits, dim=-1)
        indices = torch.multinomial(probs.view(-1, VOCAB_SIZE), 1).view(1, -1)
        return decode(indices[0].tolist())


# ── Molecule Generator ────────────────────────────────────────────────────────

class MoleculeGenerator:
    """
    High-level interface for molecule generation.
    Uses VAE latent space interpolation / random walk around a seed molecule,
    with RDKit validity filtering and similarity scoring.
    """
    def __init__(self, checkpoint_path: str = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.vae    = MoleculeVAE().to(self.device)
        self.vae.eval()

        # use_vae is only True once a REAL trained checkpoint has loaded.
        # Without one, self.vae holds random init weights — calling
        # .encode()/.decode_latent() on it produces near-100% invalid,
        # often nonsensical character strings (not real molecules), which
        # both floods logs with RDKit "SMILES Parse Error" spam and wastes
        # the oversampling budget. generate_from_smiles()/generate_random()
        # branch to _generate_fallback_ga() instead whenever this is False.
        self.use_vae = False
        # Lazily built on first fallback use — see _get_ga_mutator().
        self._ga_mutator = None

        if checkpoint_path:
            try:
                state = torch.load(checkpoint_path, map_location=self.device)
                self.vae.load_state_dict(state)
                self.use_vae = True
                logger.info(f"VAE: loaded checkpoint from {checkpoint_path}")
            except Exception as e:
                logger.warning(f"VAE checkpoint load failed: {e}")
        else:
            logger.warning(
                "VAE: no checkpoint — random weights would generate invalid "
                "SMILES. Using RDKit/GA fallback generator instead of the VAE."
            )

    def _get_ga_mutator(self) -> "GeneticOptimizer":
        """
        Lazily build a GeneticOptimizer to reuse its RDKit-validated mutation
        and crossover operators (atom substitution, fragment add/delete,
        crossover — ml_core/molecular_optimizer.py) as the fallback
        generation mechanism, instead of a second competing implementation.

        Only the mutation/crossover primitives are called here (never
        .run()), so no ScoringFunction is actually needed at generation
        time — screening_agent scores candidates itself right after this
        returns. scoring_fn=None is safe because of that.
        """
        if self._ga_mutator is None:
            from ml_core.molecular_optimizer import GeneticOptimizer
            self._ga_mutator = GeneticOptimizer(scoring_fn=None)
        return self._ga_mutator

    def _generate_fallback_ga(
        self,
        seed_smiles: str,
        mol_seed,
        fp_seed,
        n: int,
        min_similarity: float,
    ) -> list[dict]:
        """
        RDKit-validated fallback used whenever no trained VAE checkpoint is
        available. Builds structural neighbors of the seed via the existing
        GeneticOptimizer's mutation/crossover operators, growing a small
        working pool so later mutations can diversify beyond one parent.

        Every candidate is explicitly validated with Chem.MolFromSmiles
        before it's accepted (on top of the validation each mutation
        operator already does internally) — invalid strings are discarded,
        never logged as fake successes, and never returned to the caller.
        The attempt budget is bounded (n * 8) so this can never hang when
        valid candidates are hard to find (req: no unbounded retry loops).
        """
        ga = self._get_ga_mutator()

        results: list[dict] = []
        seen    = {seed_smiles}
        pool    = [seed_smiles]          # grows as valid children are found
        max_attempts = max(n * 8, 40)
        attempts = 0
        invalid_count = 0

        while len(results) < n and attempts < max_attempts:
            attempts += 1
            parent = random.choice(pool)

            if len(pool) >= 2 and random.random() < ga.crossover_rate:
                other = random.choice([p for p in pool if p != parent])
                child = ga._crossover(parent, other)
            else:
                child = ga._apply_random_mutation(parent)

            if not child or child in seen:
                if child is None:
                    invalid_count += 1
                continue

            # Explicit validation gate — never trust a mutation result
            # without independently re-checking it here.
            mol = Chem.MolFromSmiles(child)
            if mol is None:
                invalid_count += 1
                continue

            fp_child = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            sim = DataStructs.TanimotoSimilarity(fp_seed, fp_child)
            if sim < min_similarity:
                continue

            seen.add(child)
            pool.append(child)
            results.append({"smiles": child, "tanimoto": round(sim, 3), "source": "ga_fallback"})

        logger.info(
            f"Generator (GA fallback): produced {len(results)}/{n} valid molecules "
            f"from '{seed_smiles[:30]}' in {attempts} attempts "
            f"({invalid_count} discarded as invalid/duplicate)"
        )
        return results

    def generate_from_smiles(
        self,
        seed_smiles: str,
        n: int = 20,
        noise_scale: float = 0.5,
        temperature: float = 0.8,
        min_similarity: float = 0.2,
    ) -> list[dict]:
        """
        Generate n novel molecules around a seed SMILES.
        Returns list of dicts with smiles + tanimoto similarity to seed.
        """
        mol_seed = Chem.MolFromSmiles(seed_smiles)
        if mol_seed is None:
            logger.error(f"Invalid seed SMILES: {seed_smiles}")
            return []

        fp_seed = AllChem.GetMorganFingerprintAsBitVect(mol_seed, radius=2, nBits=2048)

        if not self.use_vae:
            logger.warning("VAE checkpoint unavailable — using RDKit fallback generator")
            return self._generate_fallback_ga(seed_smiles, mol_seed, fp_seed, n, min_similarity)

        # Encode seed to latent space
        tokens = torch.tensor([encode(seed_smiles)[:MAX_LEN]], dtype=torch.long).to(self.device)
        z_seed = self.vae.encode(tokens)

        results = []
        seen    = {seed_smiles}

        for _ in range(n * 5):   # oversample, then filter
            if len(results) >= n:
                break
            # Perturb latent vector
            noise  = torch.randn_like(z_seed) * noise_scale
            z_new  = z_seed + noise
            smiles = self.vae.decode_latent(z_new, temperature=temperature)

            # Validate
            if not smiles or smiles in seen:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue

            # Tanimoto similarity to seed
            fp_new = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            sim    = DataStructs.TanimotoSimilarity(fp_seed, fp_new)
            if sim < min_similarity:
                continue

            seen.add(smiles)
            results.append({"smiles": smiles, "tanimoto": round(sim, 3), "source": "vae"})

        logger.info(f"Generator: produced {len(results)} valid molecules from '{seed_smiles[:30]}'")
        return results

    def generate_random(self, n: int = 10) -> list[dict]:
        """Generate random molecules from a random latent vector (for exploration)."""
        if not self.use_vae:
            logger.warning("VAE checkpoint unavailable — using RDKit fallback generator")
            return self._generate_random_fallback_ga(n)

        results = []
        for _ in range(n * 4):
            if len(results) >= n:
                break
            z = torch.randn(1, self.vae.latent_dim).to(self.device)
            smiles = self.vae.decode_latent(z)
            if smiles and Chem.MolFromSmiles(smiles) is not None:
                results.append({"smiles": smiles, "tanimoto": 0.0, "source": "random"})
        return results

    # Small set of independently-valid scaffolds (subset of
    # molecular_optimizer.FRAGMENT_LIBRARY that parses as a standalone
    # molecule) used to seed generate_random()'s fallback — there's no
    # user-supplied seed to mutate from in the "random exploration" case.
    _RANDOM_SEED_SCAFFOLDS = ["c1ccccc1", "c1ccncc1", "c1ccccn1", "N1CCCC1", "N1CCOCC1"]

    def _generate_random_fallback_ga(self, n: int) -> list[dict]:
        ga = self._get_ga_mutator()
        results: list[dict] = []
        seen: set[str] = set()
        max_attempts = max(n * 8, 40)
        attempts = 0
        while len(results) < n and attempts < max_attempts:
            attempts += 1
            parent = random.choice(self._RANDOM_SEED_SCAFFOLDS)
            child  = ga._apply_random_mutation(parent)
            if not child or child in seen:
                continue
            if Chem.MolFromSmiles(child) is None:   # explicit validation gate
                continue
            seen.add(child)
            results.append({"smiles": child, "tanimoto": 0.0, "source": "ga_fallback"})
        logger.info(f"Generator (GA fallback): produced {len(results)}/{n} random valid molecules")
        return results

    @staticmethod
    def filter_drug_like(molecules: list[dict]) -> list[dict]:
        """Filter generated molecules by Lipinski Ro5."""
        from rdkit.Chem import Descriptors
        filtered = []
        for m in molecules:
            mol = Chem.MolFromSmiles(m["smiles"])
            if mol is None:
                continue
            mw   = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd  = Descriptors.NumHDonors(mol)
            hba  = Descriptors.NumHAcceptors(mol)
            if mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10:
                m["drug_like"] = True
                filtered.append(m)
        return filtered
