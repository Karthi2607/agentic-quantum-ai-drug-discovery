"""
Layer 3 – ML Core: ADMET Property Predictor.
ADMET = Absorption, Distribution, Metabolism, Excretion, Toxicity.
Uses RDKit descriptors + empirical rules to flag drug safety issues early.
Complements the GNN property predictor with clinically-relevant endpoints.
"""
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors, QED
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


@dataclass
class ADMETProfile:
    smiles:              str
    # Absorption
    hia:                 Optional[float] = None   # Human Intestinal Absorption (0–1)
    caco2:               Optional[float] = None   # Caco-2 permeability (log cm/s)
    pgp_substrate:       Optional[bool]  = None   # P-glycoprotein substrate
    bioavailability:     Optional[float] = None   # Oral bioavailability estimate (0–1)
    # Distribution
    bbb:                 Optional[float] = None   # Blood-brain barrier penetration (0–1)
    vdss:                Optional[float] = None   # Volume of distribution (L/kg)
    plasma_protein:      Optional[float] = None   # Plasma protein binding (%)
    # Metabolism
    cyp3a4_substrate:    Optional[bool]  = None
    cyp2d6_substrate:    Optional[bool]  = None
    cyp2c9_substrate:    Optional[bool]  = None
    cyp3a4_inhibitor:    Optional[bool]  = None
    cyp2d6_inhibitor:    Optional[bool]  = None
    # Excretion
    half_life:           Optional[float] = None   # hours
    clearance:           Optional[float] = None   # mL/min/kg
    # Toxicity
    herg_blocker:        Optional[bool]  = None   # hERG cardiotoxicity
    hepatotoxicity:      Optional[float] = None   # DILI risk (0–1)
    ames_mutagenic:      Optional[bool]  = None
    carcinogenic:        Optional[bool]  = None
    skin_sensitizer:     Optional[bool]  = None
    # Drug-likeness
    qed_score:           Optional[float] = None   # QED drug-likeness (0–1)
    lipinski_passes:     Optional[bool]  = None
    veber_passes:        Optional[bool]  = None   # Oral bioavailability rules
    # Flags
    alerts:              list = field(default_factory=list)
    overall_risk:        str  = "unknown"         # "low" | "medium" | "high"


class ADMETPredictor:
    """
    ADMET property predictor using RDKit descriptors and empirical rules.
    In a production system, these would be replaced by trained ML models
    (e.g. DeepChem's ChemProp ADMET models or pkCSM API).
    """

    def predict(self, smiles: str) -> ADMETProfile:
        profile = ADMETProfile(smiles=smiles)

        if not RDKIT_AVAILABLE:
            profile.overall_risk = "unknown"
            return profile

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            profile.alerts.append("Invalid SMILES — cannot compute ADMET")
            profile.overall_risk = "high"
            return profile

        # ── Compute base descriptors ──────────────────────────────────────────
        mw    = Descriptors.MolWt(mol)
        logp  = Crippen.MolLogP(mol)
        hbd   = rdMolDescriptors.CalcNumHBD(mol)
        hba   = rdMolDescriptors.CalcNumHBA(mol)
        tpsa  = rdMolDescriptors.CalcTPSA(mol)
        rot   = rdMolDescriptors.CalcNumRotatableBonds(mol)
        rings = rdMolDescriptors.CalcNumRings(mol)
        arom  = rdMolDescriptors.CalcNumAromaticRings(mol)
        nhet  = rdMolDescriptors.CalcNumHeteroatoms(mol)
        fsp3  = rdMolDescriptors.CalcFractionCSP3(mol)

        # ── Absorption ────────────────────────────────────────────────────────
        # HIA: high if TPSA < 140 Å² and MW < 500
        profile.hia = round(max(0, 1.0 - tpsa / 140.0 - max(0, mw - 400) / 500), 3)
        profile.hia = min(1.0, profile.hia)

        # Caco-2 permeability (empirical; log cm/s)
        profile.caco2 = round(-4.5 + 0.01 * (logp - 2.5) * 10 - 0.002 * tpsa, 3)

        # P-gp substrate (MW > 400 and rotatable bonds > 6 are risk factors)
        profile.pgp_substrate = mw > 400 and rot > 6

        # Oral bioavailability
        profile.bioavailability = round(
            max(0.1, min(0.95, profile.hia * (1 - max(0, tpsa - 90) / 200))), 3
        )

        # ── Distribution ──────────────────────────────────────────────────────
        # BBB: high logP and low TPSA favour penetration
        bbb_score = (logp - 1.5) / 5.0 - tpsa / 140.0 + 0.3
        profile.bbb = round(max(0.0, min(1.0, bbb_score)), 3)

        # Plasma protein binding (rough estimate; lipophilic mols bind more)
        profile.plasma_protein = round(min(99.9, max(0.0, 50 + logp * 8)), 1)

        # Volume of distribution (L/kg) — higher logP → more tissue distribution
        profile.vdss = round(max(0.1, 0.3 + logp * 0.5 + fsp3 * 2), 2)

        # ── Metabolism ────────────────────────────────────────────────────────
        # Simplified rules: aromatic rings + heteroatoms increase CYP liability
        profile.cyp3a4_substrate = arom >= 2 or mw > 350
        profile.cyp2d6_substrate = nhet >= 2 and arom >= 1
        profile.cyp2c9_substrate = hba >= 3 and logp > 1
        profile.cyp3a4_inhibitor = arom >= 3 and logp > 3
        profile.cyp2d6_inhibitor = nhet >= 3 and hbd == 0

        # ── Excretion ─────────────────────────────────────────────────────────
        profile.clearance  = round(max(1.0, 15.0 - logp * 2 - fsp3 * 5), 2)
        profile.half_life  = round(0.693 / (profile.clearance / 1000 * 60), 1)

        # ── Toxicity ─────────────────────────────────────────────────────────
        # hERG: flat aromatic systems with basic nitrogen are high risk
        profile.herg_blocker = arom >= 3 and nhet >= 1 and logp > 3

        # Hepatotoxicity (DILI): high logP + reactive groups
        dili_score = min(1.0, max(0.0, logp * 0.15 + arom * 0.08 - fsp3 * 0.2))
        profile.hepatotoxicity = round(dili_score, 3)

        # Ames mutagenicity: aromatic amines, nitro groups, epoxides
        smiles_upper = smiles.upper()
        has_nitro    = "N(=O)=O" in smiles or "[N+](=O)[O-]" in smiles
        has_arom_amine = "NC1=CC" in smiles or "NC1=CC" in smiles.replace("n", "N")
        profile.ames_mutagenic = has_nitro or (has_arom_amine and arom >= 2)

        profile.carcinogenic   = profile.ames_mutagenic and arom >= 3
        profile.skin_sensitizer = arom >= 2 and hbd == 0 and logp > 3

        # ── Drug-likeness rules ───────────────────────────────────────────────
        try:
            profile.qed_score = round(float(QED.qed(mol)), 4)
        except Exception:
            profile.qed_score = None

        profile.lipinski_passes = (
            mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10
        )
        # Veber rules: oral bioavailability
        profile.veber_passes = tpsa <= 140 and rot <= 10

        # ── Generate alerts ───────────────────────────────────────────────────
        alerts = []
        if mw > 500:          alerts.append(f"High MW ({mw:.0f} Da > 500)")
        if logp > 5:          alerts.append(f"High LogP ({logp:.2f} > 5) — poor solubility risk")
        if tpsa > 140:        alerts.append(f"High TPSA ({tpsa:.0f} Å² > 140) — poor absorption")
        if hbd > 5:           alerts.append(f"Too many H-bond donors ({hbd} > 5)")
        if hba > 10:          alerts.append(f"Too many H-bond acceptors ({hba} > 10)")
        if rot > 10:          alerts.append(f"Too many rotatable bonds ({rot} > 10)")
        if profile.herg_blocker:    alerts.append("⚠️ hERG cardiotoxicity risk")
        if profile.ames_mutagenic:  alerts.append("⚠️ Ames mutagenicity flag")
        if profile.carcinogenic:    alerts.append("⚠️ Carcinogenicity flag")
        if profile.hepatotoxicity and profile.hepatotoxicity > 0.5:
            alerts.append(f"⚠️ Hepatotoxicity risk ({profile.hepatotoxicity:.2f})")
        if profile.pgp_substrate:   alerts.append("P-gp efflux substrate — reduced CNS penetration")

        profile.alerts = alerts

        # ── Overall risk ──────────────────────────────────────────────────────
        severe  = sum([profile.herg_blocker, profile.ames_mutagenic, profile.carcinogenic])
        moderate = sum([
            not profile.lipinski_passes,
            not profile.veber_passes,
            (profile.hepatotoxicity or 0) > 0.5,
        ])
        if severe >= 1:
            profile.overall_risk = "high"
        elif moderate >= 2:
            profile.overall_risk = "medium"
        else:
            profile.overall_risk = "low"

        logger.debug(
            f"ADMET '{smiles[:30]}': QED={profile.qed_score} "
            f"Risk={profile.overall_risk} Alerts={len(alerts)}"
        )
        return profile

    def predict_batch(self, smiles_list: list[str]) -> list[ADMETProfile]:
        return [self.predict(s) for s in smiles_list]

    def to_dict(self, profile: ADMETProfile) -> dict:
        """Serialise ADMETProfile to a plain dict for API responses."""
        return {
            "smiles":           profile.smiles,
            "absorption": {
                "hia":          profile.hia,
                "caco2":        profile.caco2,
                "pgp_substrate":profile.pgp_substrate,
                "bioavailability": profile.bioavailability,
            },
            "distribution": {
                "bbb":           profile.bbb,
                "vdss":          profile.vdss,
                "plasma_protein":profile.plasma_protein,
            },
            "metabolism": {
                "cyp3a4_substrate": profile.cyp3a4_substrate,
                "cyp2d6_substrate": profile.cyp2d6_substrate,
                "cyp2c9_substrate": profile.cyp2c9_substrate,
                "cyp3a4_inhibitor": profile.cyp3a4_inhibitor,
                "cyp2d6_inhibitor": profile.cyp2d6_inhibitor,
            },
            "excretion": {
                "half_life":  profile.half_life,
                "clearance":  profile.clearance,
            },
            "toxicity": {
                "herg_blocker":    profile.herg_blocker,
                "hepatotoxicity":  profile.hepatotoxicity,
                "ames_mutagenic":  profile.ames_mutagenic,
                "carcinogenic":    profile.carcinogenic,
                "skin_sensitizer": profile.skin_sensitizer,
            },
            "drug_likeness": {
                "qed_score":       profile.qed_score,
                "lipinski_passes": profile.lipinski_passes,
                "veber_passes":    profile.veber_passes,
            },
            "alerts":       profile.alerts,
            "overall_risk": profile.overall_risk,
        }
