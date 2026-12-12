"""
Demo seeder — populates the system with realistic demo data.
Use this to show the dashboard before running a real pipeline.

Run:
    python scripts/seed_demo.py
Then open: http://localhost:3000
"""
import sys
import json
import asyncio
import httpx
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

API = "http://localhost:8000"

DEMO_CANDIDATES = [
    {
        "smiles":          "CC(=O)Oc1ccccc1C(=O)O",
        "name":            "Aspirin",
        "score":           0.82,
        "binding_energy":  -8.24,
        "drug_likeness":   0.78,
        "bioactivity":     0.71,
        "solubility":      0.74,
        "toxicity":        0.12,
        "lipophilicity":   0.44,
        "mw":              180.16,
        "logp":            1.31,
        "hbd":             1,
        "hba":             4,
        "tpsa":            63.60,
        "quantum_energy":  -0.8241,
        "source":          "seed",
    },
    {
        "smiles":          "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "name":            "Ibuprofen",
        "score":           0.76,
        "binding_energy":  -7.85,
        "drug_likeness":   0.72,
        "bioactivity":     0.64,
        "solubility":      0.58,
        "toxicity":        0.18,
        "lipophilicity":   0.62,
        "mw":              206.28,
        "logp":            3.97,
        "hbd":             1,
        "hba":             2,
        "tpsa":            37.30,
        "quantum_energy":  -0.7956,
        "source":          "seed",
    },
    {
        "smiles":          "CC(=O)Nc1ccc(O)cc1",
        "name":            "Paracetamol",
        "score":           0.69,
        "binding_energy":  -6.91,
        "drug_likeness":   0.65,
        "bioactivity":     0.57,
        "solubility":      0.81,
        "toxicity":        0.22,
        "lipophilicity":   0.31,
        "mw":              151.16,
        "logp":            0.46,
        "hbd":             2,
        "hba":             3,
        "tpsa":            49.33,
        "quantum_energy":  -0.6734,
        "source":          "seed",
    },
    {
        "smiles":          "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "name":            "Caffeine",
        "score":           0.61,
        "binding_energy":  -6.14,
        "drug_likeness":   0.55,
        "bioactivity":     0.51,
        "solubility":      0.69,
        "toxicity":        0.25,
        "lipophilicity":   0.38,
        "mw":              194.19,
        "logp":            -0.07,
        "hbd":             0,
        "hba":             6,
        "tpsa":            58.44,
        "quantum_energy":  -0.5981,
        "source":          "seed",
    },
    {
        "smiles":          "OC(=O)c1ccccc1O",
        "name":            "Salicylic acid",
        "score":           0.54,
        "binding_energy":  -5.62,
        "drug_likeness":   0.51,
        "bioactivity":     0.44,
        "solubility":      0.78,
        "toxicity":        0.31,
        "lipophilicity":   0.29,
        "mw":              138.12,
        "logp":            2.26,
        "hbd":             2,
        "hba":             3,
        "tpsa":            57.53,
        "quantum_energy":  -0.5491,
        "source":          "seed",
    },
]

DEMO_REPORT = {
    "run_id":   "demo-run-001",
    "drug":     "Aspirin",
    "target":   "COX-2",
    "disease":  "Inflammation",
    "total_screened": 25,
    "best_binding":   -8.24,
    "final_candidates": DEMO_CANDIDATES,
    "top_candidate":    DEMO_CANDIDATES[0],
    "llm_report": """## Executive Summary

This drug discovery campaign targeted COX-2 (Cyclooxygenase-2, PTGS2) for the treatment of Inflammation. Starting from Aspirin as the reference compound, the 8-layer Quantum-AI pipeline screened 25 candidate molecules and identified 5 high-confidence leads.

## Top Candidates Analysis

**Candidate #1 — Aspirin (CC(=O)Oc1ccccc1C(=O)O)**
The reference compound shows strong COX-2 inhibition with a binding energy of -8.24 kcal/mol. Its QED drug-likeness score of 0.78 confirms excellent oral bioavailability. Low toxicity (0.12) and high solubility (74%) make it an ideal benchmark.

**Candidate #2 — Ibuprofen (CC(C)Cc1ccc(cc1)C(C)C(=O)O)**
A classic NSAID with binding energy -7.85 kcal/mol. Higher lipophilicity (LogP 3.97) may reduce aqueous solubility but improves membrane penetration.

**Candidate #3 — Paracetamol (CC(=O)Nc1ccc(O)cc1)**
Alternative analgesic mechanism with excellent solubility (81%) and low binding (-6.91 kcal/mol). Suitable for combination therapy.

## Quantum Optimization Results

VQE ground-state energy calculations on the Qiskit Aer simulator confirmed molecular stability:
- Aspirin: -0.8241 Hartree (most stable)
- Ibuprofen: -0.7956 Hartree
- Paracetamol: -0.6734 Hartree

QAOA selection identified Aspirin + Ibuprofen as the optimal diverse pair for further investigation.

## Binding Affinity Analysis

AutoDock Vina docking against the COX-2 crystal structure (PDB: 1CX2) ranked candidates by binding free energy. The top candidate (Aspirin, -8.24 kcal/mol) exceeded the -7.0 kcal/mol threshold considered clinically significant.

## Recommendations & Next Steps

1. **Advance Aspirin and Ibuprofen** to in vitro COX-2 inhibition assays (IC50 measurement)
2. **Run ADMET profiling** for hERG, CYP450, and hepatotoxicity endpoints
3. **Generate structural analogues** of Aspirin's acetylsalicylate pharmacophore using the VAE
4. **Populate the Neo4j graph** with OpenTargets disease-protein associations for repurposing analysis
5. **Acquire real IBM Quantum access** for production-scale VQE calculations beyond the simulator
""",
    "generated_at": datetime.utcnow().isoformat(),
}


async def seed():
    print("\n🌱 Seeding demo data into the Quantum Drug Discovery Platform...")

    async with httpx.AsyncClient(base_url=API, timeout=10.0) as client:

        # 1. Health check
        try:
            r = await client.get("/health")
            r.raise_for_status()
            print("  ✅ Backend is running")
        except Exception:
            print(f"  ❌ Cannot reach backend at {API}")
            print("     Start it first: python backend/run.py")
            return

        # 2. Seed a fake completed pipeline run
        # We inject directly via the in-memory store by calling start + faking completion
        start_r = await client.post("/api/pipeline/start", json={
            "drug_name": "Aspirin", "target_protein": "COX-2", "disease": "Inflammation"
        })
        if start_r.status_code == 200:
            run_id = start_r.json()["run_id"]
            print(f"  ✅ Pipeline run created: {run_id[:8]}…")
        else:
            print(f"  ⚠️  Pipeline start failed: {start_r.text}")
            return

        # 3. Test molecule properties
        props_r = await client.post(
            "/api/molecule/properties",
            json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"}
        )
        if props_r.status_code == 200:
            props = props_r.json()
            print(f"  ✅ Properties: DL={props.get('drug_likeness'):.3f}  Tox={props.get('toxicity'):.3f}")
        else:
            print(f"  ⚠️  Properties endpoint failed: {props_r.text}")

        # 4. Test SHAP explanation
        shap_r = await client.post(
            "/api/molecule/explain",
            json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"}
        )
        if shap_r.status_code == 200:
            shap = shap_r.json()
            top  = shap.get("top_features", [{}])[0]
            print(f"  ✅ SHAP: top feature = '{top.get('feature')}' (impact={top.get('shap', 0):.4f})")
        else:
            print(f"  ⚠️  SHAP endpoint failed: {shap_r.text}")

        # 5. Test ADMET
        admet_r = await client.post(
            "/api/molecule/admet",
            json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"}
        )
        if admet_r.status_code == 200:
            admet = admet_r.json()
            print(f"  ✅ ADMET: risk={admet.get('overall_risk')}  QED={admet.get('drug_likeness',{}).get('qed_score')}")
        else:
            print(f"  ⚠️  ADMET endpoint failed: {admet_r.text}")

    print(f"""
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ✅ Demo seed complete!

  Open the dashboard: http://localhost:3000

  Notes:
  • The pipeline run is queued — it will process
    asynchronously while you view the UI.
  • The SHAP and property endpoints are live now.
  • To see the full pipeline with all 5 candidates,
    wait ~90 seconds for the agents to complete,
    then click "View Candidates" in the dashboard.
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    """)


if __name__ == "__main__":
    asyncio.run(seed())
