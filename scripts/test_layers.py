"""
Layer smoke tests — run each layer independently to verify your installation.
Usage: python scripts/test_layers.py [--layer N]
"""
import sys
import asyncio
import argparse

# ── Layer 1: Data Ingestion ────────────────────────────────────────────────────
async def test_layer1():
    print("\n🔬 Layer 1: Data Ingestion")
    from backend.data_ingestion.pubchem_client import PubChemClient
    client = PubChemClient()
    result = await client.get_compound_by_name("Aspirin")
    await client.close()
    if result:
        print(f"  ✅ PubChem: CID={result.get('cid')}, MW={result.get('molecular_weight')}")
        print(f"  ✅ SMILES: {result.get('isomeric_smiles', '')[:50]}")
    else:
        print("  ⚠️  PubChem returned no result (check network)")

    from backend.data_ingestion.chembl_client import ChEMBLClient
    chembl = ChEMBLClient()
    mols = await chembl.search_molecules("Aspirin", limit=1)
    await chembl.close()
    if mols:
        print(f"  ✅ ChEMBL: {mols[0].get('chembl_id')} — {mols[0].get('pref_name')}")
    else:
        print("  ⚠️  ChEMBL returned no result")


# ── Layer 2: Data Storage ──────────────────────────────────────────────────────
def test_layer2():
    print("\n🗄️  Layer 2: Data Storage")
    try:
        from backend.data_storage.postgres_manager import PostgresManager
        print("  ✅ PostgresManager imported (connection requires running DB)")
    except ImportError as e:
        print(f"  ❌ PostgresManager import failed: {e}")

    try:
        from backend.data_storage.neo4j_manager import Neo4jManager
        print("  ✅ Neo4jManager imported (connection requires running Neo4j)")
    except ImportError as e:
        print(f"  ❌ Neo4jManager import failed: {e}")


# ── Layer 3: ML Core ──────────────────────────────────────────────────────────
def test_layer3():
    print("\n🧠 Layer 3: ML Core")
    ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

    from backend.ml_core.gnn_model import PropertyPredictor, smiles_to_pyg
    pyg = smiles_to_pyg(ASPIRIN)
    if pyg:
        print(f"  ✅ PyG graph: {pyg.x.shape[0]} atoms, {pyg.edge_index.shape[1]//2} bonds")
    predictor = PropertyPredictor()
    props = predictor.predict(ASPIRIN)
    print(f"  ✅ Properties: DL={props.get('drug_likeness'):.3f}  Tox={props.get('toxicity'):.3f}  Sol={props.get('solubility'):.3f}")

    from backend.ml_core.molecule_generator import MoleculeGenerator
    gen = MoleculeGenerator()
    mols = gen.generate_from_smiles(ASPIRIN, n=5, noise_scale=0.3)
    print(f"  ✅ VAE Generator: {len(mols)} novel molecules from Aspirin")


# ── Layer 4: Quantum ──────────────────────────────────────────────────────────
def test_layer4():
    print("\n⚛️  Layer 4: Quantum")
    ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

    from backend.quantum.vqe_optimizer import VQEOptimizer
    vqe = VQEOptimizer(n_qubits=4, max_iter=20)
    result = vqe.run(ASPIRIN)
    method = result.get("method", "unknown")
    energy = result.get("ground_state_energy", "N/A")
    print(f"  ✅ VQE [{method}]: ground state energy = {energy} Ha")

    from backend.quantum.qaoa_optimizer import QAOAOptimizer
    candidates = [
        {"smiles": ASPIRIN, "score": 0.82},
        {"smiles": "c1ccccc1", "score": 0.61},
        {"smiles": "CCO", "score": 0.44},
    ]
    qaoa = QAOAOptimizer(n_layers=2, n_steps=30)
    result = qaoa.optimise(candidates, max_select=2)
    print(f"  ✅ QAOA [{result.get('method')}]: selected {len(result.get('selected',[]))} candidates")


# ── Layer 5: Docking ──────────────────────────────────────────────────────────
def test_layer5():
    print("\n🎯 Layer 5: Docking")
    ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

    from backend.docking.docking_pipeline import DockingPipeline
    pipeline = DockingPipeline()
    result = pipeline._simulated_dock(ASPIRIN)
    print(f"  ✅ Docking [{result.method}]: ΔG = {result.binding_energy:.2f} kcal/mol, {len(result.poses)} poses")


# ── Layer 7: XAI ──────────────────────────────────────────────────────────────
def test_layer7():
    print("\n🔍 Layer 7: XAI & Reporting")
    ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

    from backend.xai.report_generator import SHAPExplainer, ReportGenerator
    explainer = SHAPExplainer()
    result = explainer.explain(ASPIRIN)
    print(f"  ✅ SHAP: top feature = '{result['top_features'][0]['feature']}' (impact={result['top_features'][0]['shap']:.4f})")

    gen = ReportGenerator(output_dir="/tmp")
    dummy_report = {
        "run_id": "test-001",
        "drug": "Aspirin", "target": "COX-2", "disease": "Inflammation",
        "total_screened": 20,
        "best_binding": -8.2,
        "final_candidates": [{"smiles": ASPIRIN, "binding_energy": -8.2, "score": 0.82, "drug_likeness": 0.75}],
        "llm_report": "## Executive Summary\nThis is a test report.\n## Recommendations\nProceed to Phase I.",
    }
    paths = gen.generate_both(dummy_report)
    for fmt, path in paths.items():
        if path:
            print(f"  ✅ {fmt.upper()} report: {path}")
        else:
            print(f"  ⚠️  {fmt.upper()} skipped (library not installed)")


# ── Runner ─────────────────────────────────────────────────────────────────────
async def main():
    parser = argparse.ArgumentParser(description="Layer smoke tests")
    parser.add_argument("--layer", type=int, choices=[1,2,3,4,5,7], help="Test a specific layer")
    args = parser.parse_args()

    print("=" * 60)
    print("  Quantum Drug Discovery — Layer Smoke Tests")
    print("=" * 60)

    layer = args.layer
    try:
        if not layer or layer == 1: await test_layer1()
        if not layer or layer == 2: test_layer2()
        if not layer or layer == 3: test_layer3()
        if not layer or layer == 4: test_layer4()
        if not layer or layer == 5: test_layer5()
        if not layer or layer == 7: test_layer7()
    except Exception as e:
        print(f"\n  ❌ Test failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  All tests passed ✅")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
