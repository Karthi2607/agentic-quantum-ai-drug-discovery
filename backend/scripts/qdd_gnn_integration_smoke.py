"""Read-only production model smoke test; run after installing patch."""
import json
import math
from pathlib import Path
import torch
from ml_core.gnn_model import PropertyPredictor, smiles_to_pyg
from ml_core.gnn_registry import (ESOL, MASKED_TOX, LEGACY_TOX, FAST_GRAPH, TOX21, REGISTRY,
    metadata, registered_path, digest, ESOL_MEAN, ESOL_STD)
from ml_core.scoring_function import ScoringFunction
from ml_core.model_attribution import explain_saved

SAMPLES = [{'index': 1, 'smiles': 'Cc1nnc(-c2ccccc2)c(=O)n1N', 'saved_logits': [-3.891204357147217, -4.738187789916992, -1.471500039100647, -3.7131731510162354, -2.3918955326080322, -4.855813026428223, -5.465784072875977, -2.2168829441070557, -4.069212913513184, -3.836947202682495, -3.7291696071624756, -3.542752742767334], 'recomputed_logits': [-3.891204833984375, -4.738187789916992, -1.471500039100647, -3.7131731510162354, -2.3918955326080322, -4.8558125495910645, -5.465783596038818, -2.2168829441070557, -4.069212913513184, -3.836946964263916, -3.7291693687438965, -3.542752504348755]}, {'index': 2, 'smiles': 'N=C(N)NCC1COc2ccccc2O1', 'saved_logits': [-3.6215004920959473, -4.981301307678223, -3.393012523651123, -6.125569820404053, -2.927528142929077, -5.660470962524414, -6.700343608856201, -3.031794548034668, -5.658694267272949, -4.6542792320251465, -6.089357852935791, -4.609358310699463], 'recomputed_logits': [-3.6215004920959473, -4.981300354003906, -3.393012762069702, -6.125570297241211, -2.9275286197662354, -5.660470962524414, -6.700345039367676, -3.031794786453247, -5.658694267272949, -4.6542792320251465, -6.089358806610107, -4.609359264373779]}, {'index': 3, 'smiles': 'Cc1cccc(C)c1NC(=O)NC1=CCCN1C', 'saved_logits': [-3.338932514190674, -4.43094539642334, -1.714109182357788, -4.301370143890381, -2.392134428024292, -4.404450416564941, -5.476278781890869, -2.535341501235962, -4.265954971313477, -3.9650025367736816, -3.4404101371765137, -3.5780575275421143], 'recomputed_logits': [-3.3389320373535156, -4.43094539642334, -1.7141093015670776, -4.301369667053223, -2.392134428024292, -4.404449939727783, -5.476278781890869, -2.535341501235962, -4.265954971313477, -3.9650025367736816, -3.4404098987579346, -3.578057050704956]}, {'index': 4, 'smiles': 'c1csc(C2(N3CCCCC3)CCCCC2)c1', 'saved_logits': [-2.214859962463379, -3.2276570796966553, -2.0447583198547363, -3.3986282348632812, -1.9309535026550293, -3.3093955516815186, -4.6937575340271, -1.8506228923797607, -4.001219749450684, -3.1306862831115723, -2.7367570400238037, -2.7773497104644775], 'recomputed_logits': [-2.214860200881958, -3.2276570796966553, -2.0447585582733154, -3.398627758026123, -1.9309532642364502, -3.3093960285186768, -4.6937575340271, -1.8506228923797607, -4.001220226287842, -3.1306862831115723, -2.7367570400238037, -2.7773499488830566]}, {'index': 6, 'smiles': 'CC12CC1(C)C(=O)N(c1cc(Cl)cc(Cl)c1)C2=O', 'saved_logits': [-2.893862724304199, -3.2302424907684326, -0.9308769106864929, -1.7853447198867798, -2.0158560276031494, -3.0248353481292725, -2.834320068359375, -0.7795668244361877, -2.759803056716919, -2.041999101638794, -0.9567580223083496, -1.600034475326538], 'recomputed_logits': [-2.893862247467041, -3.2302424907684326, -0.9308770298957825, -1.7853444814682007, -2.0158557891845703, -3.0248348712921143, -2.834319591522217, -0.7795668244361877, -2.75980281829834, -2.041998863220215, -0.9567579030990601, -1.6000343561172485]}, {'index': 7, 'smiles': 'N#Cc1ccc(C(c2ccc(C#N)cc2)n2cncn2)cc1', 'saved_logits': [-2.714892864227295, -3.135443925857544, -0.4382745623588562, -1.038236379623413, -1.3207042217254639, -2.5603721141815186, -2.5690438747406006, -0.9760296940803528, -2.2083792686462402, -2.4306344985961914, -1.1797837018966675, -2.078753709793091], 'recomputed_logits': [-2.714893341064453, -3.135444164276123, -0.4382748007774353, -1.0382360219955444, -1.3207043409347534, -2.5603723526000977, -2.5690438747406006, -0.9760295748710632, -2.2083795070648193, -2.4306347370147705, -1.179783582687378, -2.078753709793091]}, {'index': 9, 'smiles': 'CN(C)CCOC1=Cc2ccccc2Sc2ccc(Cl)cc21', 'saved_logits': [-2.918032169342041, -3.3214852809906006, -1.0893000364303589, -2.1469311714172363, -2.015087366104126, -3.3730032444000244, -3.8116824626922607, -1.1004118919372559, -3.172698974609375, -2.6795284748077393, -1.6235592365264893, -2.035975694656372], 'recomputed_logits': [-2.918032646179199, -3.321485757827759, -1.0893000364303589, -2.146930694580078, -2.015087366104126, -3.3730037212371826, -3.8116824626922607, -1.1004116535186768, -3.172699213027954, -2.6795287132263184, -1.6235593557357788, -2.035975694656372]}, {'index': 11, 'smiles': 'COC1=CC(=O)OC(CCc2ccccc2)C1', 'saved_logits': [-2.982163429260254, -3.8520596027374268, -1.5605041980743408, -3.076892375946045, -1.9930040836334229, -3.5110108852386475, -3.6202621459960938, -1.7733920812606812, -3.4636051654815674, -3.1477255821228027, -2.8206639289855957, -3.187481164932251], 'recomputed_logits': [-2.982163429260254, -3.852059841156006, -1.5605040788650513, -3.076892375946045, -1.9930040836334229, -3.5110111236572266, -3.6202621459960938, -1.7733919620513916, -3.463604688644409, -3.1477255821228027, -2.8206639289855957, -3.187481164932251]}]
def main():
    for mid in (ESOL, MASKED_TOX, LEGACY_TOX):
        assert digest(registered_path(mid)) == REGISTRY[mid][2], mid
    predictor = PropertyPredictor(device="cpu")
    assert set(predictor.trained_tasks) == {"esol","tox21"}
    assert predictor._task_provenance["tox21"] == metadata(MASKED_TOX,FAST_GRAPH)
    model = predictor._task_models["tox21"]
    errors=[]
    for s in SAMPLES:
        graph=smiles_to_pyg(s["smiles"])
        with torch.no_grad():
            out=model(graph.x,graph.edge_index,torch.zeros(graph.x.shape[0],dtype=torch.long))
        errors.extend(abs(float(out[t].item())-expected) for t,expected in zip(TOX21,s["saved_logits"]))
    assert max(errors) < 1e-4, max(errors)
    mols=["CCO","CC(=O)Oc1ccccc1C(=O)O","CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1","C[NH2+]C","c1ccccc1","[Na+].[Cl-]"]
    for smi in mols:
        a,b=smiles_to_pyg(smi,legacy_embedding=True),smiles_to_pyg(smi)
        assert all(torch.equal(getattr(a,k),getattr(b,k)) for k in ("x","edge_index","edge_attr")), smi
    smi=mols[2]
    row=ScoringFunction(use_vqe=False).score(smi).candidate_metadata
    assert row["gnn_model_provenance"] == predictor._task_provenance
    assert math.isclose(row["esol_logS"], row["esol_raw"]*ESOL_STD+ESOL_MEAN,abs_tol=1e-9)
    # Score metadata is the same dictionary propagated by constrained_workflow.
    row=dict(row,smiles=smi)
    new=explain_saved(row,"NR-AR","integrated_gradients")
    assert new["checkpoint_identity"]=="saved_checkpoint_hash_verified" and new["model_id"]==MASKED_TOX
    from data_storage.postgres_manager import get_postgres_manager, result_snapshot
    run=get_postgres_manager().get_run("3d4a0c5f-e276-4da5-84d8-513bacc0be01")
    assert run is not None, "Historical run missing"
    historical=result_snapshot(run)["candidates"][0]
    old=explain_saved(historical,"NR-AR","integrated_gradients")
    assert old["model_id"]==LEGACY_TOX and old["prediction_match"]
    esol=explain_saved(row,"solubility","integrated_gradients")
    assert esol["model_id"]==ESOL and esol["prediction_match"]
    report={"schema":"qdd_gnn_production_smoke_v1","saved_logit_max_abs_error":max(errors),
            "graph_equivalence_samples":len(mols),"candidate":row,
            "new_attribution":new,"historical_attribution":old,"esol_attribution":esol}
    path=Path("/app/data/gnn_production_smoke_v1.json")
    path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("MODEL INTEGRATION SMOKE PASSED",path)
    print("Saved logits max error:",max(errors))
    for item in (new,old,esol):
        print(item["model_id"], "prediction match",item["prediction_match"],"completeness",item["completeness_pass"])
if __name__=="__main__": main()
