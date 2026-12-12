"""Read-only DB smoke audit of actual trained checkpoint attributions.

Run in the backend container against an existing completed experiment.
Only writes a new diagnostic JSON, not the run or model weights.
"""
import argparse
import json
from pathlib import Path
from data_storage.postgres_manager import get_postgres_manager, result_snapshot
from ml_core.model_attribution import explain_saved

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--rank",type=int,default=1)
    args=parser.parse_args()
    run=get_postgres_manager().get_run(args.run_id)
    if run is None or run.status!="completed":
        raise RuntimeError("Completed run required")
    snap=result_snapshot(run) or {}
    matches=[c for c in snap.get("candidates",[]) if c.get("rank")==args.rank]
    if len(matches)!=1:
        raise RuntimeError("Unique saved candidate required")
    out=[]
    for target in ("solubility","NR-AR"):
        for method in ("integrated_gradients","atom_shapley"):
            result=explain_saved(matches[0],target,method)
            out.append(result)
            print(json.dumps({k:result[k] for k in
                ("target","method","prediction","baseline","attribution_sum","completeness_residual","completeness_pass","prediction_match")}),flush=True)
    path=Path("/app/data")/f"xai_smoke_{args.run_id[:8]}_M{args.rank}.json"
    path.write_text(json.dumps({"run_id":args.run_id,"rank":args.rank,"results":out},indent=2,allow_nan=False),encoding="utf-8")
    print(f"EXPORT: {path}",flush=True)
    if not all(r["completeness_pass"] and r["prediction_match"] for r in out):
        raise SystemExit("Attribution diagnostic did not pass all numerical checks; inspect JSON.")

if __name__=="__main__":
    main()
