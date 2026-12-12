"""Experimental rofecoxib/COX-2 constrained workflow (not clinical validation)."""
from __future__ import annotations
import math
import random
import time
from pathlib import Path
from collections import Counter
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, QED, rdFingerprintGenerator

REFERENCE = "CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1"
POLICY = dict(min_similarity=.2, min_size_ratio=.6, max_size_ratio=1.4,
              max_docking_gap=2., docking_weight=.6, property_weight=.4,
              docking_score_scale=10., similarity_weight=.2,
              generation_budget=30, graph_evaluation_budget=60,
              graph_rounds=3, docking_budget=18, simulator_cap=15, seed=42)
LIMITATIONS = [
    "Exploratory rofecoxib/COX-2 (5KIR) workflow; single docking seed.",
    "Eligibility and weights are provisional engineering rules, not validated medicinal chemistry criteria.",
    "ESOL and Tox21 outputs are uncalibrated ranking proxies; ADMET rules and QED are heuristics.",
    "Vina scores are not experimental affinities; no claim of efficacy, safety or synthetic feasibility.",
    "VQE uses a dimensionless descriptor surrogate; QAOA uses statevector simulation, not hardware or quantum advantage.",
]
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
KEYS = ("receptor","box_center","box_size","seed","cpu","exhaustiveness","n_poses","energy_range","simulated")

def validate_generation_seed(seed):
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError("generation seed must be an integer in [0, 4294967295]")
    return seed

def canonical(s):
    m = Chem.MolFromSmiles(s) if isinstance(s,str) and s else None
    if m is None or not m.GetNumHeavyAtoms() or len(Chem.GetMolFrags(m)) != 1:
        return None
    return Chem.MolToSmiles(m, isomericSmiles=True)

def verify_reference(name, target, data):
    from data_ingestion.target_registry import is_egfr_target, verify_egfr
    if is_egfr_target(target):
        return verify_egfr(name, target, data)
    import re
    if name.strip().casefold() != "rofecoxib" or re.sub(r"[^A-Z0-9]","",target.upper()) not in {
        "COX2","5KIR","PTGS2","CYCLOOXYGENASE2","PROSTAGLANDINENDOPEROXIDESYNTHASE2"
    }:
        raise ValueError("Experimental constrained mode is validated only for rofecoxib/COX-2 (5KIR)")
    if canonical(data.get("smiles")) != canonical(REFERENCE):
        raise ValueError("Missing or mismatched rofecoxib reference structure; no candidate generation")
    cid, chembl = data.get("cid"), data.get("chembl_id")
    if (cid is not None and str(cid)!="5090") or (chembl is not None and chembl!="CHEMBL122"):
        raise ValueError("Reference identifier mismatch")
    from data_ingestion.verified_reference import LOCAL_SOURCE, verify_local
    if LOCAL_SOURCE in (data.get("sources") or []):
        verify_local(data)
        identity_policy="known_rofecoxib_pinned_local_reference_v1"
    else:
        if not ((str(cid)=="5090" and "pubchem" in (data.get("sources") or [])) or
                (chembl=="CHEMBL122" and "chembl" in (data.get("sources") or []))):
            raise ValueError("No matching reference identifier and retrieval provenance")
        identity_policy="known_rofecoxib_structure_and_source_identifier"
    return dict(data, canonical_smiles=canonical(REFERENCE),
                identity_policy=identity_policy,
                identity_verified=True, receptor_pdb_id="5KIR")

class LeadPolicy:
    def __init__(self, reference=REFERENCE):
        self.reference = canonical(reference)
        if not self.reference:
            raise ValueError("Invalid reference")
        m = Chem.MolFromSmiles(self.reference)
        self.fp = FP.GetFingerprint(m)
        self.mw = Descriptors.MolWt(m)
        self.ha = m.GetNumHeavyAtoms()

    def check(self, s):
        m = Chem.MolFromSmiles(s) if isinstance(s,str) and s else None
        if m is None or not m.GetNumHeavyAtoms():
            return dict(smiles=s, eligible=False, reasons=["invalid_smiles"])
        s = Chem.MolToSmiles(m,isomericSmiles=True)
        mw,ha = float(Descriptors.MolWt(m)),m.GetNumHeavyAtoms()
        sim = float(DataStructs.TanimotoSimilarity(self.fp,FP.GetFingerprint(m)))
        rad = sum(a.GetNumRadicalElectrons() for a in m.GetAtoms())
        reasons=[]
        if len(Chem.GetMolFrags(m))!=1: reasons.append("multicomponent")
        if rad: reasons.append("radical_electrons")
        if any(a.GetAtomicNum() not in {1,6,7,8,9,16,17,35,53} for a in m.GetAtoms()):
            reasons.append("element_outside_review_scope")
        if not .6*self.ha <= ha <= 1.4*self.ha: reasons.append("heavy_atom_bounds")
        if not .6*self.mw <= mw <= 1.4*self.mw: reasons.append("molecular_weight_bounds")
        if sim < .2: reasons.append("reference_similarity")
        if mw>500 or Descriptors.MolLogP(m)>5 or Descriptors.NumHDonors(m)>5 or Descriptors.NumHAcceptors(m)>10:
            reasons.append("lipinski")
        if any(a.GetAtomicNum()==16 and a.GetTotalNumHs()>0 and
               any(b.GetBondType()==Chem.BondType.DOUBLE for b in a.GetBonds()) for a in m.GetAtoms()):
            reasons.append("sulfur_hydrogen_multiple_bond_review")
        if any(b.GetBondType()==Chem.BondType.DOUBLE and b.GetBeginAtom().GetAtomicNum()==16
               and b.GetEndAtom().GetAtomicNum()==16 for b in m.GetBonds()):
            reasons.append("sulfur_double_bond_review")
        if not AllChem.MMFFHasAllMoleculeParams(Chem.AddHs(m)):
            reasons.append("mmff_parameter_coverage")
        return dict(smiles=s,eligible=not reasons,reasons=reasons,molecular_weight=mw,
                    heavy_atoms=ha,reference_similarity=sim,radical_electrons=rad,qed=float(QED.qed(m)))

    def accepts(self,s):
        return self.check(s)["eligible"]

def graph_neighbors(s):
    """Bounded explicit atom/bond edits; no string slicing or crossover."""
    m=Chem.MolFromSmiles(s)
    if m is None: return []
    proposals={}
    def add(rw,kind):
        try:
            mol=rw.GetMol()
            Chem.SanitizeMol(mol)
            Chem.AssignStereochemistry(mol,cleanIt=True,force=True)
            if not sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
                v=canonical(Chem.MolToSmiles(mol,isomericSmiles=True))
                if v and v!=s: proposals.setdefault(v,kind)
        except (ValueError,RuntimeError):
            pass
    for a in m.GetAtoms():
        i=a.GetIdx()
        # Aromatic CH -> ring N. Exclude non-CH positions and stereocenters.
        if a.GetAtomicNum()==6 and a.GetIsAromatic() and a.GetTotalNumHs()==1:
            rw=Chem.RWMol(m)
            b=Chem.Atom(7); b.SetIsAromatic(True); b.SetNoImplicit(True)
            rw.ReplaceAtom(i,b); add(rw,"aromatic_CH_to_N")
        # Single bond attachment to aromatic CH or saturated carbon bearing H.
        if a.GetAtomicNum()==6 and a.GetTotalNumHs()>0 and a.GetChiralTag()==Chem.ChiralType.CHI_UNSPECIFIED and (
            a.GetIsAromatic() or all(b.GetBondType()==Chem.BondType.SINGLE for b in a.GetBonds())
        ):
            for atomic_num in (6,9,8):
                rw=Chem.RWMol(m)
                j=rw.AddAtom(Chem.Atom(atomic_num)); rw.AddBond(i,j,Chem.BondType.SINGLE)
                add(rw,"single_bond_attachment")
        # Only terminal carbon/halogen with one single bond; never remove a ring atom.
        if a.GetAtomicNum() in {6,9,17,35,53} and not a.IsInRing() and a.GetDegree()==1 and a.GetBonds()[0].GetBondType()==Chem.BondType.SINGLE:
            rw=Chem.RWMol(m); rw.RemoveAtom(i); add(rw,"terminal_atom_removal")
    return sorted(proposals.items())

def graph_fallback(seed,n,policy,exclude=(),random_seed=42):
    """Generate accepted neighbors with explicit provenance and deterministic ordering."""
    seen={policy.reference,*exclude}
    out=[]
    frontier=[seed]
    rng=random.Random(validate_generation_seed(random_seed))
    for _ in range(3):
        nxt=[]
        for parent in frontier[:12]:
            edits=graph_neighbors(parent)
            rng.shuffle(edits)
            for s,kind in edits[:40]:
                if s in seen: continue
                seen.add(s)
                if not policy.accepts(s): continue
                row=policy.check(s)
                out.append(dict(smiles=s,source="graph_fallback",tanimoto=row["reference_similarity"],
                                generation_details=dict(parent_smiles=parent,graph_edit=kind,random_seed=random_seed)))
                nxt.append(s)
                if len(out)>=n: return out
        frontier=nxt
        if not frontier: break
    return out

def property_row(scorer,row,policy):
    check=policy.check(row.get("smiles"))
    if not check["eligible"]: raise ValueError("Chemical eligibility failed")
    r=scorer.score(check["smiles"])
    meta=dict(r.candidate_metadata)
    if not meta.get("gnn_available") or not {"esol","tox21"}.issubset(meta.get("trained_tasks") or []):
        raise ValueError("Both trained GNN tasks required")
    parts=dict(meta["optimization_components"])
    parts["drug_likeness"]=check["qed"]
    weights=dict(low_toxicity=.4,bioavailability=.25,drug_likeness=.2,solubility=.15)
    if any(not isinstance(parts.get(k),(int,float)) or not math.isfinite(parts[k]) or not 0<=parts[k]<=1 for k in weights):
        raise ValueError("Invalid or missing property component")
    risk=meta["optimization_risk_multiplier"]
    if not isinstance(risk,(int,float)) or not math.isfinite(risk) or not 0<=risk<=1:
        raise ValueError("Invalid risk multiplier")
    value=float(risk*sum(weights[k]*parts[k] for k in weights))
    # Keep original provenance intact but relabel the actual ranking fields.
    out=dict(row,**check)
    out.update(meta)
    out.update(score=value,property_score=value,drug_likeness=check["qed"],
               original_heuristic_score=r.composite_score,property_provenance=meta,
               property_sources=dict(meta.get("property_sources") or {},drug_likeness="rdkit_qed"),
               optimization_objective="qdd_constrained_property_qed_v1",
               optimization_components=parts,optimization_weights=weights,
               admet_risk=r.admet_risk,alerts=r.alerts,binding_energy=None)
    return out

def rank(rows):
    return sorted(rows,key=lambda r:(-r["property_score"],-r["reference_similarity"],r["smiles"]))

def graph_search(scorer,policy,rows,enabled=True,generation_seed=42):
    generation_seed=validate_generation_seed(generation_seed)
    rows=rank(rows)
    if not enabled: return [],{"status":"disabled_by_ablation","n_evaluated":0,"graph_rounds":0,"rejections":{}}
    seen={policy.reference,*[r["smiles"] for r in rows]}
    new=[]; rejects=Counter(); rng=random.Random(generation_seed); calls=0; rounds=0; failures=[]
    frontier=[dict(smiles=policy.reference,source="reference_control")]+rows[:7]
    for _ in range(POLICY["graph_rounds"]):
        rounds+=1; accepted=[]
        for parent in frontier:
            edits=graph_neighbors(parent["smiles"]);rng.shuffle(edits)
            for s,kind in edits[:16]:
                if calls>=POLICY["graph_evaluation_budget"]: break
                if s in seen: continue
                seen.add(s)
                check=policy.check(s)
                if not check["eligible"]:
                    rejects.update(check["reasons"]); continue
                calls+=1
                try:
                    row=property_row(scorer,dict(smiles=s,source="graph_optimization",optimized=True,
                         generation_details=dict(parent_smiles=parent["smiles"],parent_source=parent["source"],
                                                 graph_edit=kind,random_seed=generation_seed)),policy)
                except Exception as exc:
                    failures.append(dict(smiles=s,error=str(exc)));continue
                accepted.append(row);new.append(row)
            if calls>=POLICY["graph_evaluation_budget"]: break
        if not accepted or calls>=POLICY["graph_evaluation_budget"]: break
        frontier=rank(accepted)[:8]
    return rank(new),dict(status="completed",n_evaluated=calls,graph_rounds=rounds,
                          rejections=dict(rejects),scoring_failures=failures)

def docking_budget(rows):
    """Round robin over generation origins, then preserve untested records."""
    groups={}
    for r in rank(rows): groups.setdefault(r["source"],[]).append(r)
    chosen=[]
    while groups and len(chosen)<POLICY["docking_budget"]:
        for key in sorted(list(groups)):
            chosen.append(groups[key].pop(0))
            if not groups[key]: del groups[key]
            if len(chosen)>=POLICY["docking_budget"]: break
    return chosen

def dock_one(pipeline,receptor,row,pdb_id="5KIR"):
    from docking.docking_cache import cached_dock
    return format_dock_result(row,cached_dock(pipeline,row["smiles"],receptor),pdb_id)

def format_dock_result(row,result,pdb_id="5KIR"):
    meta=result.metadata or {}
    e=result.binding_energy
    ok=bool(result.success and result.method=="AutoDock Vina" and meta.get("simulated") is False
            and isinstance(e,(float,int)) and math.isfinite(e) and result.poses
            and result.pose_file and Path(result.pose_file).is_file())
    return dict(row,docking_success=ok,binding_energy=float(e) if ok else None,
                docking_poses=result.poses if ok else [],docking_method=result.method,
                docking_metadata=meta,docking_pose_file=result.pose_file if ok else None,
                docking_error=None if ok else (result.error or "Unverified Vina result"),
                docking_receptor_pdb_id=pdb_id,selection_eligible=False)

def comparable(a,b):
    return all(k in a and k in b and a[k]==b[k] for k in KEYS)


def binding_informed_allocation(rows, control, evaluate, enabled=True, evaluate_many=None):
    """Experimental fixed-budget policy; only the validated single-hop VAE case.
    All direct evaluations happen before child allocation. Unknown/failed parent
    evidence ranks last; never use a predicted or fabricated docking score.
    """
    audit = dict(policy="qdd_binding_informed_allocation_v1", applied=False,
                 direct_slots=9, graph_slots=9, max_children_per_root=2,
                 parent_observations={}, graph_lineage_counts={})
    batch = evaluate_many if evaluate_many is not None else lambda items: [evaluate(row) for row in items]
    def legacy(reason):
        audit.update(policy="legacy_source_round_robin", fallback_reason=reason)
        return batch(docking_budget(rows)), audit

    if not enabled or POLICY["docking_budget"] != 18:
        return legacy("disabled_or_different_budget")
    direct = rank([r for r in rows if r["source"] == "selfies_vae_trained"])
    graph = rank([r for r in rows if r["source"] == "graph_optimization"])
    if len(direct) < 9 or len(direct) + len(graph) != len(rows):
        return legacy("unsupported_source_mix_or_insufficient_direct_candidates")
    selected_direct = direct[:9]
    direct_ids = {r["smiles"] for r in selected_direct}
    root_ref = control["smiles"]
    family = {}
    for row in graph:
        parent = (row.get("generation_details") or {}).get("parent_smiles")
        if parent not in direct_ids and parent != root_ref:
            return legacy("parent_not_in_first_stage_or_multihop")
        family.setdefault(parent, []).append(row)
    if not family or len(family) > 9 or sum(min(2, len(g)) for g in family.values()) < 9:
        return legacy("insufficient_or_excess_families_for_fixed_cap")
    if len({r["smiles"] for r in rows}) != len(rows):
        raise ValueError("Duplicate molecular identities in docking pool")

    # First-pass order and tie-breaking reproduce the fixed-cohort pilot.
    order = sorted(family, key=lambda p: (-family[p][0]["property_score"],
                                         -family[p][0]["reference_similarity"], p))
    attempted = batch(selected_direct)
    observations = {}
    for row in [control] + attempted:
        p = row["smiles"]
        if p not in family:
            continue
        e = row.get("binding_energy")
        ok = (row.get("docking_success") is True and isinstance(e, (int, float))
              and math.isfinite(e) and comparable(control["docking_metadata"], row.get("docking_metadata") or {}))
        composite = None
        if ok:
            gap = e - control["binding_energy"]
            composite = (POLICY["property_weight"] * row["property_score"]
                         + POLICY["docking_weight"] * max(0., min(1., .5-gap/POLICY["docking_score_scale"])))
        observations[p] = dict(binding_energy=float(e) if ok else None,
                               composite_score=composite, comparable=ok)
    def extra_key(p):
        value = observations[p]["composite_score"]
        child = family[p][1]
        return (value is None, -value if value is not None else 0.,
                -child["property_score"], -child["reference_similarity"], p)
    second = sorted([p for p in order if len(family[p]) > 1], key=extra_key)
    children = [family[p][0] for p in order] + [family[p][1] for p in second[:9-len(order)]]
    counts = Counter(r["generation_details"]["parent_smiles"] for r in children)
    if len(children) != 9 or max(counts.values()) > 2:
        raise RuntimeError("Invalid binding-informed docking allocation")
    audit.update(applied=True, parent_observations=observations, graph_lineage_counts=dict(counts),
                 direct_smiles=[r["smiles"] for r in selected_direct],
                 graph_smiles=[r["smiles"] for r in children],
                 exploration_children_per_root=1,
                 reference_control_outside_budget=True,
                 parent_exploitation="observed_parent_composite")
    attempted.extend(batch(children))
    return attempted, audit


def prescreen(scorer,policy,rows,target,enabled=True,generation_seed=42):
    generation_seed=validate_generation_seed(generation_seed)
    from docking.docking_pipeline import DockingPipeline,configure_reference_target
    from data_ingestion.target_registry import is_egfr_target, configure_target, limitations_for, SMILES
    from ml_core.parallel_docking import worker_configuration, run_ordered, isolated_dock
    requested_workers, workers, cpu_capacity = worker_configuration()
    docking_execution = dict(schema="qdd_parallel_docking_v1", requested_workers=requested_workers,
                             effective_workers=workers, cpu_capacity=cpu_capacity,
                             scope="per_prescreen_run", stages=[])
    started=time.perf_counter()
    # Revalidate all incoming candidates, including disabled-optimization ablation.
    seen={policy.reference}; valid=[]; rejected=[]
    for r in rows:
        c=policy.check(r.get("smiles"))
        if not c["eligible"] or c["smiles"] in seen:
            rejected.append(c);continue
        seen.add(c["smiles"]);valid.append(property_row(scorer,r,policy))
    control=property_row(scorer,dict(smiles=policy.reference,source="reference_control"),policy)
    new,search=graph_search(scorer,policy,valid,enabled,generation_seed=generation_seed)
    combined=rank(valid+new)
    egfr = is_egfr_target(target)
    if egfr and policy.reference != canonical(SMILES):
        raise ValueError("EGFR reference policy mismatch")
    pipe=DockingPipeline();receptor=configure_target(pipe,target) if egfr else configure_reference_target(pipe,target)
    pdb_id="1M17" if egfr else "5KIR"
    def dock_row(row):
        return dock_one(pipe,receptor,row,pdb_id) if egfr else dock_one(pipe,receptor,row)
    stage_started=time.perf_counter()
    control=dock_row(control)
    docking_execution["stages"].append(dict(stage="reference", jobs=1, wall_seconds=time.perf_counter()-stage_started))
    if not control["docking_success"]: raise RuntimeError("Reference docking failed: "+str(control["docking_error"]))
    def postscore(r):
        if egfr and r.get("docking_receptor_pdb_id") != pdb_id:
            raise RuntimeError("EGFR docking result target mismatch")
        if r["docking_success"] and comparable(control["docking_metadata"],r["docking_metadata"]):
            gap=r["binding_energy"]-control["binding_energy"]
            r.update(docking_gap_vs_reference=gap,selection_eligible=gap<=POLICY["max_docking_gap"],
                     docking_rank_component=max(0.,min(1.,.5-gap/POLICY["docking_score_scale"])))
            r["score"]=POLICY["docking_weight"]*r["docking_rank_component"]+POLICY["property_weight"]*r["property_score"]
        elif r["docking_success"]:
            r["selection_error"]="Docking settings mismatch"
        return r
    def evaluate(row):
        return postscore(dock_row(row))
    def evaluate_many(items):
        items=list(items)
        t=time.perf_counter()
        from ml_core.cache_first_docking import enabled as cache_first_enabled, try_hit, dispatch
        routing={}
        if workers == 1:
            out=[evaluate(row) for row in items]
        elif cache_first_enabled():
            def hit(row):
                result=try_hit(pipe,row["smiles"],receptor)
                return None if result is None else (format_dock_result(row,result,pdb_id) if egfr else format_dock_result(row,result))
            raw,routing=dispatch(items,hit,lambda row: isolated_dock(row,target),run_ordered,workers)
            out=[postscore(r) for r in raw]
        else:
            out=[postscore(r) for r in run_ordered(items,lambda row: isolated_dock(row,target),workers)]
        sources={row.get("source") for row in items}
        stage = "direct" if sources=={"selfies_vae_trained"} else "graph" if sources=={"graph_optimization"} else "mixed"
        docking_execution["stages"].append(dict(stage=stage,jobs=len(items),wall_seconds=time.perf_counter()-t,**routing))
        return out
    attempted, allocation = binding_informed_allocation(combined, control, evaluate, enabled, evaluate_many=evaluate_many)
    cache_records=[(r.get("docking_metadata") or {}).get("cache") or {} for r in [control]+attempted]
    docking_execution["cache"] = dict(schema="qdd_docking_cache_v1",
        hits=sum(c.get("status")=="hit" for c in cache_records),
        misses=sum(c.get("status") in ("miss","invalidated_miss","miss_store_failed") for c in cache_records),
        invalidated=sum(c.get("status")=="invalidated_miss" for c in cache_records),
        stored=sum(c.get("stored") is True for c in cache_records),
        physical_successes=sum(r["docking_success"] and c.get("status")!="hit" for r,c in zip([control]+attempted,cache_records)),
        uncached=sum(not c for c in cache_records), requests=len(cache_records))
    eligible=sorted([r for r in attempted if r["selection_eligible"]],key=lambda r:(-r["score"],r["smiles"]))
    pool=eligible[:POLICY["simulator_cap"]]
    attempted_smiles={r["smiles"] for r in attempted}
    best_seed=max([r["property_score"] for r in valid],default=None)
    best=max([r["property_score"] for r in combined],default=None)
    summary=dict(search,strategy_used="bounded_graph_search" if enabled else "graph_search_disabled",
                 objective_kind="qdd_constrained_property_qed_v1",selection_objective="qdd_docking_informed_v1",
                 policy=dict(POLICY,seed=generation_seed),generation_seed=generation_seed,reference_control=control,revalidated_rejections=rejected,
                 docking_allocation=allocation,docking_execution=docking_execution,
                 scored_pool=combined,docking_attempts=attempted,
                 not_docked_smiles=[r["smiles"] for r in combined if r["smiles"] not in attempted_smiles],
                 excluded_by_simulator_cap=[r["smiles"] for r in eligible[POLICY["simulator_cap"]:]],
                 selection_pool_smiles=[r["smiles"] for r in pool],
                 counts=dict(screened=len(valid),graph_generated=len(new),docked=len(attempted),
                             docking_success=sum(r["docking_success"] for r in attempted),
                             eligible=len(eligible),selection_pool=len(pool)),
                 requested_selection=3,shortfall=max(0,3-len(pool)),best_score=best,
                 seed_best_score=best_seed,improvement=best-best_seed if best is not None and best_seed is not None else None,
                 n_iterations=search["graph_rounds"],runtime_seconds=time.perf_counter()-started,
                 limitations=limitations_for(target,LIMITATIONS)+(["Verified docking cache hits reuse prior Vina evidence; no fresh docking or preparation for those hits."] if docking_execution["cache"]["hits"] else []))
    return pool,new,summary

def validated_selected(selected,summary):
    """Reuse real prescreen poses, not independent redocking or pose-recovery validation."""
    allowed={r["smiles"]:r for r in summary.get("docking_attempts",[]) if r.get("selection_eligible") and r["smiles"] in set(summary.get("selection_pool_smiles",[]))}
    output=[]; seen=set()
    for r in selected:
        s=r["smiles"]; original=allowed.get(s)
        if s in seen or original is None: raise ValueError("Selection outside eligible docking pool")
        if not original.get("docking_success") or not Path(original["docking_pose_file"]).is_file():
            raise ValueError("Selected prescreen pose file missing")
        seen.add(s)
        # Preserve scientific docking fields from validated original; add only quantum/selection fields.
        output.append(dict(original,**{k:v for k,v in r.items() if k.startswith(("quantum_","selection_")) and k!="selection_eligible"}))
    return sorted(output,key=lambda r:(r["binding_energy"],r["smiles"]))
