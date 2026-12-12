"""Agent execution tests — mocked external dependencies."""
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from types import SimpleNamespace
from ml_core.constrained_workflow import REFERENCE, LeadPolicy, graph_fallback, prescreen, POLICY


def _make_state(**overrides):
    base = {
        "run_id": "test-run-001",
        "drug_name": "Aspirin",
        "target_protein": "COX-2",
        "disease": "Inflammation",
        "messages": [],
        "plan": {"generation_strategy": "exploration", "docking_candidates": 3},
        "research_focus": [],
        "ingestion_data": {}, "pubmed_articles": [], "rag_context": "", "kg_features": {},
        "molecules": [], "screened": [], "optimized_molecules": [], "optimization_result": {},
        "quantum_results": [], "docked": [], "final_candidates": [], "report": {},
        "current_agent": "start", "agent_logs": [], "errors": [],
        "status": "running", "created_at": "2025-01-01T00:00:00",
        "use_rag": True, "use_kg": True, "use_quantum": True, "use_optimization": True,
    }
    base.update(overrides)
    return base


class TestPlannerAgent:
    @pytest.mark.asyncio
    async def test_planner_returns_plan(self):
        from agents.orchestrator import planner_agent
        with patch("agents.orchestrator.get_llm") as mock_llm:
            mock_llm.return_value.ainvoke = AsyncMock(
                return_value=MagicMock(content='{"priority":"HIGH","generation_strategy":"exploration","docking_candidates":3}')
            )
            result = await planner_agent(_make_state())
        assert "plan" in result
        assert "messages" in result
        assert result["current_agent"] == "planner_done"

    @pytest.mark.asyncio
    async def test_planner_fallback_on_llm_error(self):
        from agents.orchestrator import planner_agent
        with patch("agents.orchestrator.get_llm") as mock_llm:
            mock_llm.return_value.ainvoke = AsyncMock(side_effect=Exception("LLM down"))
            result = await planner_agent(_make_state())
        assert "plan" in result
        assert isinstance(result["plan"], dict)


# External docking and learned predictions are mocked. The actual eligibility,
# prescreening, exact selection and final-record validation code runs.
@pytest.fixture
def pilot(monkeypatch, tmp_path):
    monkeypatch.setenv("QDD_DOCKING_WORKERS", "1")
    monkeypatch.setenv("QDD_DOCKING_CACHE", "0")
    from docking import docking_pipeline as d
    from agents import orchestrator as a
    policy = LeadPolicy()
    rows = graph_fallback(REFERENCE, 4, policy)
    assert len(rows) == 4
    pose = tmp_path / "mock.pdbqt"
    pose.write_text("MOCK TEST ONLY")
    meta = dict(receptor="mock", box_center=[1,2,3], box_size=[20]*3,
                seed=42, cpu=2, exhaustiveness=8, n_poses=9,
                energy_range=10, simulated=False)
    energies = {r["smiles"]: -9.0 - i*.1 for i,r in enumerate(rows)}
    calls = []
    def dock(s, receptor):
        calls.append(s)
        energy = -10.0 if s == policy.reference else energies.get(s,-9.0)
        return SimpleNamespace(success=True,method="AutoDock Vina",binding_energy=energy,
            metadata=dict(meta),poses=[{"mode":1,"energy":energy}],pose_file=str(pose),error=None)
    pipe = SimpleNamespace(dock=dock)
    monkeypatch.setattr(d,"DockingPipeline",lambda:pipe)
    monkeypatch.setattr(d,"configure_reference_target",lambda p,t:"mock")
    def score(s):
        return SimpleNamespace(composite_score=.73, admet_risk="low",alerts=[],
            candidate_metadata=dict(gnn_available=True,trained_tasks=["esol","tox21"],
                optimization_components=dict(low_toxicity=.8,bioavailability=.6,drug_likeness=1.,solubility=.4),
                optimization_risk_multiplier=1.,property_sources={},toxicity=.2,solubility=.4,
                bioavailability=.6,drug_likeness=1.))
    scorer = SimpleNamespace(score=score)
    monkeypatch.setattr(a,"ScoringFunction",lambda **kwargs:scorer)
    state = _make_state(drug_name="Rofecoxib",target_protein="COX-2",
        ingestion_data=dict(smiles=REFERENCE,cid=5090,chembl_id="CHEMBL122",sources=["pubchem","chembl"]),
        screened=rows)
    return SimpleNamespace(state=state,policy=policy,rows=rows,pose=pose,calls=calls,scorer=scorer,pipe=pipe)


def _prescreen_state(pilot, **overrides):
    pool, _, summary = prescreen(pilot.scorer,pilot.policy,pilot.rows,"COX-2",False)
    return dict(pilot.state,molecules=pool,optimization_result=summary,**overrides)


class TestOptimizationAgent:
    @pytest.mark.asyncio
    async def test_no_candidates_with_search_disabled_prescreens_reference(self,pilot):
        from agents.orchestrator import optimization_agent
        result = await optimization_agent(dict(pilot.state,screened=[],use_optimization=False))
        summary=result["optimization_result"]
        assert result["molecules"] == result["optimized_molecules"] == []
        assert summary["counts"]["selection_pool"] == 0 and summary["shortfall"] == 3
        assert pilot.calls == [pilot.policy.reference]

    @pytest.mark.asyncio
    async def test_disabled_search_still_prescreens_candidates(self,pilot):
        from agents.orchestrator import optimization_agent
        result=await optimization_agent(dict(pilot.state,use_optimization=False))
        summary=result["optimization_result"]
        assert summary["status"] == "disabled_by_ablation"
        assert result["optimized_molecules"] == []
        assert len(result["molecules"]) == 4 and len(pilot.calls)==5
        assert all(r["docking_success"] and r["selection_eligible"] for r in result["molecules"])

    @pytest.mark.asyncio
    async def test_runs_with_valid_candidates(self,pilot):
        from agents.orchestrator import optimization_agent
        result=await optimization_agent(pilot.state)
        summary=result["optimization_result"]
        assert result["status"] == "optimization_complete"
        assert summary["strategy_used"] == "bounded_graph_search"
        assert 0 < len(result["optimized_molecules"]) <= POLICY["graph_evaluation_budget"]
        assert summary["counts"]["docked"] <= POLICY["docking_budget"]
        assert all(pilot.policy.accepts(r["smiles"]) for r in result["molecules"]+result["optimized_molecules"])
        assert set(summary["selection_pool_smiles"]) == {r["smiles"] for r in result["molecules"]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("overrides",[{"drug_name":"Aspirin"},{"target_protein":"EGFR"},{"ingestion_data":{}}])
    async def test_invalid_reference_never_docks(self,pilot,overrides):
        from agents.orchestrator import optimization_agent
        with pytest.raises(ValueError):
            await optimization_agent(dict(pilot.state,**overrides))
        assert pilot.calls == []


class TestQuantumAgent:
    @pytest.mark.asyncio
    async def test_classical_fallback_when_disabled(self,pilot):
        from agents.orchestrator import quantum_agent
        state=_prescreen_state(pilot,use_quantum=False)
        with patch("agents.orchestrator.VQEOptimizer") as vqe:
            result=await quantum_agent(state)
            vqe.assert_not_called()
        meta=result["quantum_selection"]
        assert result["status"] == "quantum_complete"
        assert len(result["molecules"]) == 3 and meta["shortfall"] == 0
        assert meta["method"] == "classical_exact_ablation" and not meta["quantum_executed"]
        assert meta["objective_gap"] == 0 and result["quantum_results"] == []
        assert {r["smiles"] for r in result["molecules"]} <= set(state["optimization_result"]["selection_pool_smiles"])

    @pytest.mark.asyncio
    async def test_empty_candidates_handled(self):
        from agents.orchestrator import quantum_agent
        result=await quantum_agent(_make_state(molecules=[],use_quantum=False))
        assert result["status"] == "quantum_complete"
        assert result["molecules"] == [] and result["quantum_selection"]["shortfall"] == 3

    @pytest.mark.asyncio
    async def test_vqe_error_doesnt_kill_pipeline(self,pilot):
        from agents.orchestrator import quantum_agent, QAOAWarmStart
        state=_prescreen_state(pilot)
        with patch("agents.orchestrator.VQEOptimizer") as vqe, \
             patch.object(QAOAWarmStart,"optimise",side_effect=RuntimeError("mock QAOA error")), \
             patch.object(QAOAWarmStart,"cold_optimise",side_effect=RuntimeError("mock cold error")):
            vqe.return_value.run.side_effect=RuntimeError("mock VQE error")
            result=await quantum_agent(state)
        assert result["status"] == "quantum_complete" and len(result["molecules"]) == 3
        assert len(result["quantum_results"]) == 4
        assert all(r["error"]=="mock VQE error" and r["ground_state_energy"] is None for r in result["quantum_results"])
        meta=result["quantum_selection"]
        assert meta["method"] == "classical_exact_emergency_fallback" and not meta["quantum_executed"]
        assert meta["fallback_reason"] == "mock QAOA error" and meta["objective_gap"] == 0

    @pytest.mark.asyncio
    async def test_unvalidated_pool_rejected(self):
        from agents.orchestrator import quantum_agent
        with pytest.raises(ValueError,match="Selection outside eligible docking pool"):
            await quantum_agent(_make_state(molecules=[{"smiles":"CCO","score":.5}],use_quantum=False))


class TestDockingAgent:
    @pytest.mark.asyncio
    async def test_empty_molecules_returns_gracefully(self):
        from agents.orchestrator import docking_agent
        result=await docking_agent(_make_state(molecules=[]))
        assert result["status"] == "docking_complete" and result["docked"] == []

    @pytest.mark.asyncio
    async def test_missing_pose_rejected(self,pilot):
        from agents.orchestrator import docking_agent
        state=_prescreen_state(pilot)
        pilot.pose.unlink()
        with pytest.raises(ValueError,match="pose file missing"):
            await docking_agent(state)

    @pytest.mark.asyncio
    async def test_candidates_sorted_by_binding_and_prescreen_values_preserved(self,pilot):
        from agents.orchestrator import docking_agent
        state=_prescreen_state(pilot)
        originals=state["molecules"]
        state["molecules"]=[dict(r,binding_energy=-999.,selection_method="test") for r in reversed(originals)]
        n=len(pilot.calls)
        result=await docking_agent(state)
        assert len(pilot.calls)==n  # no redocking
        assert result["docked"] == result["final_candidates"]
        assert [r["binding_energy"] for r in result["docked"]] == sorted(r["binding_energy"] for r in originals)
        assert all(r["selection_method"]=="test" for r in result["docked"])

    @pytest.mark.asyncio
    async def test_outside_pool_rejected(self,pilot):
        from agents.orchestrator import docking_agent
        state=_prescreen_state(pilot)
        state["molecules"]=[{"smiles":"CCO","binding_energy":-999.}]
        n=len(pilot.calls)
        with pytest.raises(ValueError,match="Selection outside eligible docking pool"):
            await docking_agent(state)
        assert len(pilot.calls)==n

    @pytest.mark.asyncio
    async def test_failed_candidate_docking_not_selected(self,pilot):
        from agents.orchestrator import optimization_agent
        original=pilot.pipe.dock
        def fail_candidate(s,receptor):
            r=original(s,receptor)
            if s!=pilot.policy.reference:
                r.success=False; r.error="mock docking failure"
            return r
        pilot.pipe.dock=fail_candidate
        result=await optimization_agent(dict(pilot.state,use_optimization=False))
        summary=result["optimization_result"]
        assert result["molecules"]==[] and summary["shortfall"]==3
        assert len(summary["docking_attempts"])==4
        assert all(not r["docking_success"] and r["binding_energy"] is None for r in summary["docking_attempts"])
