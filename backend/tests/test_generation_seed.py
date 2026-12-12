import pytest
import torch
from ml_core.constrained_workflow import validate_generation_seed, graph_fallback, LeadPolicy, POLICY, REFERENCE
from scripts.train_selfies_vae import VAE

@pytest.mark.parametrize("seed", [0,42,101,202,303,4294967295])
def test_generation_seed_valid(seed):
    assert validate_generation_seed(seed) == seed

@pytest.mark.parametrize("seed", [-1,4294967296,True,42.5,"42",None])
def test_generation_seed_invalid(seed):
    with pytest.raises(ValueError):
        validate_generation_seed(seed)

def test_explicit_decoder_rng_matches_default_and_does_not_change_global_state():
    model=VAE(vocab_size=8,embed_dim=4,hidden_dim=8,latent_dim=4,max_len=8).eval()
    z=torch.zeros(3,4)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(101)
        expected_z=z+torch.randn_like(z)*0.2
        expected=model.decode(expected_z,temperature=0.3)
        before=torch.random.get_rng_state().clone()
        g=torch.Generator(device="cpu").manual_seed(101)
        actual_z=z+torch.randn(z.shape,dtype=z.dtype,device=z.device,generator=g)*0.2
        assert torch.equal(expected_z,actual_z)
        assert model.decode(actual_z,temperature=0.3,generator=g)==expected
        assert torch.equal(before,torch.random.get_rng_state())

def test_graph_fallback_explicit_seed_and_policy_unchanged():
    before=dict(POLICY)
    p=LeadPolicy()
    a=graph_fallback(REFERENCE,12,p,random_seed=101)
    b=graph_fallback(REFERENCE,12,p,random_seed=202)
    assert a and b and a==graph_fallback(REFERENCE,12,p,random_seed=101)
    assert a!=b
    assert all(r["generation_details"]["random_seed"]==101 for r in a)
    assert all(r["generation_details"]["random_seed"]==202 for r in b)
    assert POLICY==before

@pytest.mark.asyncio
async def test_api_enqueues_requested_seed(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock
    from api import main as api
    from cache import redis_client
    from reproducibility import tracker
    pool=SimpleNamespace(enqueue_job=AsyncMock())
    monkeypatch.setattr(api,'get_arq_pool',AsyncMock(return_value=pool))
    monkeypatch.setattr(api,'_db',MagicMock())
    monkeypatch.setattr(redis_client,'check_rate_limit',AsyncMock(return_value=(True,1)))
    monkeypatch.setattr(redis_client,'get_pipeline_cache',lambda: SimpleNamespace(set_status=AsyncMock()))
    fake=MagicMock();fake.capture.return_value={}
    monkeypatch.setattr(tracker,'ExperimentTracker',lambda **kwargs:fake)
    req=api.PipelineRequest(drug_name='Rofecoxib',target_protein='COX-2',disease='Inflammation',seed=202)
    await api.start_pipeline_v1(None,req,SimpleNamespace(email='test@example.invalid'))
    assert pool.enqueue_job.await_args.kwargs['generation_seed']==202
    assert api._db.create_run.call_args.kwargs['config']['generation_seed_requested']==202

@pytest.mark.asyncio
async def test_worker_forwards_requested_seed(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock
    from agents import orchestrator
    from workers import tasks
    from cache import redis_client
    from data_storage import postgres_manager
    run=AsyncMock(return_value={'status':'complete','agent_logs':[],'final_candidates':[]})
    monkeypatch.setattr(orchestrator,'run_pipeline',run)
    monkeypatch.setattr(postgres_manager,'get_postgres_manager',lambda:MagicMock())
    monkeypatch.setattr(redis_client,'get_pipeline_cache',lambda:SimpleNamespace(set_status=AsyncMock(),get_logs=AsyncMock(return_value=[]),append_log=AsyncMock()))
    monkeypatch.setattr(tasks,'_publish',AsyncMock())
    await tasks.run_pipeline_task({},'test','Rofecoxib','COX-2','Inflammation','test@example.invalid',generation_seed=303)
    assert run.await_args.kwargs['generation_seed']==303

@pytest.mark.asyncio
async def test_orchestrator_seed_in_run_state(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from agents import orchestrator
    invoke=AsyncMock(return_value={'status':'complete'})
    monkeypatch.setattr(orchestrator,'build_graph',lambda **kw:SimpleNamespace(ainvoke=invoke))
    await orchestrator.run_pipeline('Rofecoxib','COX-2','Inflammation',generation_seed=101)
    assert invoke.await_args.args[0]['generation_seed']==101
    await orchestrator.run_pipeline('Rofecoxib','COX-2','Inflammation')
    assert invoke.await_args.args[0]['generation_seed']==42
