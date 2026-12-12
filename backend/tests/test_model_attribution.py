"""Numerical unit tests on known functions; no pretend trained checkpoints."""
import math
import numpy as np
import pytest
import torch

from ml_core.model_attribution import (
    integrated_gradients, atom_shapley, batch_forward,
    saved_output, AttributionError, close, TOX21, file_digest
)

@pytest.fixture
def inputs():
    return torch.tensor([[1.,2.],[-3.,4.],[2.,-1.]])

def linear(x):
    return (x * torch.tensor([2.,-1.])).sum((1,2)) + 3

def interaction(x):
    return x[:,0,0]*x[:,1,0] + x[:,2,0]**2 + 7

def test_ig_linear_exact(inputs):
    r=integrated_gradients(linear,inputs)
    expected=(inputs*torch.tensor([2.,-1.])).sum(1)
    assert r["completeness_pass"]
    assert r["baseline"]==3
    assert np.allclose(r["atom_values"],expected.numpy(),atol=1e-6)
    assert np.allclose(np.sum(r["atom_feature_values"],axis=0),r["feature_values"])

def test_ig_nonlinear_exact(inputs):
    r=integrated_gradients(interaction,inputs)
    assert r["completeness_pass"]
    assert np.allclose(r["atom_values"],[-1.5,-1.5,4.],atol=1e-6)

def test_ig_zero_model(inputs):
    r=integrated_gradients(lambda x:x.sum((1,2))*0+4,inputs)
    assert r["completeness_pass"]
    assert r["atom_values"]==[0.,0.,0.]

def test_ig_sigmoid(inputs):
    r=integrated_gradients(lambda x:torch.sigmoid(linear(x)),inputs)
    assert r["completeness_pass"]
    assert 0<=r["prediction"]<=1

def test_shapley_additive_exact(inputs):
    r=atom_shapley(linear,inputs,permutations=8)
    assert r["completeness_pass"]
    assert np.allclose(r["atom_values"],[0.,-10.,5.],atol=1e-6)
    assert np.allclose(r["sampling_standard_error"],0)

def test_shapley_interaction_telescopes(inputs):
    r=atom_shapley(interaction,inputs)
    assert r["completeness_pass"]
    assert math.isclose(sum(r["atom_values"]),1.,abs_tol=1e-6)
    assert r["atom_values"][2]==4.
    assert r["sampling_standard_error"][0]>0.
    assert r["sampling_standard_error"][2]==0.

def test_shapley_seed_repeatable(inputs):
    assert atom_shapley(interaction,inputs,8)==atom_shapley(interaction,inputs,8)

def test_shapley_budget(inputs):
    with pytest.raises(AttributionError):
        atom_shapley(linear,inputs,33)

def test_nonfinite_rejected(inputs):
    with pytest.raises(AttributionError):
        integrated_gradients(lambda x:x.sum((1,2))*float("nan"),inputs)

class EdgeAware(torch.nn.Module):
    def forward(self,x,edge_index,batch):
        # Explicit graph interaction, independently aggregated per graph.
        assert torch.equal(batch[edge_index[0]],batch[edge_index[1]])
        edge_values=x[edge_index[0],0]*x[edge_index[1],0]
        result=torch.zeros(int(batch.max())+1,device=x.device)
        result=result.index_add(0,batch[edge_index[0]],edge_values)
        return {"solubility":result}

def test_batch_edges_match_individual(inputs):
    edges=torch.tensor([[0,1,1,2],[1,0,2,1]])
    xs=torch.stack([inputs,2*inputs,inputs*0])
    m=EdgeAware()
    a=batch_forward(m,xs,edges,"solubility")
    b=torch.cat([batch_forward(m,x[None],edges,"solubility") for x in xs])
    assert torch.equal(a,b)
    assert torch.equal(batch_forward(m,xs,edges,"solubility",True),torch.sigmoid(a))

def test_saved_esol_provenance():
    c={"gnn_available":True,"trained_tasks":["esol"],"esol_raw":-0.8,
       "property_sources":{"esol_raw":"gnn_esol_training_target_scale_unverified"}}
    assert saved_output(c,"solubility")==-0.8
    c["property_sources"]={}
    with pytest.raises(AttributionError): saved_output(c,"solubility")

def test_saved_tox21_requires_trained_source():
    c={"gnn_available":True,"trained_tasks":["tox21"],
       "tox21_endpoints":dict.fromkeys(TOX21,.2),
       "property_sources":{"tox21_endpoints":"gnn_tox21_sigmoid_assay_scores_uncalibrated"}}
    assert all(saved_output(c,t)==.2 for t in TOX21)
    c["trained_tasks"]=[]
    with pytest.raises(AttributionError): saved_output(c,TOX21[0])

def test_nonfinite_saved_prediction():
    c={"gnn_available":True,"trained_tasks":["esol"],"esol_raw":float("inf"),
       "property_sources":{"esol_raw":"gnn_esol_training_target_scale_unverified"}}
    with pytest.raises(AttributionError): saved_output(c,"solubility")

def test_prediction_match_tolerance():
    assert close(.2,.200001)
    assert not close(.2,.201)
    assert not close(float("nan"),.2)

def test_checkpoint_hash(tmp_path):
    p=tmp_path/"model.pt"
    p.write_bytes(b"abc")
    assert file_digest(p)=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
