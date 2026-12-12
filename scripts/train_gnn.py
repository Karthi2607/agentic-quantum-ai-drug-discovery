"""
GNN Training Script with MLflow tracking.
Run: python scripts/train_gnn.py --dataset tox21 --epochs 50 --mlflow
"""
import argparse, os, sys, json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))
from backend.ml_core.gnn_model import MolecularGNN, smiles_to_pyg
from backend.ml_core.mlflow_tracker import ExperimentTracker

try:
    import deepchem as dc
    from torch_geometric.data import DataLoader
    DEPS_OK = True
except ImportError:
    DEPS_OK = False

DATASET_CONFIG = {
    "tox21":  {"loader": lambda: dc.molnet.load_tox21(featurizer="Raw"),
               "task_type":"classification","n_tasks":12,"metric":"roc_auc"},
    "esol":   {"loader": lambda: dc.molnet.load_delaney(featurizer="Raw"),
               "task_type":"regression","n_tasks":1,"metric":"rmse"},
    "lipo":   {"loader": lambda: dc.molnet.load_lipo(featurizer="Raw"),
               "task_type":"regression","n_tasks":1,"metric":"rmse"},
    "bbbp":   {"loader": lambda: dc.molnet.load_bbbp(featurizer="Raw"),
               "task_type":"classification","n_tasks":1,"metric":"roc_auc"},
    "bace":   {"loader": lambda: dc.molnet.load_bace_classification(featurizer="Raw"),
               "task_type":"classification","n_tasks":1,"metric":"roc_auc"},
}

class GNNTask(nn.Module):
    def __init__(self, n_tasks, task_type, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.backbone   = MolecularGNN(hidden_dim=hidden_dim, num_outputs=1, dropout=dropout)
        self.task_heads = nn.ModuleList([nn.Linear(hidden_dim//2,1) for _ in range(n_tasks)])
        self.n_tasks    = n_tasks
        self.task_type  = task_type
    def forward(self, x, edge_index, batch):
        from torch_geometric.nn import global_mean_pool, global_add_pool
        h = F.relu(self.backbone.input_proj(x))
        for conv, norm in zip(self.backbone.convs, self.backbone.norms):
            res=h; h=conv(h,edge_index); h=norm(h); h=F.relu(h+res)
            h=F.dropout(h,p=self.backbone.dropout,training=self.training)
        g=torch.cat([global_mean_pool(h,batch),global_add_pool(h,batch)],dim=-1)
        g=self.backbone.readout(g)
        return torch.cat([head(g) for head in self.task_heads],dim=-1)

def to_pyg(dc_dataset, max_mols=None):
    out=[]
    for i in range(min(len(dc_dataset), max_mols or len(dc_dataset))):
        d=smiles_to_pyg(str(dc_dataset.X[i]))
        if d is None: continue
        y=torch.tensor(dc_dataset.y[i],dtype=torch.float)
        m=torch.tensor(dc_dataset.w[i]>0,dtype=torch.bool)
        d.y=y; d.mask=m; out.append(d)
    return out

def train_epoch(model,loader,opt,task_type,device):
    model.train(); losses=[]
    for b in loader:
        b=b.to(device); opt.zero_grad()
        out=model(b.x,b.edge_index,b.batch)
        y=b.y.view(out.shape); m=b.mask.view(out.shape)
        loss=(F.binary_cross_entropy_with_logits(out[m],y[m])
              if task_type=="classification" else F.mse_loss(out[m],y[m]))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); losses.append(loss.item())
    return float(np.mean(losses))

@torch.no_grad()
def evaluate(model,loader,task_type,device):
    model.eval(); P,L,M=[],[],[]
    for b in loader:
        b=b.to(device); out=model(b.x,b.edge_index,b.batch)
        P.append(out.cpu()); L.append(b.y.view(out.shape).cpu())
        M.append(b.mask.view(out.shape).cpu())
    P=torch.cat(P).numpy(); L=torch.cat(L).numpy(); M=torch.cat(M).numpy().astype(bool)
    if task_type=="classification":
        from sklearn.metrics import roc_auc_score
        aucs=[]
        for t in range(P.shape[-1] if P.ndim>1 else 1):
            p=P[:,t] if P.ndim>1 else P; l=L[:,t] if L.ndim>1 else L; m=M[:,t] if M.ndim>1 else M
            if m.sum()>0 and len(np.unique(l[m]))>1:
                aucs.append(roc_auc_score(l[m],1/(1+np.exp(-p[m]))))
        return float(np.mean(aucs)) if aucs else 0.0,"ROC-AUC"
    else:
        p=P.flatten(); l=L.flatten(); m=M.flatten()
        return float(np.sqrt(np.mean((p[m]-l[m])**2))),"RMSE"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="tox21",choices=list(DATASET_CONFIG))
    p.add_argument("--epochs",default=50,type=int)
    p.add_argument("--lr",default=1e-4,type=float)
    p.add_argument("--batch_size",default=32,type=int)
    p.add_argument("--hidden_dim",default=256,type=int)
    p.add_argument("--dropout",default=0.2,type=float)
    p.add_argument("--max_mols",default=None,type=int)
    p.add_argument("--out_dir",default="checkpoints")
    p.add_argument("--mlflow",action="store_true")
    args=p.parse_args()

    if not DEPS_OK:
        logger.error("pip install deepchem torch-geometric"); return

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg=DATASET_CONFIG[args.dataset]
    tracker=ExperimentTracker(f"gnn_{args.dataset}") if args.mlflow else type("T",(),{"active":False,"start_run":lambda s,**k:__import__("contextlib").nullcontext(),"log_metrics":lambda s,*a,**k:None,"log_params":lambda s,*a,**k:None,"log_model":lambda s,*a,**k:None,"log_artifact":lambda s,*a,**k:None})()

    logger.info(f"Loading {args.dataset}…")
    _,(tr,va,te),_=cfg["loader"]()
    train_dl=DataLoader(to_pyg(tr,args.max_mols),batch_size=args.batch_size,shuffle=True)
    val_dl  =DataLoader(to_pyg(va),batch_size=args.batch_size)
    test_dl =DataLoader(to_pyg(te),batch_size=args.batch_size)
    logger.info(f"Train:{len(train_dl.dataset)} Val:{len(val_dl.dataset)} Test:{len(test_dl.dataset)}")

    model=GNNTask(cfg["n_tasks"],cfg["task_type"],args.hidden_dim,args.dropout).to(device)
    opt  =Adam(model.parameters(),lr=args.lr,weight_decay=1e-5)
    sched=ReduceLROnPlateau(opt,patience=5,factor=0.5)
    n_params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Parameters: {n_params:,}")

    out_dir=Path(args.out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    best_val=None; best_epoch=0; history=[]

    for epoch in range(1,args.epochs+1):
        tl=train_epoch(model,train_dl,opt,cfg["task_type"],device)
        vm,mn=evaluate(model,val_dl,cfg["task_type"],device)
        sched.step(vm)
        is_best=(best_val is None or
                 (cfg["task_type"]=="classification" and vm>best_val) or
                 (cfg["task_type"]=="regression" and vm<best_val))
        if is_best:
            best_val=vm; best_epoch=epoch
            torch.save(model.state_dict(),out_dir/f"gnn_{args.dataset}_best.pt")
        if hasattr(tracker,"log_metrics"):
            tracker.log_metrics({"train_loss":tl,f"val_{mn.lower()}":vm},step=epoch)
        history.append({"epoch":epoch,"train_loss":tl,f"val_{mn.lower()}":vm})
        if epoch%5==0 or epoch==1:
            logger.info(f"Epoch {epoch:03d}/{args.epochs} | Loss:{tl:.4f} | Val {mn}:{vm:.4f}"+(" ←best" if is_best else ""))

    model.load_state_dict(torch.load(out_dir/f"gnn_{args.dataset}_best.pt"))
    tm,_=evaluate(model,test_dl,cfg["task_type"],device)
    logger.info(f"\nBest epoch:{best_epoch} | Val {mn}:{best_val:.4f} | Test {mn}:{tm:.4f}")
    logger.info(f"✅ Checkpoint: {out_dir}/gnn_{args.dataset}_best.pt")

if __name__=="__main__":
    main()
