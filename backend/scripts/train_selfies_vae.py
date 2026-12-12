#!/usr/bin/env python3
"""QDD experimental SELFIES VAE v1. Train/evaluate only; no live integration.
Checkpoint includes model config, vocabulary and weights. No synthetic data.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader
import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

PAD, BOS, EOS = 0, 1, 2
SPECIAL = ['<PAD>', '<BOS>', '<EOS>']
VERSION = 'qdd_selfies_vae_v1'


def canonical(s):
    try:
        m = Chem.MolFromSmiles(s)
        if m is None or not m.GetNumHeavyAtoms() or len(Chem.GetMolFrags(m)) != 1:
            return None
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def load_corpus(data_dir, max_len):
    molecules = {}
    stats = {}
    for name in ['tox21.csv.gz', 'delaney-processed.csv']:
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        opener = gzip.open if name.endswith('.gz') else open
        counts = Counter()
        with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            col = next((c for c in (reader.fieldnames or []) if c.strip().lower() in ('smiles', 'canonical_smiles')), None)
            if col is None:
                raise ValueError(f'{name}: no SMILES column in {reader.fieldnames}')
            for row in reader:
                counts['rows'] += 1
                smi = canonical((row.get(col) or '').strip())
                if not smi:
                    counts['invalid_or_multicomponent'] += 1
                    continue
                if smi in molecules:
                    counts['duplicate'] += 1
                    continue
                try:
                    tokens = list(sf.split_selfies(sf.encoder(smi)))
                    if not tokens or canonical(sf.decoder(''.join(tokens))) != smi:
                        counts['roundtrip_failed'] += 1
                        continue
                    if len(tokens) + 2 > max_len:
                        counts['too_long'] += 1
                        continue
                except Exception:
                    counts['encoding_failed'] += 1
                    continue
                molecules[smi] = tokens
                counts['accepted_unique'] += 1
        stats[name] = dict(counts)
    return molecules, stats


def split_corpus(mols, seed):
    # Molecular-disjoint random split, NOT a scaffold-disjoint evaluation.
    keys = sorted(mols)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    if n < 100:
        raise ValueError(f'Only {n} usable molecules; need at least 100')
    n_val = max(1, n // 10)
    return {'train': keys[:n-2*n_val], 'val': keys[n-2*n_val:n-n_val], 'test': keys[n-n_val:]}


class VAE(nn.Module):
    def __init__(self, vocab_size, embed_dim=96, hidden_dim=192, latent_dim=64, max_len=96):
        super().__init__()
        self.latent_dim, self.max_len = latent_dim, max_len
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.encoder = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.mu = nn.Linear(2*hidden_dim, latent_dim)
        self.logvar = nn.Linear(2*hidden_dim, latent_dim)
        self.init_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.GRU(embed_dim+latent_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def encode(self, x):
        lengths = x.ne(PAD).sum(1).cpu()
        packed = pack_padded_sequence(self.embed(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.encoder(packed)
        h = torch.cat((h[-2], h[-1]), dim=-1)
        return self.mu(h), self.logvar(h).clamp(-12, 8)

    def forward(self, x, stochastic=True):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5*lv).exp() if stochastic else mu
        inputs = self.embed(x[:, :-1])
        inputs = torch.cat((inputs, z.unsqueeze(1).expand(-1, inputs.size(1), -1)), dim=-1)
        y, _ = self.decoder(inputs, torch.tanh(self.init_hidden(z)).unsqueeze(0))
        return self.output(y), mu, lv

    @torch.no_grad()
    def decode(self, z, temperature=1.0, greedy=False, generator=None):
        h = torch.tanh(self.init_hidden(z)).unsqueeze(0)
        token = torch.full((z.size(0),), BOS, device=z.device, dtype=torch.long)
        finished = torch.zeros_like(token, dtype=torch.bool)
        seq = []
        for _ in range(self.max_len - 1):
            inp = torch.cat((self.embed(token), z), dim=-1).unsqueeze(1)
            out, h = self.decoder(inp, h)
            logits = self.output(out[:, 0])
            logits[:, [PAD, BOS]] = -torch.inf
            token = logits.argmax(-1) if greedy else torch.multinomial((logits/temperature).softmax(-1), 1, generator=generator).squeeze(1)
            token = torch.where(finished, torch.full_like(token, EOS), token)
            seq.append(token)
            finished |= token.eq(EOS)
            if finished.all().item():
                break
        return torch.stack(seq, 1).cpu().tolist()


def decode_smiles(ids, vocab):
    # Incomplete sequences and empty molecules count as invalid.
    if EOS not in ids:
        return None
    tokens = ids[:ids.index(EOS)]
    if not tokens or any(i < 3 or i >= len(vocab) for i in tokens):
        return None
    try:
        return canonical(sf.decoder(''.join(vocab[i] for i in tokens)))
    except Exception:
        return None


def encode_rows(keys, mols, vocab, max_len):
    lookup = {t:i for i,t in enumerate(vocab)}
    rows, supported = [], []
    for s in keys:
        if any(t not in lookup for t in mols[s]):
            continue
        ids = [BOS] + [lookup[t] for t in mols[s]] + [EOS]
        rows.append(ids + [PAD]*(max_len-len(ids)))
        supported.append(s)
    if not rows:
        raise ValueError('No encodable molecules in split')
    return torch.tensor(rows, dtype=torch.long), supported


def epoch(model, loader, device, beta, optimizer=None):
    training = optimizer is not None
    model.train(training)
    ce_total = kl_total = 0.0
    ntokens = nrows = 0
    with torch.set_grad_enabled(training):
        for x in loader:
            x = x.to(device)
            # Trim right padding to longest sequence in batch.
            x = x[:, :int(x.ne(PAD).sum(1).max().item())]
            logits, mu, lv = model(x, stochastic=training)
            target = x[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1), ignore_index=PAD, reduction='sum')
            count = int(target.ne(PAD).sum().item())
            kl = -0.5 * (1 + lv - mu.square() - lv.exp()).sum(1)
            loss = ce/count + beta*kl.mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            ce_total += ce.item()
            kl_total += kl.sum().item()
            ntokens += count
            nrows += x.size(0)
    return {'reconstruction_ce_per_token': ce_total/ntokens, 'kl_per_molecule': kl_total/nrows}


@torch.no_grad()
def evaluate_generation(model, x_test, test_keys, train_keys, vocab, device, n_samples, seed):
    model.eval()
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    raw = []
    for start in range(0, n_samples, 64):
        z = torch.randn(min(64,n_samples-start), model.latent_dim, device=device)
        raw.extend(model.decode(z, temperature=0.9))
    decoded = [decode_smiles(ids, vocab) for ids in raw]
    valid = [s for s in decoded if s is not None]
    unique = set(valid)
    train = set(train_keys)
    novel = unique - train
    scaffolds = set()
    for s in unique:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
        if sc:
            scaffolds.add(sc)
    # Free-running reconstruction, not teacher-forced accuracy.
    count = min(256, len(test_keys))
    exact = 0
    for start in range(0, count, 64):
        mu, _ = model.encode(x_test[start:min(start+64,count)].to(device))
        pred = [decode_smiles(ids,vocab) for ids in model.decode(mu, greedy=True)]
        exact += sum(a == b for a,b in zip(pred,test_keys[start:start+64]))
    stats = {'prior_attempts':len(raw), 'eos_terminated':sum(EOS in ids for ids in raw), 'valid':len(valid), 'unique_valid':len(unique), 'novel_unique_vs_train':len(novel), 'distinct_nonempty_murcko_scaffolds':len(scaffolds), 'validity':len(valid)/len(raw), 'uniqueness_among_valid':len(unique)/len(valid) if valid else 0.0, 'novelty_among_unique_valid_vs_train':len(novel)/len(unique) if unique else 0.0, 'test_reconstruction_attempts':count, 'test_reconstruction_exact':exact, 'test_reconstruction_rate':exact/count, 'prior_temperature':0.9}
    return stats, decoded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('/app/data/raw'))
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--max-len',type=int,default=96)
    p.add_argument('--max-molecules',type=int,default=0)
    p.add_argument('--samples',type=int,default=500)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=p.parse_args()
    if min(a.epochs,a.batch_size,a.samples) < 1 or a.max_len < 4 or a.max_molecules < 0:
        p.error('Invalid positive training arguments')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent fallback')
    if a.out_dir.exists():
        raise FileExistsError(f'Use a fresh output directory: {a.out_dir}')
    RDLogger.DisableLog('rdApp.error')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.device=='cuda': torch.cuda.manual_seed_all(a.seed)
    else: torch.set_num_threads(min(4, torch.get_num_threads()))
    device=torch.device(a.device)
    mols, stats=load_corpus(a.data_dir,a.max_len)
    print('Dataset audit:',json.dumps(stats),flush=True)
    if a.max_molecules and a.max_molecules<len(mols):
        chosen=random.Random(a.seed).sample(sorted(mols),a.max_molecules)
        mols={k:mols[k] for k in chosen}
    splits=split_corpus(mols,a.seed)
    vocab=SPECIAL+sorted({t for k in splits['train'] for t in mols[k]})
    tensors={}; supported={}
    for name,keys in splits.items():
        tensors[name],supported[name]=encode_rows(keys,mols,vocab,a.max_len)
        print(f'{name}: {len(keys)} assigned, {len(supported[name])} encodable, {len(keys)-len(supported[name])} OOV excluded',flush=True)
    assert not set(splits['train'])&set(splits['val']) and not set(splits['train'])&set(splits['test']) and not set(splits['val'])&set(splits['test'])
    a.out_dir.mkdir(parents=True,exist_ok=False)
    manifest={'version':VERSION,'seed':a.seed,'split':'canonical_molecule_random_80_10_10','dataset_audit':stats,'input_sha256':{name:hashlib.sha256((a.data_dir/name).read_bytes()).hexdigest() for name in stats},'splits':{n:{'assigned':len(splits[n]),'encodable':len(supported[n])} for n in splits},'vocab':vocab,'max_molecules':a.max_molecules,'torch_version':str(torch.__version__),'selfies_version':sf.__version__,'device':str(device)}
    (a.out_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for n,keys in splits.items():
        (a.out_dir/f'{n}.smi').write_text('\n'.join(keys)+'\n')
    cfg={'vocab_size':len(vocab),'embed_dim':96,'hidden_dim':192,'latent_dim':64,'max_len':a.max_len}
    model=VAE(**cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.001)
    loaders={n:DataLoader(x,batch_size=a.batch_size,shuffle=n=='train',num_workers=0) for n,x in tensors.items()}
    best=math.inf; history=[]
    print('Device:',device,'Parameters:',sum(p.numel() for p in model.parameters()),'Vocabulary:',len(vocab),flush=True)
    for e in range(1,a.epochs+1):
        beta=0.002*min(1,e/max(1,a.epochs//3))
        tr=epoch(model,loaders['train'],device,beta,optimizer)
        va=epoch(model,loaders['val'],device,beta)
        rec={'epoch':e,'beta':beta,'train':tr,'val':va}
        history.append(rec)
        print(json.dumps(rec),flush=True)
        # Choose using validation reconstruction CE only; no test selection.
        if va['reconstruction_ce_per_token']<best:
            best=va['reconstruction_ce_per_token']
            cp={'version':VERSION,'config':cfg,'vocab':vocab,'epoch':e,'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'validation':va}
            tmp=a.out_dir/'best.tmp'; torch.save(cp,tmp); tmp.replace(a.out_dir/'best.pt')
        (a.out_dir/'history.json').write_text(json.dumps(history,indent=2))
    cp=torch.load(a.out_dir/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(cp['model_state_dict'],strict=True)
    test=epoch(model,loaders['test'],device,0.002)
    generation,decoded=evaluate_generation(model,tensors['test'],supported['test'],splits['train'],vocab,device,a.samples,a.seed+1)
    results={'version':VERSION,'best_epoch':cp['epoch'],'test_teacher_forced':test,'generation':generation,'limitations':['random molecular split; not scaffold-disjoint','out-of-vocabulary test molecules excluded; counts in manifest','novelty is relative only to training corpus','no target-specific activity or clinical validity measured','not integrated into live pipeline']}
    (a.out_dir/'metrics.json').write_text(json.dumps(results,indent=2))
    with (a.out_dir/'prior_samples.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['attempt','smiles','valid']); w.writerows((i+1,s or '',int(s is not None)) for i,s in enumerate(decoded))
    print(json.dumps(results,indent=2),flush=True)
    print('TRAINING AND EVALUATION FINISHED:',a.out_dir,flush=True)

if __name__=='__main__':
    main()
