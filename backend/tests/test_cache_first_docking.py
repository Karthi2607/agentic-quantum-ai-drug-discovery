"""Cache-first routing unit tests; no Vina jobs."""
import pytest
from ml_core import cache_first_docking as cf
from ml_core.parallel_docking import run_ordered

@pytest.mark.parametrize("first,cache,expected",[("0","1",False),("1","0",False),("1","1",True)])
def test_flags(monkeypatch,first,cache,expected):
    monkeypatch.setenv("QDD_CACHE_FIRST",first)
    monkeypatch.setenv("QDD_DOCKING_CACHE",cache)
    assert cf.enabled() is expected

def test_default(monkeypatch):
    monkeypatch.delenv("QDD_CACHE_FIRST",raising=False)
    monkeypatch.setenv("QDD_DOCKING_CACHE","1")
    assert not cf.enabled()

def test_invalid_flag(monkeypatch):
    monkeypatch.setenv("QDD_CACHE_FIRST","bad")
    with pytest.raises(ValueError): cf.enabled()

@pytest.mark.parametrize("hits",[set(),{0,2},{0,1,2,3}])
def test_ordered_mixed(hits):
    rows=[dict(smiles=str(i),score=i) for i in range(4)]
    dispatched=[]
    def hit(row):
        return dict(row,kind="hit") if int(row["smiles"]) in hits else None
    def runner(items,miss,workers):
        assert workers==4
        dispatched.extend(x["smiles"] for x in items)
        return run_ordered(items,miss,workers)
    out, stats=cf.dispatch(rows,hit,lambda r:dict(r,kind="miss"),runner,4)
    assert [x["smiles"] for x in out]==[x["smiles"] for x in rows]
    assert [x["score"] for x in out]==list(range(4))
    assert dispatched==[str(i) for i in range(4) if i not in hits]
    assert stats==dict(parent_hits=len(hits),subprocess_jobs=4-len(hits))

def test_empty():
    def forbidden(*a): raise AssertionError("No execution expected")
    assert cf.dispatch([],forbidden,forbidden,forbidden,4)==([],dict(parent_hits=0,subprocess_jobs=0))

def test_identity_mismatch():
    with pytest.raises(RuntimeError,match="identity"):
        cf.dispatch([{"smiles":"A"}],lambda r:None,lambda r:{"smiles":"B"},run_ordered,4)

def test_count_mismatch():
    with pytest.raises(RuntimeError,match="count"):
        cf.dispatch([{"smiles":"A"}],lambda r:None,lambda r:r,lambda *a:[],4)

def test_child_error():
    def bad(r): raise RuntimeError("child error")
    with pytest.raises(RuntimeError,match="child error"):
        cf.dispatch([{"smiles":"A"}],lambda r:None,bad,run_ordered,4)

def test_hit_error():
    def bad(r): raise RuntimeError("hit error")
    with pytest.raises(RuntimeError,match="hit error"):
        cf.dispatch([{"smiles":"A"}],bad,lambda r:r,run_ordered,4)
