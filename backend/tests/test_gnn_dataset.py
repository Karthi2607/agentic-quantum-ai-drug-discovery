"""Tests for models/gnn/dataset.py — MolecularDataset."""
import pytest
import tempfile, csv, os
from models.gnn.dataset import MolecularDataset, SMILES_COL


SMILES = [
    "CCO", "c1ccccc1", "CC(=O)O",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
]


@pytest.fixture
def tmp_csv(tmp_path):
    """Write a small training CSV and return its path."""
    path = tmp_path / "training.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[SMILES_COL, "active", "toxicity"])
        writer.writeheader()
        for i, smi in enumerate(SMILES):
            writer.writerow({SMILES_COL: smi, "active": i % 2, "toxicity": 0.1 * i})
    return str(path)


@pytest.fixture
def dataset():
    return MolecularDataset.from_smiles(SMILES)


class TestMolecularDatasetBasic:
    def test_len_matches_valid_smiles(self, dataset):
        # All 5 SMILES are valid → should get 5 graphs
        assert len(dataset) == 5

    def test_getitem_returns_graph(self, dataset):
        graph = dataset[0]
        assert graph is not None
        assert hasattr(graph, "x")
        assert hasattr(graph, "edge_index")

    def test_graph_has_correct_feature_dim(self, dataset):
        from data.preprocessing import ATOM_FEATURE_DIM
        graph = dataset[0]
        assert graph.x.shape[1] == ATOM_FEATURE_DIM

    def test_skips_invalid_smiles(self):
        mixed = SMILES + ["not_valid!!!", ""]
        ds    = MolecularDataset.from_smiles(mixed)
        assert len(ds) == len(SMILES)  # only valid ones kept

    def test_labels_attached(self):
        labels = [[1.0, 0.5]] * len(SMILES)
        ds     = MolecularDataset.from_smiles(SMILES, labels=labels)
        import torch
        graph  = ds[0]
        assert graph.y is not None
        assert graph.y.shape[-1] == 2

    def test_empty_smiles_list(self):
        ds = MolecularDataset.from_smiles([])
        assert len(ds) == 0


class TestFromCSV:
    def test_loads_csv(self, tmp_csv):
        ds = MolecularDataset.from_csv(tmp_csv)
        assert len(ds) > 0

    def test_correct_row_count(self, tmp_csv):
        ds = MolecularDataset.from_csv(tmp_csv)
        assert len(ds) == len(SMILES)

    def test_labels_loaded(self, tmp_csv):
        ds = MolecularDataset.from_csv(tmp_csv, label_cols=["active", "toxicity"])
        assert len(ds.label_names) == 2

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            MolecularDataset.from_csv("/nonexistent/path/data.csv")

    def test_max_rows_respected(self, tmp_csv):
        ds = MolecularDataset.from_csv(tmp_csv, max_rows=3)
        assert len(ds) <= 3

    def test_caching(self, tmp_csv, tmp_path, monkeypatch):
        import torch
        from data import preprocessing
        cache_dir = str(tmp_path / "cache")
        ds1 = MolecularDataset.from_csv(tmp_csv, cache_dir=cache_dir)
        path=ds1._cache_path()
        payload=torch.load(path,map_location="cpu",weights_only=True)
        assert payload["schema"] == "qdd_graph_cache_v2"
        assert all(type(row) is dict for row in payload["graphs"])
        def forbidden(*args,**kwargs):
            pytest.fail("cache hit unexpectedly rebuilt graph")
        monkeypatch.setattr(preprocessing,"smiles_to_graph",forbidden)
        ds2 = MolecularDataset.from_csv(tmp_csv, cache_dir=cache_dir)
        assert len(ds1) == len(ds2)
        for g1,g2 in zip(ds1._graphs,ds2._graphs):
            assert g1.smiles==g2.smiles
            assert set(g1.to_dict())==set(g2.to_dict())
            for k,v in g1.to_dict().items():
                if isinstance(v,torch.Tensor):
                    torch.testing.assert_close(v,g2.to_dict()[k],equal_nan=True)
                else:
                    assert v==g2.to_dict()[k]

    def test_cache_key_includes_labels_and_all_smiles(self,tmp_path):
        a=MolecularDataset(["CCO"]*101,labels=[[0.]]*101,cache_dir=str(tmp_path))
        b=MolecularDataset(["CCO"]*101,labels=[[0.]]*100+[[1.]],cache_dir=str(tmp_path))
        c=MolecularDataset(["CCO"]*100+["CC"],labels=[[0.]]*101,cache_dir=str(tmp_path))
        assert len({a._cache_path(),b._cache_path(),c._cache_path()})==3
        assert b[100].y.item()==1. and c[100].smiles!=a[100].smiles

    def test_legacy_object_cache_regenerated_safely(self,tmp_csv,tmp_path):
        import torch
        ds=MolecularDataset.from_csv(tmp_csv,cache_dir=str(tmp_path))
        path=ds._cache_path()
        torch.save(ds._graphs,path)  # deliberately use obsolete object format
        rebuilt=MolecularDataset.from_csv(tmp_csv,cache_dir=str(tmp_path))
        assert len(rebuilt)==len(ds)
        assert torch.load(path,weights_only=True)["schema"]=="qdd_graph_cache_v2"

    def test_corrupt_cache_regenerated(self,tmp_csv,tmp_path):
        import torch
        ds=MolecularDataset.from_csv(tmp_csv,cache_dir=str(tmp_path))
        path=ds._cache_path()
        path.write_bytes(b"broken cache")
        rebuilt=MolecularDataset.from_csv(tmp_csv,cache_dir=str(tmp_path))
        assert len(rebuilt)==len(ds)
        assert torch.load(path,weights_only=True)["schema"]=="qdd_graph_cache_v2"


class TestScaffoldSplit:
    def test_returns_three_splits(self, dataset):
        train, val, test = dataset.scaffold_split()
        assert train is not None
        assert val   is not None
        assert test  is not None

    def test_split_sizes_sum_to_total(self, dataset):
        train, val, test = dataset.scaffold_split()
        total = len(train) + len(val) + len(test)
        assert total == len(dataset)

    def test_no_overlap_between_splits(self, dataset):
        train, val, test = dataset.scaffold_split()

        def get_smiles(graphs):
            return {getattr(g, "smiles", str(i)) for i, g in enumerate(graphs)}

        train_smi = get_smiles(train)
        val_smi   = get_smiles(val)
        test_smi  = get_smiles(test)

        assert len(train_smi & val_smi)  == 0, "Train/Val overlap"
        assert len(train_smi & test_smi) == 0, "Train/Test overlap"
        assert len(val_smi  & test_smi)  == 0, "Val/Test overlap"

    def test_train_is_largest(self, dataset):
        train, val, test = dataset.scaffold_split(train_frac=0.7, val_frac=0.15)
        assert len(train) >= len(val)
        assert len(train) >= len(test)

    def test_custom_fractions(self, dataset):
        train, val, test = dataset.scaffold_split(train_frac=0.6, val_frac=0.2)
        total = len(train) + len(val) + len(test)
        assert total == len(dataset)

    def test_reproducible_with_same_seed(self, dataset):
        train1, val1, test1 = dataset.scaffold_split(seed=42)
        train2, val2, test2 = dataset.scaffold_split(seed=42)
        assert len(train1) == len(train2)
        assert len(val1)   == len(val2)
        assert len(test1)  == len(test2)


class TestSummary:
    def test_summary_has_required_keys(self, dataset):
        summary = dataset.summary()
        assert "n_graphs"     in summary
        assert "label_names"  in summary
        assert "atom_feat_dim" in summary
        assert "bond_feat_dim" in summary

    def test_n_graphs_correct(self, dataset):
        summary = dataset.summary()
        assert summary["n_graphs"] == len(dataset)

    def test_feature_dims_positive(self, dataset):
        summary = dataset.summary()
        assert summary["atom_feat_dim"] > 0
        assert summary["bond_feat_dim"] > 0
