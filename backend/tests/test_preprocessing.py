"""Tests for data/preprocessing.py — atom features, bond features, graph conversion."""
import pytest
import numpy as np
from data.preprocessing import (
    ATOM_FEATURE_DIM, BOND_FEATURE_DIM,
    validate_smiles, canonicalize_smiles,
    get_atom_features, get_bond_features,
    smiles_to_graph, smiles_to_fingerprint,
    batch_smiles_to_graphs, tanimoto_similarity, diversity_filter,
    one_hot,
)

VALID_SMILES   = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"]
INVALID_SMILES = ["not_a_smiles", "!!!@@@", "", "   "]


# ── one_hot ───────────────────────────────────────────────────────────────────

class TestOneHot:
    def test_known_value(self):
        enc = one_hot("C", ["C", "N", "O"])
        assert enc == [1.0, 0.0, 0.0]

    def test_unknown_maps_to_last(self):
        enc = one_hot("Xe", ["C", "N", "Unknown"])
        assert enc[-1] == 1.0 and sum(enc[:-1]) == 0.0

    def test_length_matches_choices(self):
        choices = ["A", "B", "C", "D", "Unknown"]
        assert len(one_hot("Z", choices)) == len(choices)


# ── validate_smiles ───────────────────────────────────────────────────────────

class TestValidateSmiles:
    def test_valid_smiles(self):
        for smi in VALID_SMILES:
            assert validate_smiles(smi), f"Should be valid: {smi}"

    def test_invalid_smiles(self):
        for smi in INVALID_SMILES:
            assert not validate_smiles(smi), f"Should be invalid: {smi}"

    def test_empty_string(self):
        assert not validate_smiles("")

    def test_whitespace_only(self):
        assert not validate_smiles("   ")


# ── canonicalize_smiles ───────────────────────────────────────────────────────

class TestCanonicalize:
    def test_returns_string(self):
        result = canonicalize_smiles("CCO")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_invalid_returns_none(self):
        assert canonicalize_smiles("not_valid!!!") is None

    def test_idempotent(self):
        c1 = canonicalize_smiles("OCC")
        c2 = canonicalize_smiles(c1)
        assert c1 == c2

    def test_different_forms_give_same_canonical(self):
        # Ethanol written three ways
        forms = ["CCO", "OCC", "C(C)O"]
        canonicals = [canonicalize_smiles(s) for s in forms]
        assert len(set(canonicals)) == 1


# ── get_atom_features ─────────────────────────────────────────────────────────

class TestAtomFeatures:
    @pytest.fixture
    def carbon_atom(self):
        from rdkit import Chem
        mol = Chem.MolFromSmiles("CCO")
        return mol.GetAtomWithIdx(0)

    def test_correct_length(self, carbon_atom):
        features = get_atom_features(carbon_atom)
        assert len(features) == ATOM_FEATURE_DIM, \
            f"Expected {ATOM_FEATURE_DIM}, got {len(features)}"

    def test_all_floats(self, carbon_atom):
        features = get_atom_features(carbon_atom)
        assert all(isinstance(f, float) for f in features)

    def test_binary_features_in_range(self, carbon_atom):
        features = get_atom_features(carbon_atom)
        # All values should be in [0, ~1] range
        assert all(-0.01 <= f <= 2.0 for f in features)

    def test_aromatic_carbon_flagged(self):
        from rdkit import Chem
        mol  = Chem.MolFromSmiles("c1ccccc1")
        atom = mol.GetAtomWithIdx(0)
        feat = get_atom_features(atom)
        # Aromaticity bit should be 1.0 (index 71)
        assert feat[71] == 1.0


# ── get_bond_features ─────────────────────────────────────────────────────────

class TestBondFeatures:
    @pytest.fixture
    def single_bond(self):
        from rdkit import Chem
        mol = Chem.MolFromSmiles("CCO")
        return mol.GetBondWithIdx(0)

    @pytest.fixture
    def double_bond(self):
        from rdkit import Chem
        mol = Chem.MolFromSmiles("CC=O")
        return mol.GetBondWithIdx(1)

    def test_correct_length(self, single_bond):
        features = get_bond_features(single_bond)
        assert len(features) == BOND_FEATURE_DIM

    def test_single_bond_encoding(self, single_bond):
        features = get_bond_features(single_bond)
        # First element of bond type one-hot should be 1 (SINGLE)
        assert features[0] == 1.0
        assert features[1] == 0.0  # not DOUBLE

    def test_double_bond_encoding(self, double_bond):
        features = get_bond_features(double_bond)
        assert features[0] == 0.0  # not SINGLE
        assert features[1] == 1.0  # DOUBLE

    def test_all_floats(self, single_bond):
        assert all(isinstance(f, float) for f in get_bond_features(single_bond))


# ── smiles_to_graph ───────────────────────────────────────────────────────────

class TestSmilesToGraph:
    def test_valid_smiles_returns_data(self):
        graph = smiles_to_graph("CCO")
        assert graph is not None

    def test_invalid_smiles_returns_none(self):
        assert smiles_to_graph("not_valid!!!") is None
        assert smiles_to_graph("") is None

    def test_node_feature_shape(self):
        graph = smiles_to_graph("CCO")
        assert graph.x.shape[1] == ATOM_FEATURE_DIM

    def test_edge_attr_shape(self):
        graph = smiles_to_graph("CCO")
        assert graph.edge_attr.shape[1] == BOND_FEATURE_DIM

    def test_bidirectional_edges(self):
        graph = smiles_to_graph("CC")   # 1 bond → 2 directed edges
        assert graph.edge_index.shape[1] == 2

    def test_smiles_attribute_stored(self):
        graph = smiles_to_graph("CCO")
        assert hasattr(graph, "smiles")
        assert isinstance(graph.smiles, str)

    def test_benzene_6_atoms(self):
        graph = smiles_to_graph("c1ccccc1")
        assert graph.x.shape[0] == 6

    def test_aspirin_correct_atom_count(self):
        # C9H8O4 → 13 heavy atoms
        graph = smiles_to_graph("CC(=O)Oc1ccccc1C(=O)O")
        assert graph.x.shape[0] == 13

    def test_large_molecule_handled(self):
        # Imatinib — complex molecule
        smi = "Cc1ccc(cc1Nc2nccc(n2)c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(CC5)C"
        graph = smiles_to_graph(smi)
        assert graph is not None
        assert graph.x.shape[0] > 20

    def test_edge_index_valid(self):
        graph = smiles_to_graph("CCO")
        n_atoms = graph.x.shape[0]
        assert graph.edge_index.max() < n_atoms
        assert graph.edge_index.min() >= 0


# ── smiles_to_fingerprint ─────────────────────────────────────────────────────

class TestFingerprint:
    def test_returns_numpy_array(self):
        fp = smiles_to_fingerprint("CCO")
        assert isinstance(fp, np.ndarray)

    def test_correct_length(self):
        fp = smiles_to_fingerprint("CCO", n_bits=2048)
        assert len(fp) == 2048

    def test_custom_length(self):
        fp = smiles_to_fingerprint("CCO", n_bits=512)
        assert len(fp) == 512

    def test_binary_values(self):
        fp = smiles_to_fingerprint("CCO")
        assert set(fp.tolist()).issubset({0, 1})

    def test_invalid_returns_none(self):
        assert smiles_to_fingerprint("invalid!!!") is None

    def test_different_molecules_different_fps(self):
        fp1 = smiles_to_fingerprint("CCO")
        fp2 = smiles_to_fingerprint("c1ccccc1")
        assert not np.array_equal(fp1, fp2)


# ── tanimoto_similarity ───────────────────────────────────────────────────────

class TestTanimoto:
    def test_identical_is_one(self):
        fp = smiles_to_fingerprint("CCO")
        assert tanimoto_similarity(fp, fp) == 1.0

    def test_orthogonal_is_zero(self):
        a = np.array([1, 1, 0, 0], dtype=np.uint8)
        b = np.array([0, 0, 1, 1], dtype=np.uint8)
        assert tanimoto_similarity(a, b) == 0.0

    def test_value_in_range(self):
        fp1 = smiles_to_fingerprint("CCO")
        fp2 = smiles_to_fingerprint("CCCO")
        sim = tanimoto_similarity(fp1, fp2)
        assert 0.0 <= sim <= 1.0

    def test_similar_molecules_high_similarity(self):
        # Ethanol vs Propanol — structurally similar
        fp1 = smiles_to_fingerprint("CCO")
        fp2 = smiles_to_fingerprint("CCCO")
        assert tanimoto_similarity(fp1, fp2) > 0.5


# ── batch_smiles_to_graphs ────────────────────────────────────────────────────

class TestBatchConversion:
    def test_all_valid(self):
        graphs = batch_smiles_to_graphs(VALID_SMILES)
        assert len(graphs) == len(VALID_SMILES)

    def test_skips_invalid(self):
        mixed  = VALID_SMILES[:2] + INVALID_SMILES[:2]
        graphs = batch_smiles_to_graphs(mixed)
        assert len(graphs) == 2   # only the 2 valid ones

    def test_empty_list(self):
        assert batch_smiles_to_graphs([]) == []


# ── diversity_filter ──────────────────────────────────────────────────────────

class TestDiversityFilter:
    def test_removes_duplicates(self):
        # Same SMILES repeated — should keep only 1
        smiles  = ["CCO"] * 5
        filtered = diversity_filter(smiles, threshold=0.99)
        assert len(filtered) == 1

    def test_keeps_diverse_molecules(self):
        diverse  = ["CCO", "c1ccccc1", "CC(=O)O", "CN1CCCCC1"]
        filtered = diversity_filter(diverse, threshold=0.85)
        assert len(filtered) >= 3

    def test_output_is_subset_of_input(self):
        smiles   = VALID_SMILES
        filtered = diversity_filter(smiles)
        assert all(s in smiles for s in filtered)

    def test_empty_list(self):
        assert diversity_filter([]) == []
