import numpy as np
import pytest

from gain import GAIN, ResponseBasis, split_combinations


def synthetic(n_single=12, G=60, feat_dim=8, seed=0):
    """Singles with random responses; combinations = sum + a feature-dependent interaction."""
    rng = np.random.default_rng(seed)
    names = [f"P{i}" for i in range(n_single)]
    feats = {n: rng.normal(size=feat_dim).astype(np.float32) for n in names}
    W = rng.normal(size=(feat_dim, G)) * 0.3
    single = {n: rng.normal(size=G).astype(np.float32) for n in names}
    ids, resp = list(names), [single[n] for n in names]
    for i in range(n_single):
        for j in range(i + 1, n_single):
            a, b = names[i], names[j]
            ids.append(f"{a}+{b}")
            resp.append(single[a] + single[b] + np.tanh(feats[a] * feats[b]) @ W)
    return ids, np.asarray(resp, np.float32), feats


def test_basis_round_trip():
    _, R, _ = synthetic()
    B = ResponseBasis(n_components=500).fit(R)
    assert B.dim == min(len(R) - 1, R.shape[1])
    np.testing.assert_allclose(B.reconstruct(B.project(R)), R, atol=1e-3)


def test_starts_from_additive_and_is_order_invariant():
    ids, R, feats = synthetic()
    m = GAIN(n_components=20, epochs=0, device="cpu", verbose=False).fit(ids, R, feats)
    z = m.predict(["P0", "P1", "P0+P1", "P1+P0"], projected=True)
    np.testing.assert_allclose(z[2], z[0] + z[1], atol=1e-5)   # zero-initialized r(A, B)
    np.testing.assert_allclose(z[2], z[3], atol=1e-6)


def test_learns_interaction():
    ids, R, feats = synthetic()
    train, test = split_combinations(ids, "seen2", test_fraction=0.2, seed=0)
    idx = {i: k for k, i in enumerate(ids)}
    m = GAIN(n_components=30, epochs=60, dropout=0.0, device="cpu", verbose=False, seed=1)
    m.fit(train, R[[idx[i] for i in train]], feats)
    true = R[[idx[i] for i in test]]
    additive = np.stack([R[idx[a]] + R[idx[b]] for a, b in (t.split("+") for t in test)])
    err_gain = np.mean((m.predict(test) - true) ** 2)
    err_add = np.mean((additive - true) ** 2)
    assert err_gain < err_add


@pytest.mark.parametrize("setting,k", [("seen1", 1), ("seen0", 2)])
def test_unseen_splits(setting, k):
    ids, _, _ = synthetic()
    train, test = split_combinations(ids, setting, test_fraction=0.25, seed=0)
    train_singles = {i for i in train if "+" not in i}
    assert test and all(sum(p not in train_singles for p in t.split("+")) == k for t in test)


def test_save_load(tmp_path):
    ids, R, feats = synthetic()
    m = GAIN(n_components=10, epochs=2, device="cpu", verbose=False).fit(ids, R, feats)
    m.save(tmp_path / "gain.pkl")
    m2 = GAIN.load(tmp_path / "gain.pkl", device="cpu")
    np.testing.assert_allclose(m.predict(["P0+P3", "P5"]), m2.predict(["P0+P3", "P5"]), atol=1e-6)
