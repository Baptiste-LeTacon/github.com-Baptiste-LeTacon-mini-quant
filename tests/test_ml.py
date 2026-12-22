import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mini_quant.ml import (
    RidgeRegression,
    cross_validated_ic,
    gradient_boosting,
    leakage_report,
    make_panel,
    permutation_importance,
    rank_ic,
    walk_forward_predict,
)


def noise_prices(n_days=900, n_assets=12, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.01, (n_days, n_assets)) + drift
    idx = pd.bdate_range("2010-01-01", periods=n_days)
    return pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), index=idx).rename(columns="A{}".format)


@pytest.fixture(scope="module")
def noise_panel():
    return make_panel(noise_prices(), horizon=21)


@pytest.fixture(scope="module")
def planted():
    """Assets whose drift slowly alternates: momentum really predicts returns here."""
    rng = np.random.default_rng(1)
    t = np.arange(1500)[:, None]
    drift = 0.002 * np.sin(2 * np.pi * (t / 600 + np.arange(12) / 12))
    return noise_prices(1500, 12, seed=int(rng.integers(100)), drift=drift)


class Recorder:
    """A fake model that remembers what it was given."""

    def __init__(self, log):
        self.log = log

    def fit(self, x, y):
        self.log.append((x, y))

    def predict(self, x):
        return x[:, 0]


def test_target_is_the_rank_of_the_return_from_the_fill_price():
    prices = noise_prices(400)
    panel = make_panel(prices, horizon=10, delay=1)
    t = 300
    future = prices.iloc[t + 11] / prices.iloc[t + 1] - 1
    expected = (stats.rankdata(future) - 6.5) / 11
    np.testing.assert_allclose(panel.target[t], expected)
    assert panel.label_horizon == 11
    assert not panel.labelled[-11:].any()
    assert panel.labelled[-12]


def test_features_never_use_the_future():
    prices = noise_prices(500)
    changed = prices.copy()
    changed.iloc[401:] *= np.random.default_rng(5).uniform(0.5, 2, (99, 12))
    a, b = make_panel(prices).features, make_panel(changed).features
    np.testing.assert_array_equal(a[:401], b[:401])
    assert not np.array_equal(a[401:], b[401:], equal_nan=True)


def test_ridge_equals_least_squares_without_penalty_and_shrinks_with_it():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3))
    y = x @ [1.0, -2.0, 0.5] + 3 + rng.normal(size=500)
    exact = np.linalg.lstsq(np.column_stack([np.ones(500), x]), y, rcond=None)[0]
    free = RidgeRegression(0.0).fit(x, y)
    np.testing.assert_allclose([free.intercept_, *free.coef_], exact)
    # First-order condition of the penalised problem.
    m = RidgeRegression(0.7).fit(x, y)
    gradient = -(x - x.mean(0)).T @ (y - m.predict(x)) / 500 + 0.7 * m.coef_
    np.testing.assert_allclose(gradient, 0, atol=1e-12)
    assert np.linalg.norm(m.coef_) < np.linalg.norm(free.coef_)


def test_rank_ic_matches_scipy():
    rng = np.random.default_rng(0)
    p, y = rng.normal(size=(2, 6, 10))
    np.testing.assert_allclose(
        rank_ic(p, y), [stats.spearmanr(a, b).statistic for a, b in zip(p, y, strict=True)]
    )
    assert rank_ic(np.ones((1, 10)), y[:1])[0] == 0.0


def test_walk_forward_trains_only_on_targets_already_known(noise_panel):
    log = []
    out = walk_forward_predict(
        noise_panel, lambda: Recorder(log), min_train=200, refit_every=60, sample_every=5
    )
    dates = noise_panel.dates
    for row in out.refits.itertuples():
        gap = dates.get_loc(row.refit) - dates.get_loc(row.train_end)
        # Exactly the label horizon: one day less would leak, one more would waste data.
        assert gap == noise_panel.label_horizon
    first = dates.get_loc(out.refits["refit"].iloc[0])
    assert out.signal.iloc[:first].isna().all().all()
    assert out.signal.iloc[first:].notna().all().all()


@pytest.mark.parametrize("make_model", [RidgeRegression, gradient_boosting])
def test_walk_forward_signal_ignores_the_future(make_model):
    prices = noise_prices(700)
    changed = prices.copy()
    changed.iloc[601:] *= np.random.default_rng(5).uniform(0.5, 2, (99, 12))
    a, b = (
        walk_forward_predict(make_panel(p), make_model, 200, 60).signal.to_numpy()
        for p in (prices, changed)
    )
    np.testing.assert_array_equal(a[:601], b[:601])


def test_shuffled_cross_validation_finds_skill_in_pure_noise():
    # Prices are random walks: the true IC is 0 whatever the model.
    reports = [
        leakage_report(
            make_panel(noise_prices(650, seed=s)),
            lambda: gradient_boosting(max_depth=6, min_samples_leaf=20),
        )
        for s in range(3)
    ]
    shuffled = np.array([r.shuffled for r in reports])
    purged = np.array([r.purged for r in reports])
    assert shuffled.min() > 0.3
    assert abs(purged.mean()) < 0.1
    assert min(r.illusion for r in reports) > 0.2


def test_models_find_a_planted_signal_out_of_sample(planted):
    panel = make_panel(planted)
    assert cross_validated_ic(panel, RidgeRegression) > 0.2
    out = walk_forward_predict(panel, RidgeRegression, 500, 126)
    rows = np.flatnonzero(panel.labelled & out.signal.notna().all(axis=1).to_numpy())
    assert rank_ic(out.signal.to_numpy()[rows], panel.target[rows]).mean() > 0.2


def test_permutation_importance_points_to_the_feature_that_matters():
    prices = noise_prices(500)
    rng = np.random.default_rng(0)

    def frame(values):
        return pd.DataFrame(values, index=prices.index, columns=prices.columns)

    base = make_panel(prices)
    useful = np.nan_to_num(base.target) + rng.normal(0, 0.2, prices.shape)
    panel = make_panel(
        prices, features={"useless": frame(rng.normal(size=prices.shape)), "useful": frame(useful)}
    )
    rows = np.flatnonzero(panel.labelled)
    x, y = panel.features[rows[:200]].reshape(-1, 2), panel.target[rows[:200]].ravel()
    drops = permutation_importance(panel, RidgeRegression().fit(x, y), rows[250:])
    assert drops.index[0] == "useful"
    assert drops["useful"] > 0.4
    assert abs(drops["useless"]) < 0.05


def test_bad_inputs_are_rejected(noise_panel):
    with pytest.raises(ValueError, match="3 assets"):
        make_panel(noise_prices(300, 2))
    with pytest.raises(ValueError, match="same index"):
        make_panel(noise_prices(300), features={"f": noise_prices(299)})
    with pytest.raises(ValueError, match="not enough dates"):
        walk_forward_predict(noise_panel, RidgeRegression, min_train=5000)
    with pytest.raises(ValueError, match="unknown method"):
        cross_validated_ic(noise_panel, RidgeRegression, "random")
    with pytest.raises(ValueError, match="penalty"):
        RidgeRegression(-1)
    with pytest.raises(ValueError, match="fit"):
        RidgeRegression().predict(np.ones((1, 1)))
