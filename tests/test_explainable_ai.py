import numpy as np
from explainable_ai import (FEATURES, make_dataset, train_model,
    permutation_importance_scores, partial_dependence,
    local_additive_explanation)
from explainable_ai.xai import TRUE_DRIVERS

df = make_dataset(3000)
model, Xtr, Xte, ytr, yte, auc = train_model(df)


def test_dataset_shape_and_balance():
    assert list(df.columns) == FEATURES + ["fault"]
    assert 0.02 < df.fault.mean() < 0.6


def test_model_learns_signal():
    assert auc > 0.68


def test_importance_recovers_true_drivers():
    imp = permutation_importance_scores(model, Xte, yte)
    assert len(set(imp.index[:4]) & set(TRUE_DRIVERS)) >= 2


def test_local_explanation_efficiency():
    x = Xte[np.argmax(model.predict_proba(Xte)[:, 1])]
    base, phi = local_additive_explanation(model, x, Xtr, n_coalitions=1200)
    assert abs(base + phi.sum() - model.predict_proba([x])[0, 1]) < 0.08
    assert list(phi.index) == FEATURES


def test_partial_dependence_monotone_gearbox():
    grid, pdp = partial_dependence(model, Xte, "gearbox_temp_c")
    assert pdp[-1] > pdp[0]  # hotter gearbox -> higher fault probability
