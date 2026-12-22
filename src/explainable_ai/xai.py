"""Explainability methods implemented from first principles.

A synthetic wind-turbine fault classifier is explained with:
  * permutation importance (global),
  * partial dependence (global, functional form),
  * a KernelSHAP-style local additive explanation (coalition sampling +
    kernel-weighted linear regression, implemented manually -- no `shap`
    dependency), and
  * faithfulness metrics (deletion / insertion AUC, comprehensiveness,
    sufficiency) that check whether explanations actually track the model.

All data are SYNTHETIC and generated with known ground-truth drivers, so
explanation quality can be validated against the true data-generating
process. Nothing here is a claim about a real turbine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["wind_speed", "power_kw", "rotor_rpm", "gearbox_temp_c",
            "vibration_mm_s", "pitch_deg", "nacelle_temp_c", "current_a"]
# Ground-truth drivers of the synthetic fault process (for validation).
TRUE_DRIVERS = ["gearbox_temp_c", "vibration_mm_s", "power_kw"]


def make_dataset(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Synthetic SCADA-like records; fault risk driven by known features."""
    rng = np.random.default_rng(seed)
    wind = np.clip(rng.normal(9, 3.2, n), 0.5, 25)
    power = 1500 / (1 + np.exp(-(wind - 8) / 1.6)) + rng.normal(0, 45, n)
    power = np.clip(power, 0, 1600)
    rpm = np.clip(5 + 1.15 * wind + rng.normal(0, 0.7, n), 3, 22)
    load = power / 1500
    # Latent degradation drives the three true fault signatures: gearbox
    # heat, vibration, and a power shortfall vs the wind-implied curve.
    deg = rng.beta(1.3, 4.0, n)
    power = np.clip(power - 300 * deg, 0, 1600)
    load = power / 1500
    gearbox = 42 + 30 * load + 20 * deg + rng.normal(0, 3.0, n)
    vibration = np.clip(1.6 + 1.7 * load + 2.6 * deg + rng.normal(0, 0.45, n), 0.2, None)
    pitch = np.clip(14 - 1.1 * wind + rng.normal(0, 1.4, n), -2, 25)
    nacelle = 24 + 13 * load + rng.normal(0, 3.2, n)   # correlate, not a driver
    current = 90 + 1150 * load + rng.normal(0, 55, n)  # correlate, not a driver
    logit = -3.9 + 7.5 * deg
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({
        "wind_speed": wind, "power_kw": power, "rotor_rpm": rpm,
        "gearbox_temp_c": gearbox, "vibration_mm_s": vibration,
        "pitch_deg": pitch, "nacelle_temp_c": nacelle, "current_a": current,
        "fault": y,
    })
    return df


def train_model(df: pd.DataFrame, seed: int = 42):
    X, y = df[FEATURES].values, df["fault"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          random_state=seed, stratify=y)
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=4,
                                   n_jobs=-1, random_state=seed)
    model.fit(Xtr, ytr)
    auc = roc_auc_score(yte, model.predict_proba(Xte)[:, 1])
    return model, Xtr, Xte, ytr, yte, auc


def permutation_importance_scores(model, X, y, seed: int = 42) -> pd.Series:
    r = permutation_importance(model, X, y, n_repeats=12, random_state=seed,
                               scoring="roc_auc")
    return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)


def partial_dependence(model, X: np.ndarray, feature: str,
                       grid: np.ndarray | None = None):
    """Manual partial dependence: average prediction over the empirical
    distribution of the other features while sweeping `feature`."""
    j = FEATURES.index(feature)
    if grid is None:
        grid = np.percentile(X[:, j], np.linspace(2, 98, 25))
    pdp = []
    for v in grid:
        Xm = X.copy(); Xm[:, j] = v
        pdp.append(model.predict_proba(Xm)[:, 1].mean())
    return grid, np.array(pdp)


def local_additive_explanation(model, x: np.ndarray, background: np.ndarray,
                               n_coalitions: int = 1500, seed: int = 42):
    """KernelSHAP-style additive attribution, implemented manually.

    Coalitions of features are sampled; absent features are replaced by a
    background draw (marginal imputation). A kernel-weighted linear model
    on the coalition mask yields additive attributions phi with
    base_value + sum(phi) ~= f(x) (local accuracy / efficiency).
    """
    rng = np.random.default_rng(seed)
    d = len(x)
    # Shapley kernel weights favour very small / very large coalitions.
    sizes = rng.integers(0, d + 1, n_coalitions)
    masks = np.zeros((n_coalitions, d))
    for i, s in enumerate(sizes):
        if s:
            masks[i, rng.choice(d, s, replace=False)] = 1
    masks[0, :] = 0; masks[1, :] = 1  # anchor empty and full coalitions
    bg = background[rng.integers(0, len(background), n_coalitions)]
    Xc = np.where(masks == 1, x, bg)
    yv = model.predict_proba(Xc)[:, 1]
    from math import comb
    w = np.ones(n_coalitions)
    for i, s in enumerate(masks.sum(axis=1).astype(int)):
        if 0 < s < d:
            w[i] = (d - 1) / (comb(d, s) * s * (d - s))
    w[0] = w[1] = w.max() * 50  # enforce efficiency anchors
    A = np.column_stack([np.ones(n_coalitions), masks])
    W = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(A * W[:, None], yv * W, rcond=None)
    base, phi = coef[0], coef[1:]
    return base, pd.Series(phi, index=FEATURES)


def faithfulness_metrics(model, X: np.ndarray, background: np.ndarray,
                         n_instances: int = 60, seed: int = 42) -> dict:
    """Deletion/insertion curves + comprehensiveness/sufficiency.

    Features are ranked by |phi| per instance. Deletion replaces top-k
    features with background means (prediction should fall fast if the
    explanation is faithful); insertion starts from background and adds
    top-k features back (prediction should rise fast).
    """
    rng = np.random.default_rng(seed)
    probs_all = model.predict_proba(X)[:, 1]
    pool = np.argsort(-probs_all)[:max(n_instances * 4, n_instances)]
    idx = rng.choice(pool, n_instances, replace=False)  # flagged cases
    bg_mean = background.mean(axis=0)
    d = X.shape[1]
    deletion = np.zeros(d + 1); insertion = np.zeros(d + 1)
    comp, suff = [], []
    for i in idx:
        x = X[i]
        _, phi = local_additive_explanation(model, x, background,
                                            n_coalitions=700, seed=int(i))
        order = np.argsort(-np.abs(phi.values))
        for k in range(d + 1):
            xd = x.copy(); xd[order[:k]] = bg_mean[order[:k]]
            deletion[k] += model.predict_proba([xd])[0, 1]
            xi = bg_mean.copy(); xi[order[:k]] = x[order[:k]]
            insertion[k] += model.predict_proba([xi])[0, 1]
        top = order[:3]
        x_no_top = x.copy(); x_no_top[top] = bg_mean[top]
        x_only_top = bg_mean.copy(); x_only_top[top] = x[top]
        fx = model.predict_proba([x])[0, 1]
        comp.append(fx - model.predict_proba([x_no_top])[0, 1])
        suff.append(fx - model.predict_proba([x_only_top])[0, 1])
    deletion /= n_instances; insertion /= n_instances
    return {
        "deletion_auc": float(np.trapz(deletion, dx=1 / d)),
        "insertion_auc": float(np.trapz(insertion, dx=1 / d)),
        "comprehensiveness_top3": float(np.mean(comp)),
        "sufficiency_gap_top3": float(np.mean(suff)),
        "deletion_curve": deletion.tolist(),
        "insertion_curve": insertion.tolist(),
    }
