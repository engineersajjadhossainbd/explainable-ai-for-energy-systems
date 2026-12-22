"""End-to-end demo: train, explain globally + locally, test faithfulness."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from explainable_ai import (FEATURES, make_dataset, train_model,
    permutation_importance_scores, partial_dependence,
    local_additive_explanation, faithfulness_metrics)
from explainable_ai.xai import TRUE_DRIVERS

ROOT = os.path.join(os.path.dirname(__file__), "..")
df = make_dataset()
model, Xtr, Xte, ytr, yte, auc = train_model(df)
print(f"Synthetic records: {len(df)}  fault rate: {df.fault.mean():.3f}")
print(f"RandomForest test ROC-AUC: {auc:.3f}")

imp = permutation_importance_scores(model, Xte, yte)
print("\nPermutation importance (AUC drop):")
print(imp.round(4).to_string())
top3 = list(imp.index[:3])
print("True drivers recovered in top-3:", sorted(set(top3) & set(TRUE_DRIVERS)))

# Local explanation for the highest-risk test instance.
probs = model.predict_proba(Xte)[:, 1]
i = int(np.argmax(probs))
base, phi = local_additive_explanation(model, Xte[i], Xtr)
print(f"\nLocal explanation (instance {i}, f(x)={probs[i]:.3f}, base={base:.3f}):")
print(phi.sort_values(key=abs, ascending=False).round(4).to_string())
efficiency_gap = abs(base + phi.sum() - probs[i])
print(f"Efficiency gap |base + sum(phi) - f(x)| = {efficiency_gap:.4f}")

faith = faithfulness_metrics(model, Xte, Xtr)
print(f"\nFaithfulness: deletion AUC={faith['deletion_auc']:.3f} (lower=better), "
      f"insertion AUC={faith['insertion_auc']:.3f} (higher=better), "
      f"comprehensiveness={faith['comprehensiveness_top3']:.3f}, "
      f"sufficiency gap={faith['sufficiency_gap_top3']:.3f}")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
imp[::-1].plot.barh(ax=axes[0, 0], color="#0B6E4F")
axes[0, 0].set_title("Permutation importance (AUC drop)")
for feat, c in [("gearbox_temp_c", "#C0392B"), ("vibration_mm_s", "#2471A3")]:
    g, p = partial_dependence(model, Xte, feat)
    axes[0, 1].plot(g, p, label=feat, color=c)
axes[0, 1].set_title("Partial dependence"); axes[0, 1].legend(); axes[0, 1].set_ylabel("P(fault)")
srt = phi.sort_values()
axes[1, 0].barh(srt.index, srt.values,
                color=["#C0392B" if v > 0 else "#2471A3" for v in srt.values])
axes[1, 0].set_title(f"Local additive explanation (f(x)={probs[i]:.2f})")
axes[1, 0].axvline(0, color="k", lw=0.8)
k = np.arange(len(FEATURES) + 1)
axes[1, 1].plot(k, faith["deletion_curve"], "o-", label="deletion", color="#C0392B")
axes[1, 1].plot(k, faith["insertion_curve"], "o-", label="insertion", color="#0B6E4F")
axes[1, 1].set_title("Faithfulness curves"); axes[1, 1].set_xlabel("features removed / added")
axes[1, 1].set_ylabel("mean P(fault)"); axes[1, 1].legend()
fig.suptitle("Explainable AI for energy systems (synthetic data)", fontweight="bold")
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "results", "results.png"), dpi=150)

metrics = {
    "data": "synthetic (known ground-truth drivers)",
    "n_records": int(len(df)), "fault_rate": round(float(df.fault.mean()), 4),
    "model_test_roc_auc": round(float(auc), 4),
    "permutation_importance": {k: round(float(v), 4) for k, v in imp.items()},
    "true_drivers": TRUE_DRIVERS, "top3_importance": top3,
    "local_explanation": {"f_x": round(float(probs[i]), 4),
                          "base_value": round(float(base), 4),
                          "phi": {k: round(float(v), 4) for k, v in phi.items()},
                          "efficiency_gap": round(float(efficiency_gap), 4)},
    "faithfulness": {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in faith.items() if not k.endswith("curve")},
}
with open(os.path.join(ROOT, "results", "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print("\nWrote results/metrics.json and results/results.png")
