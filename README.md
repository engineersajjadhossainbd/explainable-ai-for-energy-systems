# 🔍 Explainable AI for Energy Systems

**Can an operator trust *why* a fault model raised an alarm?** This project builds a wind-turbine fault classifier and then interrogates it with four explainability methods — global importance, partial dependence, a KernelSHAP-style local additive explanation implemented from scratch, and faithfulness metrics that verify the explanations actually track the model.

> ⚠️ **Honesty note:** all data are **synthetic**, generated with *known* ground-truth fault drivers. That is deliberate: explanation quality can only be validated when the true drivers are known. No claim is made about any real turbine.

![Results](results/results.png)

## Motivation
AI fault detection for renewable-energy systems is only deployable if engineers can audit its reasoning — a black-box alarm that cannot say *which sensor* drove it will be ignored or, worse, trusted blindly. Explainability is therefore a safety and adoption requirement, not a cosmetic extra. This extends my fault-detection research (manuscript under review, IJRER) toward trustworthy, operator-facing AI.

## Research questions
1. Do global explanations recover the true physical drivers of a fault process?
2. Do local additive attributions satisfy efficiency (base + Σφ = f(x))?
3. Are explanations *faithful* — does removing the features they blame actually change the prediction?

## Method / architecture
```
synthetic SCADA (known drivers) → RandomForest fault model
        ├─ permutation importance      (global)
        ├─ partial dependence          (global, functional form)
        ├─ KernelSHAP-style local φ    (coalition sampling + kernel-weighted
        │                               regression, manual — no `shap` dep)
        └─ faithfulness: deletion / insertion AUC,
           comprehensiveness, sufficiency
```
Latent degradation drives exactly three signatures — gearbox temperature, vibration, and power shortfall vs the wind-implied curve. Nacelle temperature and current are pure correlates, included to test whether explanations confuse correlation with causation.

## Results (real run, `results/metrics.json`)
| Metric | Value |
|---|---|
| Records / fault rate | 6,000 / 16.2% |
| Model test ROC-AUC | **0.721** |
| Permutation importance top-3 | gearbox_temp (0.101), vibration (0.068), power (0.055) — **all 3 true drivers recovered, correlates ranked below** |
| Local explanation (highest-risk case) | f(x)=0.79, base=0.137, φ: vibration +0.286, gearbox +0.276 |
| Efficiency gap \|base+Σφ−f(x)\| | **0.0047** |
| Faithfulness (flagged cases) | deletion AUC 0.157, insertion AUC 0.429, comprehensiveness (top-3) 0.305 |

The modest AUC is expected and reported as-is: the synthetic fault process is stochastic, and inflating separability would make the explanations look better than they are.

## Quickstart
```bash
pip install -r requirements.txt
python examples/run_demo.py     # writes results/metrics.json + results.png
python -m pytest tests -q       # 5 tests
```

## Limitations
- Synthetic data with a single latent degradation factor; real SCADA has interacting failure modes, missing data and sensor faults.
- Marginal (background) imputation in the local explainer can create unrealistic feature combinations under strong correlation; conditional sampling is future work.
- Faithfulness is measured against the model, not against physics — a faithful explanation of a wrong model is still wrong.

## Future work
- Conditional / interventional SHAP variants and counterfactual explanations ("what must change for this alarm to clear?")
- Explanation stability under sensor drift and distribution shift
- Validation on public SCADA benchmarks (e.g. EDP / Kelmarsh) with operator-in-the-loop evaluation
- Uncertainty-aware explanations (attribution intervals via bootstrap / MC dropout)

## Citation
```bibtex
@misc{shawon2026xai,
  author = {Sajjad Hossain Shawon},
  title  = {Explainable AI for Energy Systems},
  year   = {2026},
  url    = {https://github.com/engineersajjadhossainbd/explainable-ai-for-energy-systems}
}
```
**Author:** Sajjad Hossain Shawon — Telecom Engineer & Smart Energy Researcher · [Portfolio](https://sajjad-shawon.vercel.app) · [ORCID](https://orcid.org/0009-0009-0497-5335)
**License:** MIT
