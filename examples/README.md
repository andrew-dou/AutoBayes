# Examples

Each script simulates its own data and runs from the repository root once AutoBayes is installed.

| Script | Model |
|---|---|
| [gaussian_varying_intercept.py](gaussian_varying_intercept.py) | Gaussian, `y ~ x + (1 \| school)`, with predictions for a new group and an optional fit record |
| [bernoulli_varying_intercept.py](bernoulli_varying_intercept.py) | Bernoulli (logit), `y ~ x + (1 \| clinic)` |
| [binomial_counts.py](binomial_counts.py) | Binomial counts, `deaths \| trials(patients) ~ x + (1 \| clinic)` |
| [categorical_predictor.py](categorical_predictor.py) | A treatment-coded factor with a declared reference level |
| [interaction.py](interaction.py) | A numeric-by-categorical interaction, `y ~ dose + arm + dose:arm + (1 \| site)` |
| [population_only.py](population_only.py) | The same interaction with no group-level term |
| [multiple_interactions.py](multiple_interactions.py) | Several interactions and two varying intercepts (builds the model only) |
| [no_intercept.py](no_intercept.py) | `y ~ 0 + dose + arm + dose:arm`, one baseline per arm (builds the model only) |
| [crossed_intercepts.py](crossed_intercepts.py) | Crossed intercepts, `y ~ x + (1 \| county) + (1 \| year)` (builds the model only) |
| [brms_parity/](brms_parity/README.md) | A ten-model tour and the head-to-head benchmark against brms |

The sampling scripts take `--backend pymc|numpyro`, `--device cpu|gpu`, `--chains`, `--draws`, `--tune` and `--seed`:

```bash
python examples/bernoulli_varying_intercept.py --backend numpyro
```
