# AutoBayes

[![CI](https://github.com/andrew-dou/AutoBayes/actions/workflows/ci.yml/badge.svg)](https://github.com/andrew-dou/AutoBayes/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**brms in Python.** Write a brms formula, family and priors. AutoBayes builds the same model in PyMC, samples it with
NUTS on a CPU or GPU through JAX, and gives back brms's post-processing.

- **The same model as brms.** Design matrices, log density, gradient and predictions are checked against brms 2.23 itself.
- **Faster.** 17 of 18 benchmark models fit 2.2 to 18.1 times faster than brms, end to end (median 6.5×).
- **Broad.** All 45 response families brms documents and most of its formula language.
- **No silent gaps.** Anything not yet verified against brms is refused with an error that names it.

## Install

```bash
pip install "autobayes[jax] @ git+https://github.com/andrew-dou/AutoBayes"
```

Python 3.11. The `jax` extra adds the JAX/NumPyro sampler, and a GPU also needs a CUDA build of the same JAX version.
Dependencies are pinned to the tested stack, so install into a fresh virtual environment.

## Quick start

```python
import numpy as np
import pandas as pd
import autobayes as ab

rng = np.random.default_rng(1)
df = pd.DataFrame({"x": rng.normal(size=400), "g": rng.choice(list("abcdefgh"), size=400)})
df["y"] = rng.binomial(1, 1 / (1 + np.exp(-(0.3 + 0.8 * df["x"]))))

# brms: brm(y ~ x + (1 + x | g), family = bernoulli(), prior = ...)
priors = ab.Priors(intercept=ab.Normal(0, 2.5), b=ab.Normal(0, 1),
                   sd={"g": {"Intercept": ab.HalfNormal(1), "x": ab.HalfNormal(1)}},
                   cor={"g": ab.LKJ(2)})
model = ab.bernoulli("y ~ x + (1 + x | g)", df, priors)
fit = ab.fit(model, backend="numpyro", chains=4, seed=1)   # device="gpu" for a GPU

print(ab.summary(model, fit))           # brms-style summary
model.predict(fit, kind="mean")         # posterior_epred
ab.loo(model, fit)                      # PSIS-LOO
ab.hypothesis(model, fit, "x > 0")
```

Priors are explicit unless you ask for brms's defaults with `ab.default_priors(formula, df, family="bernoulli")`.
More in [examples/](examples/README.md).

## What it covers

| Area | Highlights |
|---|---|
| [Response families](docs/README.md#response-families) | Gaussian, Student-t, Bernoulli, binomial, Poisson, negative binomial, Gamma, lognormal, Beta, Weibull, zero-inflated and hurdle, ordinal and categorical, multinomial, Dirichlet, mixtures, Wiener, Cox |
| [Population-level terms](docs/README.md#population-level-terms) | interactions of any order, `poly()`, `scale()`, `I()`, `offset()`, monotonic `mo()` |
| [Group-level terms](docs/README.md#group-level-terms) | `(1 + x \| g)`, `(1 + x \|\| g)`, `g:h`, `g/h`, `mm()`, `gr(by = , cov = , dist = )`, large N with many levels |
| [Special terms](docs/README.md#special-terms) | `gp()`, `ar()`, `arma()`, `unstr()`, `car()`, `sar()`, `me()`, `mi()` |
| [Model structure](docs/README.md#model-structure) | distributional (`sigma ~ z`), multivariate, non-linear (`nl = TRUE`) |
| [Addition terms](docs/README.md#addition-terms-and-data) | `weights()`, `cens()`, `trunc()`, `se()`, `rate()`, `subset()` |
| [Priors](docs/README.md#priors) | explicit, brms's defaults, `horseshoe()`, `R2D2()` |
| [Post-processing](docs/README.md#fitting-and-post-processing) | `predict()`, `loo`, `waic`, `loo_compare`, stacking weights, `bayes_R2`, `hypothesis`, `conditional_effects`, `summary` |

Not yet: `s()` and `t2()` splines, K-fold cross-validation and some family-context pairs. The
[docs index](docs/README.md) has a page per feature and the [capability map](docs/current-capabilities.md) lists everything.

## Speed versus brms

Same formula, priors, data and sampler settings (four chains, 1000 warm-up and 1000 kept draws). brms 2.23 with rstan
against AutoBayes with NumPyro on the CPU, one run each on an Apple M1 Pro, 25 October 2026.

| Model | Rows | brms (s) | AutoBayes (s) | Faster |
|---|---:|---:|---:|---:|
| Bernoulli, `(1 + x \| g)` | 2,000 | 36.8 | 7.0 | 5.3× |
| cumulative, five categories | 1,500 | 58.9 | 6.7 | 8.8× |
| AR(1) panel | 2,000 | 28.3 | 1.6 | 18.1× |
| `mvbind(y1, y2)` with residual correlation | 1,000 | 43.8 | 3.6 | 12.2× |
| exact GP, `gp(x)` | 200 | 497.6 | 619.8 | 0.8× |

Stan's compile time is most of the gap on small models, and JAX's gradient is cheaper per step on 16 of the 18. Every
compared posterior mean agrees within 2.71 combined Monte Carlo standard errors. brms can refit new data without
recompiling, so for repeated fits compare the sampler times in the
[full benchmark](docs/brms-parity/reports/benchmark-2026-10-25.pdf).

## How it is verified

brms 2.23 turns each case (a formula, family, priors and simulated data) into a frozen fixture. A feature merges only when
every one of its cases passes these gates.

| Checks | Tolerance |
|---|---|
| design matrices | 1e-12 |
| log density and gradient | relative 1e-8 and 1e-7 |
| derived quantities and predictions | relative 1e-9 |
| JAX density against PyTensor | relative 1e-8 |
| brms's default-prior table | string for string |

Tolerances never loosen and fixtures never change. Where brms's own arithmetic is inexact (the cloglog link, `cens()`,
`trunc()`, the cumulative probit gradient), those entries are checked against a 50-digit reference instead. Details:
[the loop and its gates](docs/brms-parity/LOOP.md) and [every divergence from brms](docs/brms-parity/divergences.md).

## Development

```bash
git clone https://github.com/andrew-dou/AutoBayes && cd AutoBayes
uv sync --locked --extra jax --extra dev
uv run --no-sync pytest tests -q -m "not slow and not sampling"   # the deterministic suite, brms oracle included
```

R and brms are needed only to freeze new fixtures ([oracle](oracle/README.md)). If `~/.pytensor` is not writable, set
`PYTENSOR_FLAGS=base_compiledir=<a writable dir>`.

## Limits

- Beyond the benchmark models, features added since October 2026 are checked against brms but have not been fitted.
- GPU sampling has been validated on the earliest models only.

## License

MIT. To cite AutoBayes, use GitHub's "Cite this repository" button ([CITATION.cff](CITATION.cff)).
