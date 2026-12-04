# AutoBayes documentation

Start with [current capabilities](current-capabilities.md) (everything supported and what checks it) and
[divergences from brms](brms-parity/divergences.md) (every known difference, with its evidence). Each page below covers
one feature: the syntax, what it matches in brms, and what is refused.

## Response families

- Continuous: [Weibull, exponential, skew-normal, shifted lognormal, ex-Gaussian, inverse Gaussian, von Mises, asymmetric Laplace, Frechet and GEV](continuous-families.md), [Gamma](gamma.md), [lognormal](lognormal.md), [Student-t](student-responses.md) and [Student-t with learned `nu`](student-learned-nu.md)
- Counts: [Poisson](poisson-responses.md), [negative binomial](negbinomial.md), [beta-binomial, geometric and `negbinomial2`](discrete-families.md)
- Proportions and bounded: [Beta](beta.md), [zero-one-inflated Beta, `xbeta`, zero-inflated beta-binomial and hurdle ordinal](bounded-families.md)
- [Zero-inflated and hurdle families](zero-inflated-hurdle.md)
- [Ordinal and categorical](ordinal-categorical.md) (`cumulative`, `sratio`, `cratio`, `acat`, `categorical`) and [grouped thresholds](grouped-thresholds.md)
- Several categories: [multinomial and Dirichlet-multinomial counts](multinomial.md), [Dirichlet and logistic-normal proportions](dirichlet-logistic-normal.md)
- [Finite mixtures](mixtures.md), the [Wiener diffusion model](wiener.md) and the [Cox proportional hazards model](cox.md)
- [Links](links.md): probit, cloglog and the other links each family takes

## Population-level terms

- [Interactions](interactions.md) and [R's term algebra](term-algebra.md): `a:b`, `a*b`, `(a + b + c)^2`, `-` to remove a term
- [Transforms](transforms.md) and [expressions](expressions.md): `log()`, `I()`, `scale()`, `poly()`, `factor()`
- [Offsets](offset.md), [monotonic effects](monotonic.md) `mo(x)`, [ordered factors](ordered-factors.md) and [column types](column-types.md)

## Group-level terms

- [Independent varying slopes](varying-slopes.md) `(1 + x || g)` and [correlated slopes](correlated-slopes.md) `(1 + x | g)`
- [Grouping syntax](grouping-syntax.md) `g:h`, `g/h` and [group-term syntax](group-term-syntax.md) (slopes alone, factor and `mo()` slopes)
- [Multi-membership, `gr(by = )` and shared correlation IDs](multi-membership-and-by.md) and [`gr(cov = )`, `gr(dist = "student")`](gr-cov-dist.md)
- [Scaling](scaling.md) to large N and many groups

## Special terms

- [Gaussian processes](gaussian-processes.md) `gp()` and their [extensions](special-term-ext.md) (`mo()` interactions and ids, `me(gr = )`, `cs()` expressions)
- Residual correlation: [`ar()`, `ma()`, `arma()`](autocorrelation.md), [`fcor(M)`](fcor.md), [`unstr()` and `cosy()`](unstr-cosy.md)
- [Missing values `mi()` and measurement error `me()`](missing-and-measurement-error.md)
- Spatial: [`car()`](spatial-car.md) and [`sar()`](spatial-sar.md)

## Model structure

- [Distributional formulas](distributional.md) (`sigma ~ z`), [with group-level terms and offsets](distributional-groups.md), and [for the newer families](contexts-newer-families.md)
- [Multivariate models](multivariate.md) `mvbind()`, [their extensions](multivariate-ext.md) and [`subset()`](subset.md)
- [Non-linear formulas](nonlinear.md) `nl = TRUE`

## Addition terms and data

- [`weights()`, `cens()` and `trunc()`](addition-terms.md), [censoring and truncation beyond the Gaussian](cens-trunc-families.md)
- [`se()` and `rate()`](se-rate.md) and [dropping rows with missing values](missing-rows.md)

## Priors

- [brms's default priors](default-priors.md), [class-wide priors with overrides](class-priors.md), [`horseshoe()` and `R2D2()`](shrinkage-priors.md)
- [Prior-predictive draws](prior-predictive.md)

## Fitting and post-processing

- [Post-processing](post-processing.md): `log_lik`, `loo`, `waic`, `loo_compare`, `model_weights`, `bayes_R2`, `hypothesis`, `conditional_effects`
- [Linear-predictor draws](linear-prediction.md) and [predictions without group effects](group-exclusion.md)
- [Summaries](summaries.md): `fixef`, `ranef`, `coef`, `VarCorr`, `posterior_summary`, `summary`, `residuals`

## Verification

- [How features are added and checked](brms-parity/LOOP.md): the oracle-gated loop and its six gates
- [Freezing brms fixtures](../oracle/README.md) and the feature ledger, [ledger.json](brms-parity/ledger.json) (`python tools/parity_status.py`)
- Benchmarks against brms: [25 October 2026](brms-parity/reports/benchmark-2026-10-25.pdf) (18 models) and [17 October 2026](brms-parity/reports/benchmark-2026-10-17.pdf), with the [scripts](../examples/brms_parity/README.md)

## Internals

- [The family registry](families.md), [the term model](term-model.md)
- [Fit provenance](fit-binding.md) and [record identity](record-identity.md)
- [Namespace and messages](namespace-and-messages.md) and [syntax fixes](syntax-fixes.md) from the syntax audit

## Archive

The development record that predates this layout (milestone decision records and their evidence, tier and status reviews)
is kept at commit [`1dcaef5`](https://github.com/andrew-dou/AutoBayes/tree/1dcaef5d108271cce0987ceac016ce3bd98e7c28/docs).
