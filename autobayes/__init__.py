"""AutoBayes: brms-style Bayesian multilevel models in Python.

Write a brms formula, family and priors. AutoBayes builds the same model in PyMC (through Bambi where Bambi
covers it), samples it with NUTS on the CPU or through JAX/NumPyro on a CPU or GPU, and gives back brms's
post-processing: predictions, ``log_lik``, PSIS-LOO, WAIC, ``bayes_R2``, ``hypothesis()`` and conditional effects.
Every supported construct is checked against brms 2.23 on frozen fixtures. Anything not yet checked is refused with
an error that names it.

    import autobayes as ab
    priors = ab.Priors(intercept=ab.Normal(0, 2.5), b=ab.Normal(0, 1), sd=ab.HalfNormal(1))
    model = ab.bernoulli("y ~ x + (1 | g)", df, priors)
    fit = ab.fit(model, backend="numpyro", chains=4, seed=1)
    model.predict(fit, kind="mean")

Documentation: https://github.com/andrew-dou/AutoBayes (docs/README.md indexes the guides and
docs/current-capabilities.md maps every supported construct).
"""
import os as _os

# Two JAX settings that must precede anything else, done at import because that is the
# one place that reliably precedes a researcher's first jax.devices() call:
# - float64. JAX defaults to float32, which is not acceptable for a log density you
#   intend to trust. fit() re-asserts it.
# - the host device count, so CPU chains on the NumPyro path run in parallel. This is
#   a no-op if JAX is already initialised (fit() then reports sequential chains and
#   says why) and is skipped when AUTOBAYES_HOST_DEVICES=0.
try:
    import numpyro as _numpyro
    import jax as _jax

    _n = int(_os.environ.get("AUTOBAYES_HOST_DEVICES", min(_os.cpu_count() or 1, 8)))
    if _n > 0:
        _numpyro.set_host_device_count(_n)
    _jax.config.update("jax_enable_x64", True)
except ImportError:
    pass

from autobayes.formula import FormulaError
from autobayes.priors import (
    Beta,
    Dirichlet,
    Exponential,
    Flat,
    Gamma,
    HalfCauchy,
    HalfNormal,
    HalfStudentT,
    InverseGamma,
    LKJ,
    Normal,
    Prior,
    PriorError,
    Priors,
    StudentT,
    Uniform,
)
from autobayes.default_priors import default_priors
from autobayes.model import (Model, bernoulli, beta, binomial, categorical, cumulative, gamma, gaussian, hurdle_poisson, lognormal,
                             mixture, negbinomial, student, poisson, zero_inflated_poisson)
from autobayes.multivariate import MultivariateModel
from autobayes.inference import DeviceError, FitResult, fit
from autobayes.predict import predict
from autobayes.prior_predictive import prior_predictive
from autobayes.post_processing import Loo, bayes_R2, log_lik, loo
from autobayes.post_processing import Waic, loo_compare, model_weights, waic   # D05, docs/post-processing.md
from autobayes.hypothesis import Hypothesis, hypothesis                       # D06, docs/post-processing.md
from autobayes.conditional_effects import conditional_effects                # D06
from autobayes.prior_draws import prior_draws                                # E05: brms's sample_prior draws, docs/post-processing.md
from autobayes import diagnostics, session   # their functions are imported from these modules (F09, docs/namespace-and-messages.md)
from autobayes.nonlinear import NonlinearModel        # non-linear formulas, nl=True (C02, docs/nonlinear.md)
from autobayes.model import exgaussian, exponential, shifted_lognormal, skew_normal, weibull   # D01, docs/continuous-families.md
from autobayes.model import beta_binomial, geometric, negbinomial2   # D02, docs/discrete-families.md
from autobayes.shrinkage import Horseshoe, R2D2   # D07: brms's horseshoe() and R2D2() on b, docs/shrinkage-priors.md
from autobayes.model import acat, cratio, sratio                    # D04, docs/ordinal-categorical.md
from autobayes.model import (hurdle_gamma, hurdle_lognormal, hurdle_negbinomial, zero_inflated_beta,   # D03, docs/zero-inflated-hurdle.md
                             zero_inflated_binomial, zero_inflated_negbinomial)
from autobayes.model import (hurdle_cumulative, xbeta, zero_inflated_beta_binomial,   # E01, docs/bounded-families.md
                             zero_one_inflated_beta)
from autobayes.model import asym_laplace, frechet, gen_extreme_value, inverse_gaussian, von_mises   # E02, docs/continuous-families.md
from autobayes.priors import Logistic   # E03: brms's logistic() on a zi / hu formula's intercept, docs/contexts-newer-families.md
from autobayes.model import wiener   # F04, docs/wiener.md
from autobayes.multinomial import MultinomialModel, dirichlet_multinomial, multinomial   # F01a, docs/multinomial.md
from autobayes.model import dirichlet, logistic_normal   # F01b: cbind() responses on the simplex, docs/dirichlet-logistic-normal.md
from autobayes.summaries import Summary, VarCorr, coef, fixef, posterior_summary, ranef, residuals, summary   # F07, docs/summaries.md
from autobayes.model import cox   # F05, docs/cox.md
from autobayes.post_processing import loo_model_weights   # loo's stacking weights, exact (divergence D126), docs/post-processing.md

__all__ = [
    "Beta", "DeviceError", "Dirichlet", "Exponential", "FitResult", "Flat", "FormulaError", "Gamma", "HalfCauchy",
    "HalfNormal", "HalfStudentT", "InverseGamma", "LKJ", "Model", "MultivariateModel", "Normal", "Prior",
    "PriorError", "Priors", "StudentT", "bernoulli", "beta", "binomial", "default_priors", "fit",
    "gamma", "lognormal", "negbinomial", "student", "poisson", "gaussian",
    "predict", "prior_predictive", "zero_inflated_poisson", "hurdle_poisson", "cumulative", "categorical",
    "mixture",
    "Loo", "bayes_R2", "log_lik", "loo",
]
__all__ += ["NonlinearModel"]                          # C02
__all__ += ["Waic", "loo_compare", "model_weights", "waic"]   # D05
__all__ += ["Uniform", "exgaussian", "exponential", "shifted_lognormal", "skew_normal", "weibull"]   # D01
__all__ += ["Hypothesis", "conditional_effects", "hypothesis"]   # D06
__all__ += ["beta_binomial", "geometric", "negbinomial2"]   # D02
__all__ += ["Horseshoe", "R2D2"]                       # D07
__all__ += ["acat", "cratio", "sratio"]                             # D04
__all__ += ["hurdle_gamma", "hurdle_lognormal", "hurdle_negbinomial", "zero_inflated_beta", "zero_inflated_binomial",
            "zero_inflated_negbinomial"]   # D03
__all__ += ["prior_draws"]                             # E05
__all__ += ["hurdle_cumulative", "xbeta", "zero_inflated_beta_binomial", "zero_one_inflated_beta"]   # E01
__all__ += ["asym_laplace", "frechet", "gen_extreme_value", "inverse_gaussian", "von_mises"]   # E02
__all__ += ["Logistic"]                                # E03
__all__ += ["wiener"]                                  # F04
__all__ += ["MultinomialModel", "dirichlet_multinomial", "multinomial"]   # F01a
__all__ += ["dirichlet", "logistic_normal"]            # F01b
__all__ += ["Summary", "VarCorr", "coef", "fixef", "posterior_summary", "ranef", "residuals", "summary"]   # F07
__all__ += ["cox"]                                     # F05
__all__ += ["loo_model_weights"]                       # D126
__version__ = "0.8.0"

# F09 (docs/namespace-and-messages.md): names of the scaffold era's session records and of the term model's internals, no
# longer exported (``from autobayes import *`` leaves them out). Each stays importable from its module; reaching it as
# ``autobayes.<name>`` still works and warns once per name with a DeprecationWarning naming that module.
_MOVED = {
    "compare_records": "autobayes.session", "environment": "autobayes.session", "fit_record": "autobayes.session",
    "format_comparison": "autobayes.session", "format_environment": "autobayes.session",
    "panel": "autobayes.diagnostics",
    "Categorical": "autobayes.formula", "GroupTerm": "autobayes.formula", "ModelSpec": "autobayes.formula",
    "PopTerm": "autobayes.formula", "parse_formula": "autobayes.formula",
    "NonlinearSpec": "autobayes.nonlinear",
}


def __getattr__(name):
    module = _MOVED.get(name)
    if module is None:
        raise AttributeError(f"module 'autobayes' has no attribute {name!r}")
    import importlib
    import warnings

    value = getattr(importlib.import_module(module), name)
    warnings.warn(f"autobayes.{name} is deprecated and will be removed from the top-level namespace; import it from its "
                  f"module: from {module} import {name}", DeprecationWarning, stacklevel=2)
    globals()[name] = value                                  # found here from now on: one warning per name
    return value
