"""The formula grammar, its validation, and the term model a parsed formula is made of.

A parsed formula is a ``ModelSpec`` holding population-level terms (``PopTerm``: ``x``, ``z``, ``x:z``) and
group-level terms (``GroupTerm``: ``(1 | g)``, ``(1 + x || g)``, ``(1 + x | g)``); every flat view of the formula (``predictors``,
``terms``, ``columns``, ``groups``, ...) is derived from those two tuples. See docs/term-model.md.

Supported::

    response ~ [1 + | 0 +] predictor [+ predictor ...] [+ a:b ...] [+ offset(col) | offset(log(col))]
               [+ (1 | factor) | (1 + x [+ w ...] || factor) | (1 + x [+ w ...] | factor) ...]
    successes | trials(n) ~ ...  the same right-hand side  (binomial, brms syntax)
    response | weights(col) ~ ...  (and successes | trials(n) + weights(col) ~ ...)

``offset(col)`` and ``offset(log(col))`` (A06) add a known column to the linear predictor with no coefficient and
no prior, as brms's ``offset()`` does; one offset term per formula, held in ``ModelSpec.offset`` (docs/offset.md).

brms's response addition terms other than ``trials()`` (B02, docs/addition-terms.md) are ``AdditionTerm`` entries of
``ModelSpec.additions``, joined with ``+`` after the ``|`` as brms writes them: ``weights(col)`` multiplies each row's
log likelihood by its weight. ``cens(col)`` gives each row a censoring code and ``trunc(lb = a, ub = b)`` truncates the
response (Gaussian); both were withheld (``PARKED_ADDITIONS``) until P6 accepted them against two references, brms where
brms's own numbers are exact and a committed 50-digit reference where they are not (divergences D24, D25). E04
(docs/cens-trunc-families.md) offers ``cens(col)`` and brms's interval censoring ``cens(col, y2)`` (code 2: the response
lies in ``(y, y2]``) for the Weibull and lognormal families too (the Gamma family's is implemented and withheld,
``FamilySpec.parked_additions``, divergence D120), and ``trunc(ub = b)`` for the Poisson and negative binomial families, whose
bounds are integers and inclusive, a lower bound included: its expected value is the mean of the distribution the likelihood
truncates, accepted against two references where brms's is the mean above the bound plus one (P6; divergence D121).

An interaction ``a:b`` (or ``a*b`` = ``a + b + a:b``) is two-way between any two main effects of the formula (A04,
docs/interactions.md): numeric by declared categorical (``x:z``, the numeric column times each non-reference
indicator), numeric by numeric (``x:w``, the elementwise product, one coefficient) or categorical by categorical
(``z:h``, one indicator product per cell of non-reference levels, R's treatment coding of the interaction). Both
main effects are required; three-way interactions are refused. G03 (docs/term-algebra.md, ``autobayes.term_algebra``) reads R's
term algebra (``a * b * c``, ``(a + b)^2``, ``(a + b):c``, ``- t``, a term written twice once, R's term order): a two-way
interaction of two main effects is the term above; any other interaction is a ``"product"`` term, one design column each,
coded by R's rule for a factor whose margin is absent.

A predictor may be an in-formula transform of one numeric column (A05, docs/transforms.md): ``log(col)``,
``exp(col)``, ``sqrt(col)``, ``I(col^k)`` with integer ``k``, ``I(col * k)``, ``I(col + k)``, ``I(col - k)`` with a
numeric constant ``k``. It is a term of kind ``"transform"`` named as written, with one design column (the
evaluated function of the raw column, recomputed on new rows) and one coefficient; anything else inside a call is
refused with the supported list.

A grouping factor is a column, or two columns combined (A03, docs/grouping-syntax.md): ``(1 | g:h)`` groups by the
observed ``(g, h)`` combinations, labelled ``g_h`` as brms labels them, and ``(1 | g/h)`` is brms's nesting
shorthand for ``(1 | g) + (1 | g:h)``.

A model may also be given a list of formulas (B01, docs/distributional.md): the response formula first, then one
formula per distributional parameter, ``["y ~ x + (1 | g)", "sigma ~ z"]`` (brms's ``bf(y ~ x + (1 | g), sigma ~ z)``).
Each distributional formula is parsed as a formula of its own (population-level terms only, its own intercept) into
``ModelSpec.dpars``; which parameters take one is the family's (``FamilySpec.distributional_link``).

``mo(col)`` is brms's monotonic effect of an ordinal predictor (B03, docs/monotonic.md): a population-level term of kind
``"monotonic"`` with no column in the design ``X``; its coefficient (brms's ``bsp``) multiplies ``mo(col)_i = D * sum_{k <=
x_i} simo[k]``, the share of the simplex ``simo`` up to row ``i``'s value coded ``0..D``. The column holds whole numbers
(coded as the value minus the smallest fitted value) or an ordered pandas Categorical (coded by its declared categories
that the fitted rows take); ``ModelSpec.monotonics`` keeps that coding once the data are seen. Interactions with a
``mo()`` term, ``mo()`` in a group-level or distributional formula and ``mo()``'s ``id`` argument are refused.

``gp(col)`` and ``gp(col, k = K, c = C)`` are brms's Gaussian process of one numeric column, exact or Hilbert-space
approximate (C03, docs/gaussian-processes.md), with the squared-exponential kernel and brms's scaling of the input: terms of
the linear predictor without a coefficient of class ``b``, held in ``ModelSpec.gp_terms`` (``GaussianProcess``, whose
inputs and scaling are known once the data are seen). Several covariates in one ``gp()``, ``by``, other kernels, ``iso``,
``gr = FALSE``, ``cmc``, ``scale = FALSE``, interactions with ``gp()``, and ``gp()`` in a group-level or distributional
formula are refused.

brms's autocorrelation terms ``ar(time, gr, p)``, ``ma(time, gr, q)`` and ``arma(time, gr, p, q)`` in its regression
formulation (C04, docs/autocorrelation.md) are held in ``ModelSpec.autocor`` (``autocor.Autocor``), one per formula: not
a population-level term (no design column, no ``b`` coefficient), the coefficients ``ar`` and ``ma`` are its own.
brms's fixed residual covariance ``fcor(M)`` (F03a, docs/fcor.md) is held in ``ModelSpec.fcor`` (``fcor.Fcor``), one per
formula: no design column and no parameter, the name of a matrix in ``data2`` that the likelihood reads.
brms's residual correlation structures ``unstr(time, gr)`` and ``cosy(time, gr)`` (F03b, docs/unstr-cosy.md) are held in
``ModelSpec.timecor`` (``timecor.TimeCor``), one per formula, likewise without a design column.

``me(x, sdx)`` and ``mi(col)`` are brms's measurement-error and missing-value terms (C06,
docs/missing-and-measurement-error.md), special terms like ``mo()``: kinds ``"measurement_error"`` and ``"missing"``, a
coefficient (brms's ``bsp``) and no design column. ``me(x, sdx)`` multiplies the latent values of a predictor ``x``
observed with the known standard deviations ``sdx`` (one such term, Gaussian family); ``mi(col)`` multiplies a column whose
missing values are parameters of the model, which another formula of a multivariate model, ``col | mi() ~ ...``, models
(the addition term ``mi()``, ``AdditionTerm("mi")``; ``ModelSpec.missing_columns``). Both are refused in interactions,
group-level and distributional formulas, with brms's ``gr`` and ``idx`` arguments, next to another kind of special term,
and for families that do not take them.

brms's multi-membership term ``(1 | mm(g, g2, weights = cbind(w1, w2)))``, ``(1 | gr(g, by = gby))`` (one SD per level of
``gby``) and a correlation ID ``(1 + x |p| g)`` shared with a distributional formula's ``sigma ~ 1 + (1 |p| g)`` (D08,
docs/multi-membership-and-by.md) are ``GroupTerm`` fields (``members``/``weights``, ``by``, ``id``); the first two are built by the
model itself (``GroupTerm.custom``), the third by Bambi and then correlated across the formulas (``ModelSpec.shared_ids``).
G05b (docs/gr-cov-dist.md) adds brms's ``gr(g, cov = A)`` (a known covariance of the levels, ``A`` from ``data2``;
``GroupTerm.cov``), ``gr(g, dist = "student")`` (Student-t effects; ``GroupTerm.dist``), varying slopes in ``mm()``, ``mmc(x1,
x2)`` (member ``k``'s own covariate) and ``mm(..., scale = FALSE)`` (``GroupTerm.unscaled``), all built by the model itself too.
brms's category-specific effect ``cs(x)`` (D04, docs/ordinal-categorical.md) is a special term too, kind
``"category_specific"``: no design column and one coefficient per threshold (brms's ``bcs``, class ``b``), for the families that
take it (``FamilySpec.category_specific``: sratio, cratio, acat); elsewhere, with an expression inside, next to the column as a
population-level term and in interactions and group-level terms it is refused naming the construct (divergences D89, D107).

Group-level terms are optional and additive across distinct factors (M3c-3): a formula without them is a population-only
model, as in brms ``brmsformula`` where group-level terms are optional; ``y ~ 1`` is intercept-only. ``(1 + x || g)``
is brms's independent varying intercept and slope (A01): each numeric population-level term named varies by level
with its own SD and no correlation (docs/varying-slopes.md); brms's correlated form ``(1 + x | g)`` (A02) gives the
coefficients a correlation matrix under an LKJ prior (docs/correlated-slopes.md).

Predictors are numeric columns, or categorical columns declared with ``categorical={column:
reference_level}`` (treatment coding, milestone M3a-1); each grouping variable is a column
and is coded independently with sorted fitted string levels. Bambi (via formulae) accepts a
much larger language; this module exists so that a formula outside the verified subset is
refused with an error naming the construct, rather than silently built.
"""
from __future__ import annotations

import re
import math
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields, replace
from functools import lru_cache
from types import MappingProxyType

import numpy as np
import pandas as pd

from autobayes import expressions

_IDENT = r"[A-Za-z_][A-Za-z0-9_.]*"
_FORMULA_RE = re.compile(rf"^\s*({_IDENT})\s*~\s*(.+?)\s*$", re.S)
_ADDITIONS_FORMULA_RE = re.compile(rf"^\s*({_IDENT})\s*\|\s*([^~]+?)\s*~\s*(.+?)\s*$", re.S)   # response | addition terms ~ rhs
_ADDITION_CALL_RE = re.compile(rf"^({_IDENT})\s*\((.*)\)$", re.S)                               # trials(n), weights(w), trunc(lb = 0)
_BAMBI_PROPORTION_RE = re.compile(r"^\s*(p|prop|proportion)\s*\(", re.S)
_GROUP_RE = re.compile(rf"^\(\s*([^|\s][^|]*?)\s*(\|\|?)\s*(.+?)\s*\)$", re.S)   # (inner | factor) or (inner || factor)
_OFFSET_RE = re.compile(r"^offset\s*\((.*)\)$", re.S)                             # offset(<inner>)
_OFFSET_LOG_RE = re.compile(rf"^log\s*\(\s*({_IDENT})\s*\)$", re.S)              # log(col) inside offset()
_NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"                           # a numeric literal: 2, 2.5, .5, 1e-1, -1
_TRANSFORM_FN_RE = re.compile(rf"^(log|exp|sqrt)\s*\(\s*({_IDENT})\s*\)$", re.S)                       # log(col)
_TRANSFORM_POW_RE = re.compile(rf"^I\s*\(\s*({_IDENT})\s*\^\s*([+-]?\d+)\s*\)$", re.S)               # I(col^k), integer k
_TRANSFORM_OP_RE = re.compile(rf"^I\s*\(\s*({_IDENT})\s*([*+-])\s*({_NUMBER})\s*\)$", re.S)          # I(col * k), I(col + k), I(col - k)
_TRANSFORM_OP_FIRST_RE = re.compile(rf"^I\s*\(\s*({_NUMBER})\s*([*+])\s*({_IDENT})\s*\)$", re.S)     # I(k * col), I(k + col)
_CS_RE = re.compile(r"^cs\s*\((.*)\)$", re.S)                                                        # cs(<inside>), brms's category-specific effect (D04)
_CS_TERM_RE = re.compile(rf"^cs\(({_IDENT})\)(?:\[([^\]]+)\])?$")                                     # cs(col); G10: cs(z)[q], level q of z
_MO_RE = re.compile(r"^mo\s*\((.*)\)$", re.S)                                                        # mo(<inside>), brms's monotonic effect (B03)
_MO_TERM_RE = re.compile(rf"^mo\(({_IDENT})\)$")                                                    # the canonical spelling mo(col)
_ME_RE = re.compile(r"^me\s*\((.*)\)$", re.S)                                                        # me(<inside>), brms's measurement error (C06)
_ME_TERM_RE = re.compile(rf"^me\(({_IDENT}), ({_IDENT})(?:, gr = ({_IDENT}))?\)$")                     # the canonical spelling me(x, sdx); G10: gr
_MI_RE = re.compile(r"^mi\s*\((.*)\)$", re.S)                                                        # mi(<inside>), brms's missing values (C06)
_MI_TERM_RE = re.compile(rf"^mi\(({_IDENT})\)$")                                                    # the canonical spelling mi(col)
_ORDERED_RE = re.compile(r"^ordered\s*\((.*)\)$", re.S)                                              # F08: R's ordered(col) in a formula
_SMOOTH_RE = re.compile(r"^(s|t2|te|ti)\s*\(", re.S)                                                  # F08: brms's (mgcv's) smooth terms
MI_CALL_RE = re.compile(r"(?<![A-Za-z0-9_.])mi\s*\(")                                                 # an mi( call anywhere in a formula (C06)
MVBIND_RE = re.compile(r"^\s*mvbind\s*\(", re.S)                                                       # brms's multivariate mvbind(y, y2) ~ ... (C01)
_MMC_RE = re.compile(r"^mmc\s*\((.*)\)$", re.S)                                                      # G05b: mmc(x1, x2) inside an mm() term
_MMC_TERM_RE = re.compile(rf"^mmc\(({_IDENT}(?:, {_IDENT})+)\)$")                                    # its canonical spelling
GROUP_DISTRIBUTIONS = ("gaussian", "student")                                                        # G05b: gr()'s dist = (brms's choices)


def mmc_columns(coef: str) -> tuple[str, ...] | None:
    """G05b: the member columns of brms's ``mmc(x1, x2)`` coefficient of a multi-membership term, in member order, from its
    canonical spelling; None for any other coefficient."""
    m = _MMC_TERM_RE.match(coef)
    return tuple(m.group(1).split(", ")) if m else None
# F01b: the refusal of a one-column response for a simplex family (a matrix column of the data is not read)
SIMPLEX_RESPONSE = ("the {family} family's response is written cbind(y1, ..., yK) ~ ..., one column per category (brms's matrix "
                    "response; a matrix column of the data is not read here)")
CBIND_RE = re.compile(r"^\s*cbind\s*\(", re.S)                                                         # brms's matrix response cbind(y1, y2, ...) (F01a, F01b)
_CBIND_FORMULA_RE = re.compile(r"^\s*cbind\s*\(([^()]*)\)\s*(\|[^~]*)?~\s*(.+?)\s*$", re.S)            # F01b: cbind(<columns>) [| additions] ~ rhs
SUBSET_CALL_RE = re.compile(r"(?<![A-Za-z0-9_.])subset\s*\(")                                        # brms's subset() addition term (F06c)
_GP_RE = re.compile(r"^gp\s*\((.*)\)$", re.S)                                                        # gp(<inside>), brms's Gaussian process (C03)
_AUTOCOR_RE = re.compile(r"^(ar|ma|arma|cosy|car|sar|unstr)\s*\(", re.S)   # brms's autocorrelation terms (C04; autobayes.autocor)
_SAR_RE = re.compile(r"^sar\s*\(", re.S)                                                              # brms's sar(M, type) (F02b; autobayes.sar)
_FCOR_RE = re.compile(r"^fcor\s*\(", re.S)                  # brms's fixed residual covariance fcor(M) (F03a; autobayes.fcor)
_CAR_RE = re.compile(r"^car\s*\(", re.S)                       # brms's spatial CAR term (F02a; autobayes.car), read before the others
_TIMECOR_RE = re.compile(r"^(unstr|cosy)\s*\(", re.S)                                               # brms's unstr() and cosy() (F03b; autobayes.timecor)
SUPPORTED_TRANSFORMS = expressions.SUPPORTED   # G04: what in-formula transforms are read (docs/expressions.md)

COUNT_CAP = 10**6   # the validated domain for binomial counts per row (docs/history/m2-decision.md at commit 1dcaef5, repair record)


class FormulaError(ValueError):
    """A formula AutoBayes does not support (the message names the construct), or one that does not match the data."""


POLY_LEVELS_MAX = 16   # F08: an ordered factor of more levels is refused (docs/ordered-factors.md, divergence D168)


def poly_contrast_labels(k: int) -> tuple[str, ...]:
    """R's names of the ``k - 1`` polynomial contrasts of ``k`` ordered levels (F08): ``.L``, ``.Q``, ``.C``, then ``^4``,
    ``^5``, ... for the degrees from 4 (brms renames ``^`` to ``E`` in its coefficient names: ``foE4``)."""
    return tuple({1: ".L", 2: ".Q", 3: ".C"}.get(d, f"^{d}") for d in range(1, k))


@lru_cache(maxsize=None)
def poly_contrasts(k: int) -> np.ndarray:
    """R's ``contr.poly(k)`` from its definition (F08, docs/ordered-factors.md): column ``d`` (degree ``d = 1 .. k - 1``) is
    the polynomial of degree ``d`` in the scores ``1 .. k`` that is orthogonal to every polynomial of lower degree over those
    ``k`` points with equal weights, has a positive leading coefficient and unit Euclidean norm. The polynomials are built
    by the three-term recurrence of monic orthogonal polynomials, ``p_{d+1}(x) = (x - a_d) p_d(x) - b_d p_{d-1}(x)`` with
    ``a_d = <x p_d, p_d> / <p_d, p_d>`` and ``b_d = <p_d, p_d> / <p_{d-1}, p_{d-1}>``, in exact rational arithmetic on the
    centred scores ``2i - (k + 1)`` (so every ``a_d`` is 0); only the final division by the norm is rounded."""
    from fractions import Fraction

    if not 2 <= k <= POLY_LEVELS_MAX:
        raise ValueError(f"polynomial contrasts are built for 2 to {POLY_LEVELS_MAX} levels, got {k}")
    x = [Fraction(2 * i - (k + 1)) for i in range(1, k + 1)]
    prev, cur = [Fraction(0)] * k, [Fraction(1)] * k
    prev_norm, cols = None, []
    for _ in range(1, k):
        norm = sum(v * v for v in cur)
        a = sum(xi * v * v for xi, v in zip(x, cur)) / norm
        b = norm / prev_norm if prev_norm is not None else Fraction(0)
        prev, cur, prev_norm = cur, [(xi - a) * v - b * u for xi, v, u in zip(x, cur, prev)], norm
        scale = math.sqrt(sum(v * v for v in cur))
        cols.append([float(v) / scale for v in cur])
    return np.array(cols, dtype=float).T


@dataclass(frozen=True)
class Categorical:
    """A categorical main effect: treatment or full-level coding (docs/history/m3c2-decision.md at commit 1dcaef5).

    ``levels`` are the distinct string labels present in the fitted rows in ``sorted`` order
    (empty until the data are seen); ``reference`` is the declared reference label, which
    must be one of them; ``coefficients`` are the levels without the reference, in order,
    one dummy column and one coefficient each, unless ``full_rank`` includes every level
    in reference-first order; ``unused`` lists a pandas Categorical's
    declared categories that do not occur in the fitted rows.

    F08 (docs/ordered-factors.md): ``coding="poly"`` is an ordered factor coded with R's polynomial contrasts, as brms codes
    an ordered factor predictor: an ordered pandas Categorical declared with ``categorical=``, or ``ordered(col)`` written in
    the formula (``term``, the term as written; the column's own name otherwise). Its ``levels`` are then the fitted levels
    in their order, its ``reference`` the lowest of them, and its term is one population-level term per contrast
    (``PopTerm`` kind ``"contrast"``, named ``contrast_columns``) rather than a categorical term.

    D172 (docs/column-types.md): ``from_dtype`` is ``"category"`` for an undeclared unordered pandas Categorical and ``"bool"`` for
    an undeclared boolean column, whose dtype declares the levels: they are then the fitted levels in the dtype's order (the
    Categorical's categories; ``FALSE``, ``TRUE``) and the reference the first of them, as brms codes a factor and a logical
    (``reference`` is empty until the data are seen); ``""`` for a declared column.
    """

    name: str
    reference: str
    levels: tuple[str, ...] = ()
    unused: tuple[str, ...] = ()
    full_rank: bool = False
    coding: str = "treatment"
    term: str | None = None
    from_dtype: str = ""

    @property
    def term_name(self) -> str:
        """F08: the term as written, ``ordered(z)`` or the column's name: the key of its priors."""
        return self.term or self.name

    @property
    def is_poly(self) -> bool:
        """F08: coded with R's polynomial contrasts (an ordered factor that is not the full-rank factor of a ``0 +`` formula)."""
        return self.coding == "poly"

    @property
    def contrast_labels(self) -> tuple[str, ...]:
        """F08: R's names of the polynomial contrasts, ``.L``, ``.Q``, ``.C``, ``^4``, ... (empty until the levels are known)."""
        return poly_contrast_labels(len(self.levels)) if self.is_poly and self.levels else ()

    @property
    def contrast_columns(self) -> tuple[str, ...]:
        """F08: the design columns of the polynomial contrasts, R's model-matrix names ``fo.L``, ``ordered(z).Q``, ``fo^4``."""
        return tuple(f"{self.term_name}{label}" for label in self.contrast_labels)

    @property
    def coefficients(self) -> tuple[str, ...]:
        return self.categories if self.full_rank else self.contrasts

    @property
    def contrasts(self) -> tuple[str, ...]:
        """Levels with a difference coefficient relative to the reference."""
        return tuple(l for l in self.levels if l != self.reference)

    @property
    def categories(self) -> tuple[str, ...]:
        """Reference first, then the other levels: the ordered Categorical handed to formulae."""
        return (self.reference, *self.contrasts)

    @property
    def columns(self) -> tuple[str, ...]:
        """Design-column labels, Bambi/formulae's own: ``z[level]`` per coefficient level."""
        return tuple(f"{self.name}[{l}]" for l in self.coefficients)


POP_TERM_KINDS = ("numeric", "categorical", "interaction", "transform", "monotonic", "measurement_error", "missing",
                  "category_specific", "contrast", "product", "special_product")
# brms's special terms (its bsp coefficients, and D04's category-specific bcs): a coefficient and no design column, built by
# this library, never by Bambi
SPECIAL_KINDS = ("monotonic", "measurement_error", "missing", "category_specific", "special_product")   # G10: special_terms


def monotonic_column(name: str) -> str | None:
    """The column of a monotonic term spelled ``mo(col)`` (B03), or None for any other term name."""
    m = _MO_TERM_RE.match(name)
    return m.group(1) if m else None


def measurement_error_columns(name: str) -> tuple[str, ...] | None:
    """The noisy column and the noise column of a measurement-error term spelled ``me(x, sdx)`` (C06), or None; G10: and the
    grouping column of ``me(x, sdx, gr = g)`` (docs/special-term-ext.md)."""
    m = _ME_TERM_RE.match(name)
    return (m.group(1), m.group(2), *((m.group(3),) if m.group(3) else ())) if m else None


def measurement_error_group(name: str) -> str | None:
    """G10: the grouping column of ``me(x, sdx, gr = g)`` (latent values shared within its levels), or None."""
    m = _ME_TERM_RE.match(name)
    return m.group(3) if m else None


def missing_column(name: str) -> str | None:
    """The column of a missing-value term spelled ``mi(col)`` (C06), or None for any other term name."""
    m = _MI_TERM_RE.match(name)
    return m.group(1) if m else None


def category_specific_column(name: str) -> str | None:
    """The column of a category-specific term spelled ``cs(col)`` (D04), or None for any other term name."""
    m = _CS_TERM_RE.match(name)
    return m.group(1) if m else None


def category_specific_level(name: str) -> str | None:
    """G10: the level of the factor column of a category-specific term ``cs(z)[q]`` (one contrast column of ``cs(z)``), or None
    (docs/special-term-ext.md)."""
    m = _CS_TERM_RE.match(name)
    return m.group(2) if m else None


def cs_label(term) -> str:
    """brms's ``Xcs`` column name of a category-specific term: its column (``cs(x)``), or for G10's ``cs(z)[q]`` the factor's
    column of level q, ``zq`` (R's treatment contrast of ``cs(x + z)``)."""
    column, level = category_specific_column(term.name), category_specific_level(term.name)
    return column if level is None else f"{column}{level}"


def cs_values(term, frame: pd.DataFrame, levels=None, *, where: str = "column") -> np.ndarray:
    """The values of a category-specific term's ``Xcs`` column on ``frame``: its numeric column, or for ``cs(z)[q]`` the
    indicator of level q (G10), a label outside the factor's fitted ``levels`` refused."""
    column, level = category_specific_column(term.name), category_specific_level(term.name)
    if level is None:
        return np.asarray(frame[column], dtype=np.float64)
    labels = np.array([_label(v) for v in frame[column].astype(object).tolist()], dtype=object)
    unknown = sorted(set(labels.tolist()) - set(levels)) if levels is not None else []
    if unknown:
        raise FormulaError(f"{where} {column!r} of {term.name!r} has levels {unknown} the model was not fitted with (its levels "
                           f"{list(levels)}; brms refuses new factor levels too)")
    return (labels == level).astype(np.float64)


@dataclass(frozen=True)
class Monotonic:
    """How a monotonic predictor ``mo(col)`` (B03, docs/monotonic.md) is coded, brms's ``get_mo_values``: each row's value
    becomes an integer ``0..D`` (brms's ``Xmo``), ``D`` (brms's ``Jmo``) the number of steps between the lowest and the
    highest value, each step with its share of the simplex. Whole numbers are coded as the value minus ``minimum``, the
    smallest fitted value, so every integer up to ``maximum`` is a value whether or not a fitted row takes it (brms's rule);
    an ordered pandas Categorical (brms's ordered factor) by the position among ``categories``, its declared categories that
    occur in the fitted rows, lowest first (brms drops a factor's unused levels before coding it). Nothing but the column is
    known until the data are seen; new rows are coded the same way and a value outside the fitted coding is refused (brms
    refuses it too)."""

    column: str
    minimum: int | None = None
    maximum: int | None = None
    categories: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "categories", tuple(self.categories))

    @property
    def term(self) -> str:
        """The term as the canonical formula writes it: ``mo(col)``."""
        return f"mo({self.column})"

    @property
    def ordered(self) -> bool:
        """Whether the column is an ordered Categorical (rather than whole numbers)."""
        return bool(self.categories)

    @property
    def known(self) -> bool:
        """Whether the coding has been read from the data."""
        return self.ordered or self.minimum is not None

    @property
    def D(self) -> int:
        """brms's ``Jmo``: the number of steps, which is the length of the simplex."""
        if not self.known:
            raise ValueError(f"the coding of {self.term!r} is known once the data are seen")
        return len(self.categories) - 1 if self.ordered else int(self.maximum) - int(self.minimum)

    @property
    def lowest(self) -> str:
        """The lowest value, as text (coded 0)."""
        return self.categories[0] if self.ordered else str(self.minimum)

    @property
    def highest(self) -> str:
        """The highest value, as text (coded D)."""
        return self.categories[-1] if self.ordered else str(self.maximum)

    def values(self) -> tuple[str, ...]:
        """Every value of the coding as text, lowest first: the value coded ``k`` is ``values()[k]``."""
        return self.categories if self.ordered else tuple(str(v) for v in range(int(self.minimum), int(self.maximum) + 1))

    def step_labels(self) -> tuple[str, ...]:
        """The steps the simplex splits the effect over, ``"1 -> 2"``, ..., in order (simplex entry ``k``, 1-based, is the
        share of the step from the value coded ``k - 1`` to the value coded ``k``)."""
        values = self.values()
        return tuple(f"{a} -> {b}" for a, b in zip(values[:-1], values[1:]))

    def notes(self, s: pd.Series) -> list[str]:
        """The fitted column ``s``'s warnings: whole numbers in ``minimum..maximum`` that no row takes (brms keeps them as
        values), or an ordered Categorical's declared categories that no row takes (brms drops them)."""
        if self.ordered:
            declared = [_scalar(self.term, c, where="declared category") for c in s.cat.categories]
            dropped = [c for c in declared if c not in self.categories]
            return [f"declared categories {dropped} of the monotonic predictor {self.column!r} do not occur in the fitted rows: they are "
                    f"not values of {self.term} (brms drops them too), and new rows taking them are refused"] if dropped else []
        unseen = np.setdiff1d(np.arange(self.D + 1), self.codes(s))
        shown = [str(int(self.minimum) + int(k)) for k in unseen[:10]] + (["..."] if unseen.size > 10 else [])
        return [f"values {shown} of the monotonic predictor {self.column!r} have no fitted rows: they are still values of "
                f"{self.term} (brms keeps them), and the data inform only the sum of the two steps next to each, which the prior "
                "on the simplex splits"] if unseen.size else []

    def codes(self, s: pd.Series, *, where: str = "column") -> np.ndarray:
        """brms's ``Xmo`` of ``s`` under this coding: an int64 array of codes ``0..D``. Refuses a value that is not one of
        the coding's (a non-whole number, a value outside ``minimum..maximum``, a label outside ``categories``), a missing
        value, and a boolean or complex column."""
        if not self.known:
            raise ValueError(f"the coding of {self.term!r} is known once the data are seen")
        label = f"{where} {self.column!r} of the monotonic term {self.term!r}"
        reject_complex(label, s)
        if pd.api.types.is_bool_dtype(s):
            raise FormulaError(f"{label} is boolean; a monotonic predictor holds whole numbers or ordered categories")
        if s.isna().any():
            raise FormulaError(f"{label} has missing values; drop or impute them explicitly")
        if self.ordered:
            position = {c: k for k, c in enumerate(self.categories)}
            labels = [_scalar(label, v) for v in s.astype(object).tolist()]
            unknown = sorted({l for l in labels if l not in position})
            if unknown:
                raise FormulaError(f"{label} has values {unknown} that are not among its ordered categories {list(self.categories)}; "
                                   "a monotonic predictor takes only the categories it was fitted with (brms refuses others too)")
            return np.array([position[l] for l in labels], dtype=np.int64)
        if not _is_numeric(s):
            raise FormulaError(f"{label} has dtype {s.dtype}; it was fitted as whole numbers {self.minimum}..{self.maximum}")
        v = s.to_numpy(dtype=float)
        bad = v[~np.isfinite(v) | (v != np.floor(v)) | (v < self.minimum) | (v > self.maximum)]
        if bad.size:
            raise FormulaError(f"{label} has the value {float(bad[0])!r}, which is not a whole number from {self.minimum} to {self.maximum} "
                               "(the fitted values; brms refuses such values on new rows too)")
        return (v - self.minimum).astype(np.int64)


_TWO_VALUES = ("with two values a monotonic effect has a single step and no simplex to estimate (brms's simplex[1] is the "
               "constant 1, and mo() is then the predictor coded 0/1 times its coefficient): write that 0/1 column as a numeric "
               "term instead (docs/monotonic.md, divergence D42)")


def monotonic_coding(column: str, s: pd.Series) -> Monotonic:
    """The coding of the fitted column ``s`` of ``mo(column)`` (brms's ``get_mo_values``): an ordered pandas Categorical by
    its declared categories that occur in the fitted rows (brms drops the unused levels of a factor), whole numbers (of any
    numeric dtype) from their smallest to their largest value, every integer in between included; anything else is refused
    as brms refuses it ("Monotonic predictors must be integers or ordered factors"), as is a predictor with fewer than three
    values (one step has no simplex to estimate) or one spanning more than ``COUNT_CAP`` steps."""
    term = f"mo({column})"
    label = f"column {column!r} of the monotonic term {term!r}"
    reject_complex(label, s)
    need = ("a monotonic predictor holds whole numbers or an ordered pandas Categorical (pd.Categorical(values, categories=[lowest, "
            "..., highest], ordered=True), brms's ordered factor)")
    if pd.api.types.is_bool_dtype(s):
        raise FormulaError(f"{label} is boolean; {need}")
    if s.isna().any():
        raise FormulaError(f"{label} has missing values; drop or impute them explicitly before fitting.")
    if isinstance(s.dtype, pd.CategoricalDtype):
        if not s.cat.ordered:
            raise FormulaError(f"{label} is an unordered pandas Categorical, whose category order means nothing; {need}")
        categories = tuple(_scalar(label, c, where="declared category") for c in s.cat.categories)
        if len(set(categories)) != len(categories):
            raise FormulaError(f"{label} has declared categories that collide after normalisation: {list(categories)}")
        if len({_kind(c) for c in s.cat.categories}) > 1:
            raise FormulaError(f"{label} mixes text labels and numeric codes in its declared categories; recode it explicitly")
        observed = set(_scalar(label, v) for v in s.astype(object).tolist())
        categories = tuple(c for c in categories if c in observed)       # brms codes the factor after dropping unused levels
        if len(categories) < 3:
            raise FormulaError(f"{label} has the categories {list(categories)} in the fitted rows; "
                               + (_TWO_VALUES if len(categories) == 2 else "a monotonic effect needs at least three"))
        return Monotonic(column, categories=categories)
    if not _is_numeric(s):
        raise FormulaError(f"{label} has dtype {s.dtype}; {need}. Text labels have no order: declare it with an ordered Categorical")
    v = s.to_numpy(dtype=float)
    bad = v[~np.isfinite(v) | (v != np.floor(v))]
    if bad.size:
        raise FormulaError(f"{label} has the value {float(bad[0])!r}; {need} (brms: 'Monotonic predictors must be integers or ordered factors')")
    lo, hi = int(v.min()), int(v.max())
    if hi - lo < 2:
        raise FormulaError(f"{label} takes the values {sorted({lo, hi})} in the fitted rows; "
                           + (_TWO_VALUES if hi > lo else "a monotonic effect needs at least three values"))
    if hi - lo > COUNT_CAP:
        raise FormulaError(f"{label} spans {lo} to {hi}, {hi - lo} steps, each with its own simplex entry; more than {COUNT_CAP} "
                           "steps is refused")
    return Monotonic(column, minimum=lo, maximum=hi)


@dataclass(frozen=True)
class GaussianProcess:
    """brms's Gaussian process term of one numeric column (C03, docs/gaussian-processes.md): ``gp(x)``, the exact GP, or
    ``gp(x, k = K, c = C)``, its Hilbert-space approximation with ``K`` basis functions on ``[-L, L]``, ``L = C`` times the
    largest distance between scaled inputs, which is 1 (brms's ``c`` defaults to 5/4); the squared-exponential kernel and
    brms's ``scale = TRUE``. It is a term of the linear predictor without a coefficient of class ``b``, held in
    ``ModelSpec.gp_terms`` rather than among the population-level terms; its parameters are brms's ``sdgp``, ``lscale`` and
    ``zgp`` (``autobayes.gaussian_process`` has the mathematics).

    Nothing but ``column``, ``k`` and ``c`` is known until the data are seen. Then ``inputs`` holds the distinct fitted
    values in the order they first appear (brms's grouping of equal inputs, ``gr = TRUE``: one latent value per distinct
    input, in brms's order, which is also the order of the exact GP's ``zgp`` and fixes its Cholesky factor), ``dmax`` the
    largest distance between them (brms's ``dmax``: the inputs are scaled by it, so that the largest distance is 1) and
    ``cmean`` the mean of the distinct scaled inputs (brms's ``cmeans``, at which the approximate GP's basis is centred).

    G09 (docs/gaussian-processes.md, "Several inputs, by, other kernels and scale = FALSE"): ``columns`` are all the inputs,
    ``column`` first (``gp(o2, b2)``: one process of the input rows, ``inputs`` then tuples, ``dmax`` their largest Euclidean
    distance and ``cmean`` a tuple, one mean per input); ``iso = False`` gives each input its own length-scale; ``cov`` is the
    kernel (``exp_quad``, ``matern32``, ``matern52``, ``exponential``); ``scale = False`` leaves the inputs unscaled (``dmax``
    is then 1, and brms's Stan data has none); ``by`` a numeric column the process is multiplied by, or a factor of the model
    with one process per level: ``parts`` then holds each level's process (``level`` set), coded on that level's rows with its
    own inputs and ``dmax``. ``key`` names the process (brms's coefficient ``gp<key>`` without its ``gp``: ``x``, ``o2b2``,
    ``ordw``, ``ordzp`` for level ``p`` of ``z``)."""

    column: str
    k: int | None = None
    c: float | None = None
    inputs: tuple = ()
    dmax: float | None = None
    cmean: float | tuple | None = None
    columns: tuple[str, ...] = ()              # G09: every input column, ``column`` first
    by: str | None = None                      # G09: brms's by = (a numeric column or a factor of the model)
    cov: str = "exp_quad"                      # G09: the kernel
    iso: bool = True                           # G09: one length-scale for every input (False: one each)
    scale: bool = True                         # G09: brms's scale =
    parts: tuple = ()                          # G09: a factor by's process per level, once the data are seen
    level: str | None = None                   # G09: the level of the factor by this process is one part of

    def __post_init__(self):
        columns = tuple(self.columns) or (self.column,)
        if columns[0] != self.column:
            raise ValueError(f"the first input of a Gaussian process is its column {self.column!r}, got {columns!r}")
        object.__setattr__(self, "columns", columns)
        if len(columns) == 1:
            object.__setattr__(self, "inputs", tuple(float(v) for v in self.inputs))
        else:                                                    # G09: one tuple per distinct input row
            object.__setattr__(self, "inputs", tuple(tuple(float(v) for v in row) for row in self.inputs))
            if isinstance(self.cmean, (list, tuple, np.ndarray)):
                object.__setattr__(self, "cmean", tuple(float(v) for v in self.cmean))
        object.__setattr__(self, "parts", tuple(self.parts))
        if (self.k is None) != (self.c is None):
            raise ValueError(f"a Gaussian process of {self.column!r} is exact (no k, no c) or approximate (k and c), got k = "
                             f"{self.k!r}, c = {self.c!r}")
        from autobayes.gaussian_process import KERNELS

        if self.cov not in KERNELS:
            raise ValueError(f"the kernel of a Gaussian process is one of {KERNELS}, got {self.cov!r}")

    @property
    def term(self) -> str:
        """The term as the canonical formula writes it: ``gp(x)``, or ``gp(x, k = 10, c = 1.25)`` with brms's default ``c``
        written out; G09: the other inputs, ``by``, ``cov``, ``iso = FALSE`` and ``scale = FALSE`` when they are not brms's
        defaults (``gp(o2, b2, iso = FALSE)``, ``gp(ord, by = z)``, ``gp(x, cov = "matern32")``)."""
        args = [", ".join(self.columns)] + ([f"by = {self.by}"] if self.by is not None else [])
        args += [f"k = {self.k}", f"c = {_number_text(self.c)}"] if self.k is not None else []
        args += ([f'cov = "{self.cov}"'] if self.cov != "exp_quad" else []) + ([] if self.iso else ["iso = FALSE"])
        args += [] if self.scale else ["scale = FALSE"]
        return f"gp({', '.join(args)})"

    @property
    def key(self) -> str:
        """G09: the name of the process (of this level's process, for a part of a factor by) in priors, values and PyMC names:
        its inputs, its by variable and its level written together, brms's coefficient name without ``gp`` (``x`` for
        ``gp(x)``, ``o2b2`` for ``gp(o2, b2)``, ``ordw`` for ``gp(ord, by = w)``, ``ordzp`` for level ``p`` of
        ``gp(ord, by = z)``)."""
        return "".join(self.columns) + (self.by or "") + (self.level or "")

    @property
    def plain(self) -> bool:
        """G09: whether this is C03's form, one input, no ``by``, the squared-exponential kernel and ``scale = TRUE`` (exact
        or approximate)."""
        return self.ndim == 1 and self.by is None and self.cov == "exp_quad" and self.scale

    @property
    def ndim(self) -> int:
        """G09: the number of inputs (brms's ``Dgp``)."""
        return len(self.columns)

    @property
    def is_by_factor(self) -> bool:
        """G09: whether this is one process per level of a factor ``by`` (known once the data are seen)."""
        return bool(self.parts)

    @property
    def by_numeric(self) -> bool:
        """G09: whether the process is multiplied by a numeric ``by`` column (known once the data are seen)."""
        return self.by is not None and not self.parts and self.level is None and self.known

    @property
    def subprocesses(self) -> tuple:
        """G09: the processes with parameters of their own: a factor by's per level (``parts``), otherwise this one."""
        return self.parts if self.parts else (self,)

    @property
    def lscale_keys(self) -> tuple[str, ...]:
        """G09: the keys of this process's length-scales: its ``key`` (one length-scale), or with ``iso = FALSE`` its key and
        each input's name (brms's coefficients ``gpo2b2o2``, ``gpo2b2b2``)."""
        return (self.key,) if self.iso else tuple(self.key + c for c in self.columns)

    @property
    def approximate(self) -> bool:
        """Whether this is the Hilbert-space approximation (``k`` given) rather than the exact GP."""
        return self.k is not None

    @property
    def known(self) -> bool:
        """Whether the inputs and their scaling have been read from the data."""
        return self.dmax is not None or bool(self.parts)

    def _need_data(self):
        if not self.known:
            raise ValueError(f"the inputs of {self.term!r} are known once the data are seen")

    @property
    def size(self) -> int:
        """The length of ``zgp``: the number of distinct inputs (exact) or of basis functions (approximate)."""
        if self.approximate:
            return int(self.k)
        self._need_data()
        return len(self.inputs)

    @property
    def L(self) -> float:
        """The approximate GP's boundary: ``c`` times the largest distance between scaled inputs, which is 1 (brms's ``Lgp``)."""
        if not self.approximate:
            raise ValueError(f"{self.term!r} is an exact Gaussian process; L belongs to the approximate one, gp(x, k = ...)")
        return float(self.c)

    @property
    def slambda(self) -> np.ndarray:
        """The approximate GP's frequencies ``sqrt(lambda_j) = pi j / (2 L)`` (brms's ``slambda``)."""
        from autobayes.gaussian_process import sqrt_eigenvalues

        return sqrt_eigenvalues(self.L, self.k)

    @property
    def scaled_inputs(self) -> np.ndarray:
        """The distinct inputs divided by ``dmax`` (brms's ``Xgp_prior``, and the exact GP's ``Xgp``), in order; G09: ``(N, D)``
        for several inputs, and the inputs themselves with ``scale = FALSE``."""
        self._need_data()
        return np.asarray(self.inputs, dtype=float) / self.dmax

    @property
    def cmeans(self) -> np.ndarray:
        """G09: ``cmean`` as brms's ``cmeans``, one entry per input."""
        self._need_data()
        return np.atleast_1d(np.asarray(self.cmean, dtype=float))

    def values(self, s, *, where: str = "column") -> np.ndarray:
        """The column ``s`` as the GP's inputs, a float array: refuses a non-numeric, boolean, complex, missing or infinite
        column; ``where`` names the frame in messages. G09: ``s`` may be a frame holding the inputs, which gives ``(n, D)``
        for several inputs."""
        if isinstance(s, pd.DataFrame):
            if self.ndim == 1:
                return self.values(s[self.column], where=where)
            return np.column_stack([self._column_values(s[c], c, where) for c in self.columns])
        return self._column_values(s, self.column, where)

    def _column_values(self, s: pd.Series, column: str, where: str) -> np.ndarray:
        label = f"{where} {column!r} of the Gaussian process {self.term!r}"
        reject_complex(label, s)
        if not _is_numeric(s):
            raise FormulaError(f"{label} has dtype {s.dtype}; the input of a Gaussian process is a numeric column")
        v = s.to_numpy(dtype=float)
        if not np.all(np.isfinite(v)):
            raise FormulaError(f"{label} has missing or non-finite values")
        return v

    def index(self, s, *, where: str = "column") -> np.ndarray:
        """Each row's 0-based position among the distinct fitted inputs (brms's ``Jgp`` less 1). A value that is not a
        fitted input is refused: the exact GP has no value there (brms draws one from the conditional normal; divergence
        D65). G09: ``s`` may be a frame holding the inputs (several inputs: each row's input row)."""
        self._need_data()
        v = self.values(s, where=where)
        if v.ndim == 2:                                          # G09: the input rows of several inputs
            position = {x: j for j, x in enumerate(self.inputs)}
            keys = [tuple(float(a) for a in row) for row in v]
            unknown = sorted({k for k in keys if k not in position})
            if unknown:
                shown = unknown[:5] + (["..."] if len(unknown) > 5 else [])
                raise FormulaError(
                    f"{where} {list(self.columns)} has the input rows {shown}, which are not inputs of the exact Gaussian process "
                    f"{self.term!r}{self._level_text()}: it has values at its {len(self.inputs)} fitted input rows only (brms draws "
                    "a value at a new input from the conditional normal, which is not offered here); predict at fitted inputs "
                    "(docs/gaussian-processes.md, divergence D65)")
            return np.array([position[k] for k in keys], dtype=np.int64)
        position = {x: j for j, x in enumerate(self.inputs)}
        unknown = sorted({float(x) for x in v if float(x) not in position})
        if unknown:
            shown = unknown[:5] + (["..."] if len(unknown) > 5 else [])
            raise FormulaError(
                f"{where} {self.column!r} has the values {shown}, which are not inputs of the exact Gaussian process "
                f"{self.term!r}{self._level_text()}: it has values at its {len(self.inputs)} fitted inputs only (brms draws a value "
                "at a new input from the conditional normal, which is not offered here); predict at fitted inputs, or fit the "
                f"approximate GP gp({self.column}, k = ...), whose basis is evaluated at any input inside its boundary "
                "(docs/gaussian-processes.md, divergence D65)")
        return np.array([position[float(x)] for x in v], dtype=np.int64)

    def _level_text(self) -> str:
        return "" if self.level is None else f" at level {self.level!r} of {self.by!r}"

    def centred(self, values) -> np.ndarray:
        """Inputs as the approximate GP's basis reads them: divided by ``dmax`` and less ``cmean``."""
        self._need_data()
        return np.asarray(values, dtype=float) / self.dmax - self.cmean

    def basis(self, s, *, where: str = "column") -> np.ndarray:
        """``(rows, k)``: the approximate GP's basis functions at the rows of ``s`` (brms's ``Xgp`` at those inputs). An input
        outside ``(-L, L)`` is refused: the Hilbert-space approximation holds inside its boundary only (divergence D66)."""
        from autobayes.gaussian_process import basis

        if isinstance(s, pd.DataFrame):                          # G09: the frame of the input (one input here)
            s = s[self.column]
        x = self.centred(self.values(s, where=where))
        outside = np.flatnonzero(np.abs(x) >= self.L)
        if outside.size:
            i = int(outside[0])
            raise FormulaError(
                f"{where} {self.column!r} has the value {float(s.iloc[i])!r} (row {i}), outside the boundary of the approximate "
                f"Gaussian process {self.term!r}: its basis lives on [-L, L] = [-{_number_text(self.L)}, {_number_text(self.L)}] "
                f"of the scaled, centred input ({self.column} / {self.dmax!r} - {self.cmean!r}), that is {self.column} in "
                f"({(self.cmean - self.L) * self.dmax!r}, {(self.cmean + self.L) * self.dmax!r}); beyond it the basis repeats "
                "itself and approximates nothing (brms evaluates it anyway; divergence D66): refit with a larger c")
        return basis(x, self.L, self.k)

    def level_rows(self, frame: pd.DataFrame, *, where: str = "column") -> dict[str, np.ndarray]:
        """G09: a factor by's rows of ``frame`` per level (0-based positions, by level in ``parts`` order). A level the fit did
        not see is refused, naming it: it has no process."""
        labels, _ = categorical_labels(f"{where} {self.by!r} (the by factor of {self.term!r})", frame[self.by])
        levels = [p.level for p in self.parts]
        unknown = sorted(set(labels.tolist()) - set(levels))
        if unknown:
            raise FormulaError(f"{where} {self.by!r} has the levels {unknown}, which the fit did not see; {self.term!r} has a "
                               f"process for each of its fitted levels {levels} only (docs/gaussian-processes.md)")
        return {lv: np.flatnonzero(labels == lv) for lv in levels}

    def multiplier(self, frame: pd.DataFrame, *, where: str = "column") -> np.ndarray:
        """G09: the numeric by column of ``frame``, which multiplies the process row by row (brms's ``Cgp``): numeric (not
        boolean) and finite, or refused."""
        s = frame[self.by]
        label = f"{where} {self.by!r} (the by variable of the Gaussian process {self.term!r})"
        reject_complex(label, s)
        if not _is_numeric(s):
            raise FormulaError(f"{label} has dtype {s.dtype}; a by variable is a numeric column or a categorical predictor of the "
                               f"formula ({self.by} + {self.term}, one process per level; docs/gaussian-processes.md)")
        v = s.to_numpy(dtype=float)
        if not np.all(np.isfinite(v)):
            raise FormulaError(f"{label} has missing or non-finite values")
        return v


def _code_gp_rows(gp: GaussianProcess, frame: pd.DataFrame, where: str = "") -> GaussianProcess:
    """G09: ``gp`` with its inputs, ``dmax`` and ``cmean`` read from the rows of ``frame`` (all inputs; one process)."""
    if gp.ndim == 1:                                             # C03's one input, as it was coded
        v = gp.values(frame[gp.column])
        inputs = tuple(dict.fromkeys(float(x) for x in v))       # first appearance; 0.0 == -0.0 is one key
        if len(inputs) < 2:
            raise FormulaError(f"column {gp.column!r} of the Gaussian process {gp.term!r}{where} takes the single value "
                               f"{inputs[0]!r} in the fitted rows; a Gaussian process needs at least two distinct inputs (brms "
                               "scales the inputs by the largest distance between them, which is zero here)")
        dmax = (max(inputs) - min(inputs)) if gp.scale else 1.0
        scaled = np.asarray(inputs) / dmax
        return replace(gp, inputs=inputs, dmax=float(dmax), cmean=math.fsum(scaled.tolist()) / len(inputs))
    from autobayes.gaussian_process import largest_distance

    v = gp.values(frame)
    inputs = tuple(dict.fromkeys(tuple(float(a) for a in row) for row in v))
    if len(inputs) < 2:
        raise FormulaError(f"the columns {list(gp.columns)} of the Gaussian process {gp.term!r}{where} take the single input "
                           f"row {inputs[0]!r} in the fitted rows; a Gaussian process needs at least two distinct inputs")
    dmax = largest_distance(np.asarray(inputs)) if gp.scale else 1.0
    scaled = np.asarray(inputs) / dmax
    return replace(gp, inputs=inputs, dmax=float(dmax),
                   cmean=tuple(math.fsum(scaled[:, d].tolist()) / len(inputs) for d in range(gp.ndim)))


def gaussian_process_coding(gp: GaussianProcess, s, categoricals=()) -> GaussianProcess:
    """``gp`` with its inputs read from the fitted column ``s``: the distinct values in the order they first appear (equal
    values, ``0.0`` and ``-0.0`` included, are one input, as R's ``unique`` takes them), ``dmax`` the largest distance between
    them and ``cmean`` the mean of the distinct scaled inputs. Refused: a column that is not numeric or has missing or
    infinite values, fewer than two distinct values (brms divides by their largest distance, which is then zero), and an
    approximate GP whose ``c`` leaves a fitted input outside its boundary (with ``c >= 1`` none is: the centred, scaled
    inputs lie strictly inside ``(-1, 1)``).

    G09: ``s`` may be the fitted frame (several inputs, ``by``) and ``categoricals`` the model's coded categorical
    predictors. A ``by`` that is one of them is a factor: one process per level, each coded on its level's rows (its own
    inputs and ``dmax``, as brms scales each level's; a level with one distinct input is refused, as brms refuses to scale
    it). A logical or ordered factor ``by`` is refused (divergence D196). Any other ``by`` must be numeric (it multiplies the
    process)."""
    frame = s if isinstance(s, pd.DataFrame) else pd.DataFrame({gp.column: s})
    if gp.by is not None:
        cat = next((c for c in categoricals if c.name == gp.by), None)
        if cat is not None:                                      # G09: one process per level of a factor of the model
            if cat.is_poly or cat.from_dtype == "bool":
                what = "an ordered factor (polynomial contrasts)" if cat.is_poly else "a logical column"
                raise FormulaError(f"{gp.term!r}: by = {gp.by} is {what}; a factor by is verified for an unordered factor only "
                                   "(docs/gaussian-processes.md, divergence D196)")
            labels, _ = categorical_labels(f"by factor {gp.by!r} of {gp.term!r}", frame[gp.by])
            parts = tuple(_code_gp_rows(replace(gp, level=lv), frame.iloc[np.flatnonzero(labels == lv)],
                                        f" at level {lv!r} of {gp.by!r}") for lv in cat.levels)
            return replace(gp, parts=parts)
        gp.multiplier(frame)                                     # G09: a numeric by, which multiplies the process
    coded = _code_gp_rows(gp, frame)
    if gp.approximate:
        centred = coded.centred(coded.inputs)
        if np.max(np.abs(centred)) >= coded.L:
            raise FormulaError(
                f"{gp.term!r}: c = {_number_text(gp.c)} puts fitted inputs outside the approximate Gaussian process's boundary "
                f"[-L, L] = [-{_number_text(coded.L)}, {_number_text(coded.L)}] of the scaled, centred input (the largest is "
                f"{float(np.max(np.abs(centred)))!r}), where the approximation does not hold (brms fits it anyway; divergence D66); "
                "use c >= 1 (brms's default is 5/4)")
    return coded


_GP_ARGUMENTS = "by, k, cov, iso, gr, cmc, scale and c"
_TRUE, _FALSE = ("TRUE", "T"), ("FALSE", "F")
_GP_HINT = "(docs/gaussian-processes.md, divergence D196)"


def _parse_gp(piece: str, inner: str, response: str, trials: str | None) -> GaussianProcess:
    """The ``GaussianProcess`` of ``gp(<inner>)`` (C03): one column, then brms's named arguments. Accepted: ``k`` (a positive
    whole number: the approximate GP), ``c`` (a positive number or a ratio of two, ``5/4``; with ``k`` only, brms's default
    5/4), and the defaults written out, ``cov = "exp_quad"``, ``gr = TRUE``, ``scale = TRUE``. Refused, naming the construct
    (divergence D64): an expression, ``gr = FALSE``, ``c`` without ``k``, the response or the trials column.

    G09: several columns (one process of their input rows; ``iso = FALSE`` one length-scale each), ``by = <column>``
    (``cmc = TRUE`` with it, brms's default), ``cov = "matern32"``, ``"matern52"``, ``"exponential"`` and ``scale = FALSE``.
    Each is verified on its own by a frozen brms case, and an approximate GP with each kernel; any other combination of them
    is refused, naming it (divergence D196), and so is ``iso = FALSE`` with a kernel other than the squared exponential, which
    brms computes as two different kernels in its exact and approximate forms (divergence D195), and ``cmc = FALSE``."""
    hint = "(docs/gaussian-processes.md, divergence D64)"
    args = [a.strip() for a in _split_top_level(inner, ",")] if inner.strip() else []
    if not args or not args[0] or re.fullmatch(rf"{_IDENT}\s*=.*", args[0], re.S):
        raise FormulaError(f"{piece!r}: gp() takes the column of its input first, gp(x)")
    columns: list[str] = []
    named: dict[str, str] = {}
    for arg in args:
        km = re.fullmatch(rf"({_IDENT})\s*=\s*(.+)", arg, re.S)
        if km is None:                                          # G09: an input column (gp(o2, b2): several)
            if not re.fullmatch(_IDENT, arg):
                raise FormulaError(f"{piece!r}: gp() takes a column name here, not an expression ({arg!r}; brms evaluates one): "
                                   f"compute the column in the data frame and write gp(<column>) {hint}")
            if arg in columns:
                raise FormulaError(f"{piece!r}: the column {arg!r} is given twice as an input of one Gaussian process")
            columns.append(arg)
            continue
        name, value = km.group(1), km.group(2).strip()
        if name in named:
            raise FormulaError(f"{piece!r}: gp()'s argument {name!r} is given twice")
        named[name] = value
    column = columns[0]
    k = c = by = None
    cov, iso, scale = "exp_quad", True, True
    for name, value in named.items():
        if name == "k":
            if value == "NA":
                raise FormulaError(f"{piece!r}: k = NA is brms's exact Gaussian process: drop k, gp({column})")
            if not re.fullmatch(r"\d+", value) or int(value) < 1:
                raise FormulaError(f"{piece!r}: k is the number of basis functions of the approximate Gaussian process, a positive "
                                   f"whole number, got {value!r}")
            k = int(value)
        elif name == "c":
            m = re.fullmatch(rf"({_NUMBER})(?:\s*/\s*({_NUMBER}))?", value)
            c = None if m is None else float(m.group(1)) / (float(m.group(2)) if m.group(2) is not None else 1.0)
            if c is None or not math.isfinite(c) or c <= 0:
                raise FormulaError(f"{piece!r}: c is the approximate Gaussian process's boundary factor, a positive number such "
                                   f"as 1.25 or 5/4, got {value!r}")
        elif name == "cov":
            from autobayes.gaussian_process import KERNELS

            kernel = value.strip("'\"")
            if value[:1] not in "'\"" or value[-1:] != value[:1] or kernel not in KERNELS:
                raise FormulaError(f"{piece!r}: cov = {value} is not offered here; cov is one of brms's kernels "
                                   f"{', '.join(repr(x) for x in KERNELS)}, quoted (docs/gaussian-processes.md)")
            cov = kernel
        elif name == "gr":
            if value in _FALSE:
                raise FormulaError(f"{piece!r}: gr = FALSE gives every row its own latent value even where inputs repeat; here rows "
                                   f"with equal inputs share one, brms's default gr = TRUE, which is the same model {hint}")
            if value not in _TRUE:
                raise FormulaError(f"{piece!r}: gr takes TRUE or FALSE, got {value!r}")
        elif name in ("scale", "iso"):
            if value not in _TRUE + _FALSE:
                raise FormulaError(f"{piece!r}: {name} takes TRUE or FALSE, got {value!r}")
            if name == "scale":
                scale = value in _TRUE
            else:
                iso = value in _TRUE
        elif name == "by":
            if not re.fullmatch(_IDENT, value):
                raise FormulaError(f"{piece!r}: by takes a column name here, not an expression ({value!r}) {_GP_HINT}")
            by = value
        elif name == "cmc":
            if value not in _TRUE + _FALSE:
                raise FormulaError(f"{piece!r}: cmc takes TRUE or FALSE, got {value!r}")
            if value in _FALSE:
                raise FormulaError(f"{piece!r}: cmc = FALSE (contrast Gaussian processes of a factor by: one for the reference "
                                   f"level and one difference per other level) is not supported; cmc = TRUE, one process per "
                                   f"level, is brms's default {_GP_HINT}")
        else:
            raise FormulaError(f"{piece!r}: gp() has no argument {name!r}; brms's gp() takes {_GP_ARGUMENTS}")
    if "iso" in named and len(columns) == 1:
        raise FormulaError(f"{piece!r}: gp()'s iso decides whether several covariates share one length-scale, and with one "
                           f"covariate brms ignores it: drop it {hint}")
    if "cmc" in named and by is None:
        raise FormulaError(f"{piece!r}: gp()'s cmc only matters with a factor by =: drop it {hint}")
    if c is not None and k is None:
        raise FormulaError(f"{piece!r}: c is the boundary factor of the approximate Gaussian process, which k = <number of basis "
                           f"functions> asks for; give k as well, or drop c for the exact Gaussian process (brms ignores c there)")
    for col in (*columns, *([by] if by is not None else [])):
        if col == response:
            raise FormulaError(f"{piece!r}: the response {response!r} cannot be the input of a Gaussian process"
                               if col != by else f"{piece!r}: the response {response!r} cannot be the by variable of a Gaussian process")
        if trials is not None and col == trials:
            raise FormulaError(f"{piece!r}: the trials column {trials!r} cannot be the input of a Gaussian process"
                               if col != by else f"{piece!r}: the trials column {trials!r} cannot be the by variable of a Gaussian process")
    if by is not None and by in columns:
        raise FormulaError(f"{piece!r}: {by!r} is an input of the Gaussian process and its by variable; one column cannot be both")
    if not iso and cov != "exp_quad":                            # G09: brms's two kernels (upstream), D195
        raise FormulaError(
            f"{piece!r}: iso = FALSE with cov = \"{cov}\" is not supported: brms's exact Gaussian process then multiplies one "
            f"one-dimensional {cov} kernel per input, while its approximate one uses the spectral density of the {cov} kernel of "
            "the scaled Euclidean distance (automatic relevance determination), two different kernels; with the squared-"
            "exponential kernel both are the same, gp(..., iso = FALSE) (docs/gaussian-processes.md, divergence D195)")
    options = ([f"several inputs ({', '.join(columns)})"] if len(columns) > 1 else []) + ([f"by = {by}"] if by is not None else [])
    options += (["the approximate form (k)"] if k is not None else []) + ([f'cov = "{cov}"'] if cov != "exp_quad" else [])
    options += [] if scale else ["scale = FALSE"]
    if len(options) > 1 and not (len(options) == 2 and k is not None and cov != "exp_quad"):
        raise FormulaError(
            f"{piece!r}: gp() with {' and '.join(options)} is not supported: each is verified against brms on its own (and the "
            "approximate form with each kernel), this combination by no frozen case; fit them in separate models, or write "
            f"one of them {_GP_HINT}")
    return GaussianProcess(column, k=k, c=(1.25 if c is None else c) if k is not None else None, columns=tuple(columns), by=by,
                           cov=cov, iso=iso, scale=scale)


@dataclass(frozen=True)
class Transform:
    """An in-formula transform of one numeric column (A05, docs/transforms.md): ``fn`` is ``"log"``, ``"exp"``,
    ``"sqrt"`` (``log(col)``), or the operator of an ``I()`` expression, ``"^"`` with an integer ``constant``
    (``I(col^2)``), ``"*"``, ``"+"`` or ``"-"`` with a numeric ``constant`` (``I(col * 2)``, ``I(col + 1)``,
    ``I(col - 1)``; ``constant_first`` for ``I(2 * col)`` and ``I(1 + col)``). The constant is kept as written, so
    the term is spelled as the user spelled it, up to whitespace."""

    fn: str
    column: str
    constant: str | None = None
    constant_first: bool = False

    @property
    def term(self) -> str:
        """The term as the canonical formula writes it: ``log(xpos)``, ``I(x^2)``, ``I(x * 2)``, ``I(2 * x)``."""
        return self.expression(self.column) if self.fn in ("log", "exp", "sqrt") else f"I({self.expression(self.column)})"

    def expression(self, value: str) -> str:
        """The transform written for a value: ``log(xpos_i)``, ``xpos_i^2``, ``2 * x_i``, ``x_i + 1``."""
        if self.fn in ("log", "exp", "sqrt"):
            return f"{self.fn}({value})"
        if self.fn == "^":
            return f"{value}^{self.constant}"
        return f"{self.constant} {self.fn} {value}" if self.constant_first else f"{value} {self.fn} {self.constant}"

    @property
    def columns(self) -> tuple[str, ...]:
        """The data columns the transform reads: its one column (G04's ``expressions.Expression`` may read several)."""
        return (self.column,)

    @property
    def brms_name(self) -> str:
        """brms's label for the coefficient: its ``rename()`` of the term, which drops spaces and parentheses and
        writes ``^`` as ``E``, ``*`` as ``MU``, ``+`` as ``P`` and ``-`` as ``M`` (``logxpos``, ``IxE2``, ``IxMU2``, ``IxP1``)."""
        out = self.term
        for old, new in ((" ", ""), ("(", ""), (")", ""), ("^", "E"), ("*", "MU"), ("+", "P"), ("-", "M")):
            out = out.replace(old, new)
        return out

    def values(self, df: pd.DataFrame, *, where: str = "column") -> np.ndarray:
        """The design column on ``df``: the transform of the raw column as a float array. Refuses a missing,
        non-numeric or missing-valued column, non-positive values under ``log`` and ``sqrt``, and a non-finite
        result; ``where`` names the frame in messages."""
        if self.column not in df.columns:
            raise FormulaError(f"{where} {self.column!r} of the term {self.term!r} is not in the data")
        s = df[self.column]
        reject_complex(f"{where} {self.column!r}", s)
        if not _is_numeric(s):
            raise FormulaError(f"{where} {self.column!r} has dtype {s.dtype}; the term {self.term!r} needs a numeric column")
        v = s.to_numpy(dtype=float)
        if not np.all(np.isfinite(v)):
            raise FormulaError(f"{where} {self.column!r} of the term {self.term!r} has missing or non-finite values")
        if self.fn in ("log", "sqrt") and np.any(v <= 0):
            i = int(np.flatnonzero(v <= 0)[0])
            raise FormulaError(f"{where} {self.column!r} must be positive for the term {self.term!r}; row {i} has {float(v[i])!r}")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            if self.fn in ("log", "exp", "sqrt"):
                out = {"log": np.log, "exp": np.exp, "sqrt": np.sqrt}[self.fn](v)
            elif self.fn == "^":
                out = v ** float(int(self.constant))
            else:
                k = float(self.constant)
                out = v * k if self.fn == "*" else v + k if self.fn == "+" else v - k
        if not np.all(np.isfinite(out)):
            i = int(np.flatnonzero(~np.isfinite(out))[0])
            raise FormulaError(f"the term {self.term!r} is not finite at row {i} ({self.column} = {float(v[i])!r})")
        return out


def parse_transform(text: str) -> Transform | None:
    """The ``Transform`` a piece of formula spells, or None when it is not one of the supported forms."""
    text = text.strip()
    if m := _TRANSFORM_FN_RE.match(text):
        return Transform(m.group(1), m.group(2))
    if m := _TRANSFORM_POW_RE.match(text):
        return Transform("^", m.group(1), m.group(2))
    if m := _TRANSFORM_OP_RE.match(text):
        return Transform(m.group(2), m.group(1), m.group(3))
    if m := _TRANSFORM_OP_FIRST_RE.match(text):
        return Transform(m.group(2), m.group(3), m.group(1), constant_first=True)
    return None


def expression_term(piece: str) -> "Transform | expressions.Expression":
    """G04 (docs/expressions.md): the in-formula transform a piece spells beyond A05's forms, unfitted, under its canonical
    spelling (``I(x*w)`` is ``I(x * w)``); one whose canonical spelling is an A05 form (``I(x**2)``) is that ``Transform``.
    Anything outside the grammar is refused, naming it."""
    try:
        canonical = expressions.read_term(piece)[1]
    except expressions.ExpressionError as e:
        raise FormulaError(f"{piece!r}: {e}; {SUPPORTED_TRANSFORMS}") from None
    return parse_transform(canonical) or expressions.Expression(canonical)


def is_expression_term(text: str) -> bool:
    """Whether ``text`` is a G04 in-formula transform (``expression_term`` would accept it)."""
    try:
        expressions.read_term(text)
    except expressions.ExpressionError:
        return False
    return True


OFFSET_EXPRESSIONS = ("offset() takes an expression of numeric columns and numbers with + - * / ^, unary minus and log(), exp(), "
                      "sqrt(), abs() and I() here, and several offset() terms are summed (docs/expressions.md, divergence D10)")


def offset_expression(inner: str, piece: str) -> str:
    """G04: the canonical spelling of the expression inside ``offset()`` (``2*off`` is ``2 * off``), which must read a column and
    hold no comparison and no ``scale()``, ``poly()`` or ``factor()``; refused otherwise, naming what is outside the grammar."""
    try:
        e = expressions.parse(inner)
    except expressions.ExpressionError as err:
        raise FormulaError(f"{piece!r}: {err}; {OFFSET_EXPRESSIONS}") from None
    bad = next((n for n in expressions.walk(e) if n[0] == "cmp" or (n[0] == "call" and n[1] in expressions.FITTED)), None)
    if bad is not None:
        what = "a comparison" if bad[0] == "cmp" else f"{bad[1]}()"
        raise FormulaError(f"{piece!r}: {what} inside offset() is not supported; {OFFSET_EXPRESSIONS}")
    if not expressions.columns_of(e):
        raise FormulaError(f"{piece!r}: the offset reads no column (a constant added to every row is the intercept's)")
    return expressions.deparse(e)


@dataclass(frozen=True)
class PopTerm:
    """One population-level term as written in the formula: ``x`` (``"numeric"``), ``z`` (``"categorical"``,
    declared with its reference level), a two-way ``"interaction"``: ``x:z`` (numeric by categorical), ``x:w``
    (numeric by numeric) or ``z:h`` (categorical by categorical; A04, docs/interactions.md), or an in-formula
    ``"transform"`` of one numeric column, ``log(xpos)``, ``I(x^2)`` (A05, docs/transforms.md), whose single column
    is the evaluated transform and whose ``transform`` says how to evaluate it, or brms's ``"monotonic"`` effect
    ``mo(col)`` of an ordinal predictor (B03, docs/monotonic.md), which has no design column (``columns`` is empty): its
    coefficient (brms's ``bsp``) and simplex act through its own block, ``ModelSpec.monotonic(col)`` its coding. brms's
    ``"measurement_error"`` term ``me(x, sdx)`` and ``"missing"`` term ``mi(col)`` (C06, docs/missing-and-measurement-error.md)
    are special terms like it: a coefficient (brms's ``bsp``) and no design column; the first multiplies the latent values of
    a predictor observed with known noise, the second a column whose missing values are parameters of the model. F08's
    ``"contrast"`` term is one polynomial contrast of an ordered factor (docs/ordered-factors.md): ``fo.L``, ``fo.Q``, ... of the
    ordered factor ``fo`` (``factor``, the column), brms's ``b_fo.L``: one design column, the contrast's value at each row's level
    (``Categorical.contrast_columns``); before the data are seen, ``ordered(z)`` is one placeholder term of this kind.

    ``columns`` are the design-column labels the term expands to, Bambi/formulae's own, in design order:
    ``x``; ``z[l]`` per coefficient level ``l``; ``x:z[l]``; ``x:w``; ``z[l]:h[m]`` per cell, the first operand's
    level changing slowest. ``levels`` are the coefficient levels of a vector term (a categorical term's
    coefficient levels; an interaction's non-reference levels of its categorical side, or its cells ``"l, m"``
    labelled as Bambi labels them), empty for a scalar term. A categorical term's levels are known once the data
    are seen; until then it has no levels and its single column is its own name, a placeholder, as
    ``ModelSpec.columns`` always listed it. ``categorical`` names the operands that are declared categorical
    (``()``, ``("z",)``, ``("z", "h")``), which is what makes a term a vector term before its levels are known;
    when it is not given it is read from the kind, with the last operand of an interaction taken as the
    categorical side (the ``x:z`` form). The coefficients of the term are brms's ``b`` entries for its columns.
    """

    name: str
    kind: str
    columns: tuple[str, ...]
    levels: tuple[str, ...] = ()
    categorical: tuple[str, ...] | None = None
    factor: str | None = None          # F08: the ordered factor column a "contrast" term codes
    basis: str | None = None           # G04: the transform term as written whose design column this is (expressions.Expression)
    fitted: tuple = ()                 # G04: that term's fitted parameters, once the data are seen
    product: "Product | None" = None   # G03: a "product" term's interaction and cell (term_algebra.Product, docs/term-algebra.md)
    special: "SpecialProduct | None" = None   # G10: a "special_product" term (special_terms.SpecialProduct, docs/special-term-ext.md)

    def __post_init__(self):
        if self.kind not in POP_TERM_KINDS:
            raise ValueError(f"PopTerm kind must be one of {list(POP_TERM_KINDS)}, got {self.kind!r}")
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "levels", tuple(self.levels))
        object.__setattr__(self, "fitted", tuple(self.fitted))
        if self.basis is not None:                                # G04: a column of an in-formula expression (docs/expressions.md)
            try:
                canonical = expressions.read_term(self.basis)[1]
            except expressions.ExpressionError:
                canonical = None
            if self.kind != "transform" or canonical != self.basis or not self.name.startswith(self.basis) or self.columns != (self.name,):
                raise ValueError(f"PopTerm: {self.name!r} is not a design column of the in-formula transform {self.basis!r}")
        elif self.kind == "transform" and parse_transform(self.name) is None:
            raise ValueError(f"PopTerm: {self.name!r} is not a supported in-formula transform")
        if self.kind == "monotonic" and (monotonic_column(self.name) is None or self.columns or self.levels):
            raise ValueError(f"PopTerm: a monotonic term is spelled 'mo(col)' and has no design column or level, got {self.name!r}")
        if self.kind == "measurement_error" and (measurement_error_columns(self.name) is None or self.columns or self.levels):
            raise ValueError(f"PopTerm: a measurement-error term is spelled 'me(x, sdx)' and has no design column or level, got {self.name!r}")
        if self.kind == "missing" and (missing_column(self.name) is None or self.columns or self.levels):
            raise ValueError(f"PopTerm: a missing-value term is spelled 'mi(col)' and has no design column or level, got {self.name!r}")
        if self.kind == "category_specific" and (category_specific_column(self.name) is None or self.columns or self.levels):
            raise ValueError(f"PopTerm: a category-specific term is spelled 'cs(col)' and has no design column or level, got {self.name!r}")
        if (self.kind == "contrast") != (self.factor is not None) or (self.kind == "contrast" and (self.columns != (self.name,) or self.levels)):
            raise ValueError(f"PopTerm: a contrast term (an ordered factor's polynomial contrast) has its factor column and one design "
                             f"column of its own name, got {self.name!r}")
        if isinstance(self.product, Mapping):                    # G03: rebuilt from a mapping (dataclasses.asdict output)
            from autobayes.term_algebra import Product
            object.__setattr__(self, "product", Product(**self.product))
        if (self.kind == "product") != (self.product is not None) or (self.kind == "product" and (
                self.columns != (self.name,) or self.levels or self.name != self.product.column)):
            raise ValueError(f"PopTerm: a product term (one design column of an interaction coded by R's rule) has its Product and one "
                             f"design column of the product's name, got {self.name!r}")
        if isinstance(self.special, Mapping):                    # G10: rebuilt from a mapping (dataclasses.asdict output)
            from autobayes.special_terms import SpecialProduct
            object.__setattr__(self, "special", SpecialProduct(**self.special))
        if (self.kind == "special_product") != (self.special is not None) or (self.kind == "special_product" and (
                self.columns or self.levels or self.name != self.special.name)):
            raise ValueError(f"PopTerm: a special product has its SpecialProduct, its name and no design column, got {self.name!r}")
        if self.categorical is None:
            default = {"numeric": (), "categorical": (self.name,), "interaction": (self.operands[-1],), "transform": (), "monotonic": (),
                       "measurement_error": (), "missing": (), "category_specific": (), "contrast": (), "product": (),
                       "special_product": ()}
            object.__setattr__(self, "categorical", default[self.kind])
        else:
            object.__setattr__(self, "categorical", tuple(self.categorical))
        if any(c not in self.operands for c in self.categorical):
            raise ValueError(f"PopTerm {self.name!r}: categorical operands {list(self.categorical)} are not among its operands {list(self.operands)}")

    @property
    def operands(self) -> tuple[str, ...]:
        """The data columns the term is built from: ``(x,)``, ``(z,)``, ``(x, z)`` (numeric first), ``(x, w)`` or
        ``(z, h)`` (main-effect order), ``(xpos,)`` for the transform ``log(xpos)``, ``(ord,)`` for ``mo(ord)``, ``(x, sdx)``
        for ``me(x, sdx)`` and ``(col,)`` for ``mi(col)`` (C06)."""
        if self.kind == "transform":
            return self.transform.columns
        if self.kind == "monotonic":
            return (monotonic_column(self.name),)
        if self.kind == "measurement_error":
            return measurement_error_columns(self.name)
        if self.kind == "missing":
            return (missing_column(self.name),)
        if self.kind == "category_specific":                      # D04: cs(col)
            return (category_specific_column(self.name),)
        if self.kind == "contrast":                               # F08: a polynomial contrast of an ordered factor
            return (self.factor,)
        if self.kind == "product":                                # G03: the interaction's variables, in R's order
            return self.product.operands
        if self.kind == "special_product":                        # G10: every column the special term reads
            return self.special.operands
        return tuple(self.name.split(":"))

    @property
    def is_monotonic(self) -> bool:
        """A monotonic term ``mo(col)`` (B03): no design column; its own coefficient and simplex, built by this library (Bambi
        never sees it)."""
        return self.kind == "monotonic"

    @property
    def is_special(self) -> bool:
        """One of brms's special terms (its ``bsp`` coefficients): ``mo(col)`` (B03), ``me(x, sdx)`` or ``mi(col)`` (C06); or a
        category-specific effect ``cs(col)`` (D04, brms's ``bcs``, one coefficient per threshold): a coefficient and no design
        column, built by this library (Bambi never sees it)."""
        return self.kind in SPECIAL_KINDS

    @property
    def transform(self) -> "Transform | expressions.Expression":
        """How a ``"transform"`` term is evaluated: ``parse_transform`` of its name (A05), or for a column of G04's in-formula
        expressions the ``expressions.Expression`` of its term, fitted parameters and column; ``ValueError`` for other kinds."""
        if self.basis is not None:
            return expressions.Expression(self.basis, self.fitted, self.name[len(self.basis):] or None)
        tr = parse_transform(self.name) if self.kind == "transform" else None
        if tr is None:
            raise ValueError(f"{self.name!r} is not a transform term")
        return tr

    @property
    def bambi_name(self) -> str:
        """The term as handed to Bambi: a transform's evaluated column is named as written and quoted in backticks
        (the fitted frame carries it under that name), so Bambi's term and PyMC's variable carry the term's own
        name, and so is a polynomial contrast's (F08: ``fo.L``, ``ordered(z).Q``); every other term is itself."""
        return f"`{self.name}`" if self.kind in ("transform", "contrast", "product") else self.name

    @property
    def is_vector(self) -> bool:
        """A term with one coefficient per level (a categorical term, or an interaction with a categorical
        operand), as opposed to one coefficient (a numeric term or a numeric-by-numeric interaction)."""
        return bool(self.categorical)


@dataclass(frozen=True)
class GroupTerm:
    """One group-level term ``(coefs | factor)``, brms's group ``m``: ``factor`` is the grouping column, or the
    derived factor ``g:h`` built from two columns (``operands``; its labels are the observed combinations joined
    with ``_`` and it lives in the fitted frame, and is handed to Bambi, under ``column`` = ``g_h``),
    ``coefs`` the population-level coefficients that vary by its level (brms ``M_m`` of them; ``("Intercept",)``
    for ``(1 | g)``, ``("Intercept", "x")`` for ``(1 + x || g)`` and ``(1 + x | g)``), ``correlated`` whether they
    share a correlation matrix (``|``, brms's default: an LKJ prior on the correlation of the coefficients, A02,
    docs/correlated-slopes.md) or are independent (``||``); moot for a single coefficient, so ``(1 || g)`` parses to
    the same term as ``(1 | g)`` and ``has_correlation`` is what says a correlation matrix exists. The level labels
    are not part of the term: they are known once the data are seen (``ModelSpec.levels_by_group``,
    ``GroupBlock.levels``). Its parameters are brms's ``sd_m`` (one per coefficient), ``z_m`` (the
    standardised effects by coefficient and level), ``r_m_c`` (the effects of coefficient ``c``) and, when
    correlated, ``L_m`` (the Cholesky factor of the correlation matrix).
    """

    factor: str
    coefs: tuple[str, ...] = ("Intercept",)
    correlated: bool = True
    # D08 (docs/multi-membership-and-by.md): brms's multi-membership grouping (1 | mm(g, g2, weights = cbind(w1, w2))): the
    # member columns, in order, and their weight columns (empty: equal weights); the factor is then brms's group name "mmgg2"
    members: tuple[str, ...] = ()
    weights: tuple[str, ...] = ()
    # D08: brms's (1 | gr(g, by = gby)): one SD per level of the column ``by``, in which the levels of g are nested
    by: str | None = None
    # D08: brms's correlation ID of (1 + x |p| g), shared with a distributional formula's (1 |p| g): one correlation matrix
    id: str | None = None
    # G05a (docs/group-term-syntax.md): a factor written in several terms, (1 | g) + (0 + x | g), is one term of uncorrelated
    # coefficients here; blocks are the coefficients of each term as written, brms's group IDs in formula order (empty for a
    # factor written in one term)
    blocks: tuple[tuple[str, ...], ...] = ()
    # G05a: the coefficients as written when a factor slope (1 + z | g) has been expanded into one coefficient per non-reference
    # level of z once the data are seen (coefs then holds z[q], z[r]); empty otherwise
    written: tuple[str, ...] = ()
    # G05a: the slopes that are data columns but not population-level terms (brms's Z is then the raw column; divergence D8)
    slope_columns: tuple[str, ...] = ()
    # G05b (docs/gr-cov-dist.md): brms's gr(g, cov = A), the name of the data2 matrix of the levels' known covariance A
    cov: str | None = None
    # G05b: brms's gr(g, dist = "student"): "student" for Student-t effects; None for brms's default, dist = "gaussian"
    dist: str | None = None
    # G05b: brms's mm(..., scale = FALSE): the weights as given (True), not divided by their sum on each row (brms's default)
    unscaled: bool = False
    # G10 (docs/special-term-ext.md): brms's (cs(1) | g) of an ordinal family, one varying intercept per threshold, correlated;
    # its coefficients are Intercept[1], ..., Intercept[K - 1] once the response is seen (("Intercept",) before)
    thresholds: bool = False

    def __post_init__(self):
        object.__setattr__(self, "coefs", tuple(self.coefs))
        object.__setattr__(self, "members", tuple(self.members))
        object.__setattr__(self, "weights", tuple(self.weights))
        object.__setattr__(self, "blocks", tuple(tuple(b) for b in self.blocks))
        object.__setattr__(self, "written", tuple(self.written))
        object.__setattr__(self, "slope_columns", tuple(self.slope_columns))
        if self.dist not in (None, "student"):
            raise ValueError(f"dist is 'student' or None (brms's default, \"gaussian\"), got {self.dist!r}")

    @property
    def slopes(self) -> tuple[str, ...]:
        """The coefficients other than the varying intercept: the numeric terms whose slope varies by level."""
        return tuple(c for c in self.coefs if c != "Intercept")

    @property
    def has_intercept(self) -> bool:
        """G05a: whether the intercept varies by the factor (a slope-only term, ``(0 + x | g)``, has none)."""
        return "Intercept" in self.coefs

    @property
    def monotonic_slopes(self) -> tuple[str, ...]:
        """G05a: the coefficients that are monotonic terms, ``mo(ord)`` of ``(1 + mo(ord) | g)``: brms's ``r[g] * mo(simo, Xmo)``,
        with no design column, built by the model rather than by Bambi."""
        return tuple(c for c in self.coefs if _MO_TERM_RE.match(c))

    @property
    def bambi_coefs(self) -> tuple[str, ...]:
        """G05a: the coefficients Bambi builds: all but the monotonic slopes."""
        return tuple(c for c in self.coefs if c not in self.monotonic_slopes)

    def term_of(self, coef: str) -> str:
        """G05a: the coefficient as written that ``coef`` comes from: itself, or the factor slope ``z`` of its level ``z[q]``."""
        if coef in (self.written or self.coefs):
            return coef
        return next(w for w in self.written if coef.startswith(f"{w}["))

    @property
    def has_correlation(self) -> bool:
        """Whether the term carries a correlation matrix: ``|`` with two or more coefficients (brms's ``L_m``,
        ``NC_m > 0`` with ``cor = TRUE``). A single coefficient has nothing to correlate with. A term whose ID it shares
        with a distributional formula (D08) has its correlation matrix through ``ModelSpec.shared_ids`` instead."""
        return self.correlated and (len(self.coefs) > 1 or self.thresholds and self.coefs == ("Intercept",)) and self.id is None   # G10:
        # (cs(1) | g) before the response is seen: one coefficient per threshold, correlated

    @property
    def is_mm(self) -> bool:
        """Whether the term is brms's multi-membership term ``(1 | mm(g, g2, ...))`` (D08)."""
        return bool(self.members)

    @property
    def is_student(self) -> bool:
        """Whether the levels' effects are Student-t, brms's ``gr(g, dist = "student")`` (G05b, docs/gr-cov-dist.md)."""
        return self.dist == "student"

    @property
    def custom(self) -> bool:
        """Whether this library builds the term itself rather than Bambi: a multi-membership term or one with ``by`` (D08), and
        one with a known covariance ``cov`` or Student-t effects (G05b); G10: brms's ``(cs(1) | g)`` (``thresholds``)."""
        return self.is_mm or self.by is not None or self.cov is not None or self.is_student or self.thresholds

    def covariate_columns(self, coef: str) -> tuple[str | None, ...]:
        """G05b: the data column coefficient ``coef`` multiplies for each member of the term (one member unless it is a
        multi-membership term): None for the varying intercept, ``x`` for every member for the slope of ``x``, member ``k``'s own
        column for brms's ``mmc(x1, x2)``."""
        k = len(self.members) or 1
        if coef == "Intercept" or self.thresholds:          # G10: (cs(1) | g)'s per-threshold intercepts
            return (None,) * k
        own = mmc_columns(coef)
        return own if own is not None else (coef,) * k

    @property
    def grouping(self) -> str:
        """The grouping as written inside the term: ``g``, ``g:h``, ``mm(g, g2, weights = cbind(w1, w2))`` or
        ``gr(g, by = gby)`` (D08); ``mm(g, g2, scale = FALSE)``, ``gr(g, cov = A)`` and ``gr(g, dist = "student")`` (G05b)."""
        if self.is_mm:
            weights = f", weights = cbind({', '.join(self.weights)})" if self.weights else ""
            return f"mm({', '.join(self.members)}{weights}{', scale = FALSE' if self.unscaled else ''})"
        options = ([f"by = {self.by}"] if self.by is not None else []) + ([f"cov = {self.cov}"] if self.cov is not None else [])
        options += ['dist = "student"'] if self.is_student else []
        if options:
            return f"gr({self.factor}, {', '.join(options)})"
        return self.factor

    @property
    def canonical(self) -> str:
        """The term as the canonical formula writes it: ``(1 | g)``, ``(1 + x || g)`` for independent slopes,
        ``(1 + x | g)`` for correlated ones; ``(1 + x |p| g)`` with a correlation ID, ``(1 | mm(g, g2))`` and
        ``(1 | gr(g, by = gby))`` (D08). G05a: ``(0 + x | g)`` without the varying intercept, a factor slope as written
        (``(1 + z | g)``), and a factor written in several terms as those terms, ``(1 | g) + (0 + x | g)``."""
        if self.blocks:
            return " + ".join(f"({_group_inner(b)} {'|' if len(b) == 1 else '||'} {self.grouping})" for b in self.blocks)
        if self.thresholds:                                  # G10
            return f"(cs(1) | {self.grouping})"
        coefs = self.written or self.coefs
        bar = "|" if self.correlated or len(coefs) == 1 else "||"
        if self.id is not None:
            bar = f"|{self.id}|"
        return f"({_group_inner(coefs)} {bar} {self.grouping})"

    @property
    def operands(self) -> tuple[str, ...]:
        """The data columns the factor's labels are read from: ``("g",)``, ``("g", "h")`` for the derived factor ``g:h``,
        the member columns of a multi-membership term (D08)."""
        if self.is_mm:
            return self.members
        return tuple(self.factor.split(":"))

    @property
    def data_columns(self) -> tuple[str, ...]:
        """Every data column the term reads: its ``operands``, then a multi-membership term's weight columns and the
        ``by`` column (D08), then the slopes that are not population-level terms (G05a, ``slope_columns``), then the columns of
        its ``mmc()`` coefficients (G05b)."""
        own = tuple(c for c in dict.fromkeys(c for coef in self.slopes for c in (mmc_columns(coef) or ())) if c not in self.slope_columns)
        return (*self.operands, *self.weights, *((self.by,) if self.by is not None else ()), *self.slope_columns, *own)

    @property
    def derived(self) -> bool:
        """Whether the factor is built from two columns (``g:h``; G05a: or three, ``g:h:f2``) rather than read from one."""
        return not self.is_mm and len(self.operands) > 1

    @property
    def column(self) -> str:
        """The fitted-frame column holding the factor's labels, which is also the name Bambi sees (``factor_column``).
        A multi-membership term (D08) has none: its labels are its member columns; this is its group name."""
        return factor_column(self.factor)

    @property
    def bambi_canonical(self) -> str:
        """``canonical`` as handed to Bambi: the factor under its column name and ``||`` as ``|`` (formulae has no ``||``);
        a correlation ID is dropped (D08: the model correlates the coefficients across formulas after Bambi builds them).
        G05a: a factor written in several terms is one term of all its coefficients (Bambi builds each independently), a
        slope that is not a column name (``I(x^2)``, ``x:w``, a factor level ``z[q]``) is the fitted frame's column of that
        name in backticks, and a monotonic slope is not handed to Bambi (the model builds it, ``bambi_coefs``)."""
        return f"({_group_inner(self.bambi_coefs, quote=True)} | {self.column})"


def _group_inner(coefs, *, quote: bool = False) -> str:
    """The inside of a group term over ``coefs``: ``1 + x`` with the varying intercept, ``0 + x`` without it (G05a); ``quote``
    puts a coefficient that is not a column name in backticks, as Bambi reads the fitted frame's column of that name."""
    names = ["1" if c == "Intercept" else c if not quote or re.fullmatch(_IDENT, c) else f"`{c}`" for c in coefs]
    return " + ".join(names if "Intercept" in coefs else ["0", *names])


def factor_column(factor: str) -> str:
    """The frame column that holds a grouping factor's labels, and the name it is handed to Bambi under: the
    factor itself for a column, ``g_h`` for the derived factor ``g:h`` (formulae would read ``(1 | g:h)`` as the
    full Cartesian product of levels with ``:``-joined labels, which is not brms's model; docs/grouping-syntax.md)."""
    return factor.replace(":", "_")


def group_labels(factor: str, df: pd.DataFrame) -> pd.Series:
    """The string labels of grouping factor ``factor`` on ``df``: the column as text, or for the derived factor
    ``g:h`` the row's ``(g, h)`` pair joined with ``_``, brms's ``paste(g, h, sep = "_")`` over the observed
    combinations. Two distinct pairs whose joined labels coincide are refused rather than merged (brms merges them)."""
    parts = [df[c].astype(str) for c in factor.split(":")]
    if len(parts) == 1:
        return parts[0]
    labels = parts[0].str.cat(parts[1:], sep="_")
    seen: dict[str, tuple[str, ...]] = {}
    for lab, *pair in zip(labels.to_numpy(), *(p.to_numpy() for p in parts)):
        pair = tuple(str(v) for v in pair)
        if seen.setdefault(lab, pair) != pair:
            raise FormulaError(
                f"grouping factor {factor!r}: the combinations {seen[lab]} and {pair} both label as {lab!r} "
                "(labels are joined with '_', as brms does); rename the levels so that the labels are distinct"
            )
    return labels


@dataclass(frozen=True)
class SharedId:
    """D08: a correlation ID shared by the response formula's term ``(1 + x |p| g)`` and distributional formulas' terms
    ``sigma ~ (1 |p| g)``: brms's one group with one correlation matrix over every coefficient. ``coefs`` are ``(dpar,
    coefficient)`` pairs in brms's order, ``dpar`` empty for the response formula's; ``labels`` are brms's names of them
    (``Intercept``, ``x``, ``sigma_Intercept``), the coordinates of the correlation matrix."""
    id: str
    factor: str
    coefs: tuple[tuple[str, str], ...]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(c if not dpar else f"{dpar}_{c}" for dpar, c in self.coefs)


def mm_weights(term: GroupTerm, df: pd.DataFrame, *, where: str = "column") -> np.ndarray:
    """D08: the ``(rows, members)`` weights of a multi-membership term on ``df``, as brms's ``W_m_k``: the weight columns
    divided by their sum on each row (brms's default ``scale = TRUE``), or ``1 / members`` each without weight columns.
    A weight must be a finite number at least 0 and each row's weights must have a positive sum, or the frame is refused.
    G05b: with ``scale = FALSE`` (``GroupTerm.unscaled``) the weight columns are brms's ``W_m_k`` as given, any finite numbers (brms takes negative ones
    too); without weight columns they are ``1 / members`` each, as brms's are."""
    k = len(term.members)
    if not term.weights:
        return np.full((len(df), k), 1.0 / k)
    cols = []
    for c in term.weights:
        reject_complex(f"{where} {c!r}", df[c])
        if not _is_numeric(df[c]):
            raise FormulaError(f"{where} {c!r}, a weight of {term.canonical}, must be numeric")
        cols.append(df[c].to_numpy(dtype=float))
    w = np.column_stack(cols) if cols else np.zeros((len(df), 0))
    if term.unscaled:                                            # G05b: the raw weights, brms's scale = FALSE
        if not np.isfinite(w).all():
            raise FormulaError(f"the weights {list(term.weights)} of {term.canonical} must be finite on every row")
        return w
    if not np.isfinite(w).all() or (w < 0).any():
        raise FormulaError(f"the weights {list(term.weights)} of {term.canonical} must be finite and at least 0 on every row "
                           "(brms's scale = TRUE divides them by their sum; mm(..., scale = FALSE) takes them as given, negative "
                           "ones included)")
    total = w.sum(axis=1)
    if (total <= 0).any():
        raise FormulaError(f"the weights {list(term.weights)} of {term.canonical} sum to 0 on row(s) "
                           f"{np.flatnonzero(total <= 0)[:5].tolist()}; each row needs a positive total (brms divides by it)")
    return w / total[:, None]


def by_levels_of(term: GroupTerm, df: pd.DataFrame, *, where: str = "column") -> dict[str, str]:
    """D08: the level of ``term.by`` of each level of a ``gr(g, by = gby)`` term's factor on ``df`` (labels as text), refused
    when a level of ``g`` meets two levels of ``by`` (brms: "Some levels of 'g' correspond to multiple levels of 'gby'")."""
    labels, by = group_labels(term.factor, df).to_numpy(), group_labels(term.by, df).to_numpy()
    out: dict[str, str] = {}
    for lab, b in zip(labels, by):
        if out.setdefault(lab, b) != b:
            raise FormulaError(f"{where}s {term.factor!r} and {term.by!r}: the level {lab!r} of {term.factor!r} meets the levels "
                               f"{out[lab]!r} and {b!r} of {term.by!r}; gr({term.factor}, by = {term.by}) needs each level of "
                               f"{term.factor!r} within one level of {term.by!r} (brms refuses it too)")
    return out


@dataclass(frozen=True)
class Offset:
    """The offset term of a formula, brms's ``offset(col)`` or ``offset(log(col))``: the column (``log``-transformed
    when ``log`` is set) is added to the linear predictor as written, with no coefficient and no prior. It is not a
    population-level term: it has no design column and no entry in ``ModelSpec.columns`` or ``Model.coefficients``.

    G04 (docs/expressions.md): several ``offset()`` terms, and expressions inside one (``offset(2 * off)``), are summed as brms
    sums them; ``parts`` then holds the expression inside each ``offset()`` in formula order, as the canonical formula writes it
    (``("log(exposure)", "2 * off")``), and ``column`` is empty. A formula with one offset of A06's two forms keeps ``column``.
    """

    column: str = ""
    log: bool = False
    parts: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "parts", tuple(self.parts))
        if bool(self.column) == bool(self.parts) or (self.parts and self.log):
            raise ValueError("an Offset is one column (optionally logged) or the expressions of its offset() terms, not both")

    @property
    def columns(self) -> tuple[str, ...]:
        """The data columns the offset reads (G04: every column of its expressions, in order)."""
        if not self.parts:
            return (self.column,)
        return tuple(dict.fromkeys(c for p in self.parts for c in expressions.columns_of(expressions.parse(p))))

    @property
    def expression(self) -> str:
        """``log(col)`` or ``col``: what is inside ``offset()``; G04: the sum of the expressions, ``log(exposure) + 2 * off``."""
        if self.parts:
            return " + ".join(self.parts)
        return f"log({self.column})" if self.log else self.column

    @property
    def term(self) -> str:
        """The term as the canonical formula writes it: ``offset(log(col))``; G04: each, ``offset(log(exposure)) + offset(2 * off)``."""
        if self.parts:
            return " + ".join(f"offset({p})" for p in self.parts)
        return f"offset({self.expression})"

    @property
    def bambi_term(self) -> str:
        """How Bambi is handed the offset: the term itself (Bambi evaluates A06's two forms), or for G04's sum the column of the
        fitted frame named by the expression, in backticks (the library evaluates it)."""
        return f"offset(`{self.expression}`)" if self.parts else self.term

    @property
    def bambi_name(self) -> str:
        """The name of Bambi's offset term (formulae drops the backticks)."""
        return f"offset({self.expression})" if self.parts else self.term

    def row_expression(self) -> str:
        """The offset at row ``i``, for ``describe()``: ``log(exposure_i)``, ``off_i``, ``log(exposure_i) + 2 * off_i``."""
        if self.parts:
            return " + ".join(expressions.deparse(expressions.parse(p), row=True) for p in self.parts)
        return f"log({self.column}_i)" if self.log else f"{self.column}_i"

    def values(self, df: pd.DataFrame, *, where: str = "column") -> np.ndarray:
        """The offset vector on ``df``: the column as a float array, logged when ``log`` is set. Refuses a
        non-numeric, missing-valued or (for ``log``) non-positive column; ``where`` names the frame in messages.
        G04: the sum of the expressions in formula order, each evaluated by ``expressions.evaluate`` (numeric, finite)."""
        if self.parts:
            total = np.zeros(len(df))
            for p in self.parts:
                total = total + expressions.evaluate(expressions.parse(p), df, term=f"offset({p})", where=where)
            return total
        if self.column not in df.columns:
            raise FormulaError(f"{where} {self.column!r} of the offset term {self.term!r} is not in the data")
        s = df[self.column]
        reject_complex(f"{where} {self.column!r}", s)
        if not _is_numeric(s):
            raise FormulaError(f"{where} {self.column!r} has dtype {s.dtype}; the offset term {self.term!r} needs a numeric column")
        v = s.to_numpy(dtype=float)
        if not np.all(np.isfinite(v)):
            raise FormulaError(f"{where} {self.column!r} of the offset term {self.term!r} has missing or non-finite values")
        if self.log:
            if np.any(v <= 0):
                i = int(np.flatnonzero(v <= 0)[0])
                raise FormulaError(
                    f"{where} {self.column!r} must be positive for the offset term {self.term!r}; row {i} has {float(v[i])!r}"
                )
            return np.log(v)
        return v


ADDITION_KINDS = ("weights", "cens", "trunc", "mi", "dec", "thres",   # brms's response addition terms besides trials() that are parsed (B02;
                  "se", "rate",       # mi(), C06; dec(), F04; thres(), F06b; se() and rate(), F06a, autobayes/se_rate.py;
                  "bhaz",             # bhaz(), F05, autobayes/baseline_hazard.py;
                  "cat")              # cat(K), F08: an ordinal response's number of categories, the data's (docs/syntax-fixes.md))
_TRIALS_NUMBER_RE = re.compile(r"\d+")                    # F08: brms's trials(15), the same number of trials on every row

# Addition terms that are parsed, represented and implemented but withheld, each with the reason its refusal carries
# (docs/addition-terms.md): none since P6, which lifted the parks of cens() and trunc() (divergences D24 and D25).
PARKED_ADDITIONS = MappingProxyType({})

# E04 (docs/cens-trunc-families.md): forms of trunc() that are implemented but withheld, each with the reason its refusal
# carries: none since the lower bound of a count response was accepted against two references (P6, divergence D121; its
# expected value E[Y | Y >= lb], where brms's posterior_epred is the mean above lb + 1).
PARKED_TRUNCATION = MappingProxyType({})
COUNT_BOUND_LIMIT = 1000   # E04: a count response's truncation bound is at most this (its log mass is a sum of that many masses)


def _number_text(v: float) -> str:
    """A truncation bound as the canonical formula writes it: ``0`` for 0.0, ``2.5``, ``-1e-05``."""
    text = repr(float(v))
    return text[:-2] if text.endswith(".0") else text


@dataclass(frozen=True)
class AdditionTerm:
    """A response addition term of brms's left-hand side other than ``trials()`` (B02, docs/addition-terms.md), data
    of the formula rather than a population-level term: it has no coefficient, no prior and no design column.

    ``kind`` is ``"weights"`` (``weights(col)``: each row's log likelihood is multiplied by its weight), ``"cens"``
    (``cens(col)``: a censoring indicator per row, -1 left-, 0 un-, 1 right-censored; with ``y2``, brms's interval
    censoring ``cens(col, y2)`` takes code 2 too, the response then lying in ``(y, y2]``, E04) or ``"trunc"`` (``trunc(lb =
    a, ub = b)``: the response truncated to numeric bounds, ``None`` for an open side). ``column`` is the data column of
    ``weights`` and ``cens``, ``y2`` the column of an interval's upper bounds. ``addition_data`` turns the terms into brms's
    Stan data on a frame. ``"mi"`` (``mi()``, C06, docs/missing-and-measurement-error.md) says that the response's missing
    values are parameters of the model (brms's ``Ymi``) rather than rows to drop; it reads no column and is no likelihood
    weight (``addition_data`` skips it). ``"dec"`` (``dec(col)``, F04, docs/wiener.md) is the decision of each row of a
    ``wiener()`` response, 1 for the upper boundary and 0 for the lower one (brms's ``dec``), which the family's likelihood
    reads. ``"thres"`` (``thres(gr = z)`` and ``thres(K, gr = z)``, F06b, docs/grouped-thresholds.md) gives each level of the
    column ``z`` its own thresholds in the cumulative family: ``count`` is ``K`` (None for ``thres(gr = z)``), and once the data
    are seen ``levels`` are the column's levels and ``nthres`` each level's number of thresholds. ``"se"`` (``se(col)``, F06a,
    docs/se-rate.md) is each row's known standard error, the row's scale without ``sigma`` or, with ``sigma`` True (``se(col,
    sigma = TRUE)``), added to sigma in quadrature; ``"rate"`` (``rate(col)``) each row's denominator, which multiplies the mean
    (``autobayes/se_rate.py``). ``"bhaz"`` (``bhaz(df = K)``, ``bhaz(knots = c(...), Boundary.knots = c(lo, hi))``, F05,
    docs/cox.md) sets a cox model's baseline hazard: ``df`` its number of bases, ``knots`` the interior knots and ``boundary``
    the boundary knots (None for brms's defaults); it reads no column (``autobayes/baseline_hazard.py``). ``"cat"`` (``cat(K)``,
    F08, docs/syntax-fixes.md) is an ordinal response's number of categories ``count``, brms's deprecated spelling of
    ``thres(K - 1)``: taken where it is the data's own number of categories, so it changes nothing; it reads no column."""

    kind: str
    column: str | None = None
    lb: float | None = None
    ub: float | None = None
    y2: str | None = None
    count: int | None = None                   # F06b: thres(K, gr = z)'s K
    levels: tuple[str, ...] = ()               # F06b: thres()'s levels on the fitted rows, and each one's number of thresholds
    nthres: tuple[int, ...] = ()
    sigma: bool = False                # F06a: se(col, sigma = TRUE)
    df: int | None = None                      # F05: bhaz(df = K)
    knots: tuple[float, ...] | None = None     # F05: bhaz(knots = c(...)), the interior knots
    boundary: tuple[float, float] | None = None   # F05: bhaz(Boundary.knots = c(lo, hi))

    @property
    def term(self) -> str:
        """The term as the canonical formula writes it: ``weights(w)``, ``cens(c)``, ``cens(c, y2)``, ``trunc(lb = 0)``,
        ``trunc(lb = 0, ub = 5)``, ``mi()``."""
        if self.kind == "trunc":
            sides = [f"{side} = {_number_text(v)}" for side, v in (("lb", self.lb), ("ub", self.ub)) if v is not None]
            return f"trunc({', '.join(sides)})"
        if self.kind == "mi":
            return "mi()"
        if self.kind == "thres":                                # F06b
            return f"thres({'' if self.count is None else f'{self.count}, '}gr = {self.column})"
        if self.kind == "se" and self.sigma:                    # F06a
            return f"se({self.column}, sigma = TRUE)"
        if self.kind == "cat":                                  # F08
            return f"cat({self.count})"
        if self.kind == "bhaz":                                 # F05: bhaz(df = 7), bhaz(knots = c(1.5, 3), Boundary.knots = c(0, 6))
            def numbers(v):
                return f"c({', '.join(_number_text(x) for x in v)})"
            parts = ([f"df = {self.df}"] if self.df is not None else []) + (
                [f"knots = {numbers(self.knots)}"] if self.knots is not None else []) + (
                [f"Boundary.knots = {numbers(self.boundary)}"] if self.boundary is not None else [])
            return f"bhaz({', '.join(parts)})"
        if self.y2 is not None:
            return f"{self.kind}({self.column}, {self.y2})"
        return f"{self.kind}({self.column})"

    @property
    def columns(self) -> tuple[str, ...]:
        """The data columns the term reads (none for ``trunc``, whose bounds are numbers; ``cens(c, y2)`` reads both)."""
        return tuple(c for c in (self.column, self.y2) if c is not None)


def _parse_trunc(args: list[str], piece: str, formula: str) -> AdditionTerm:
    """``trunc(lb = a, ub = b)``, ``trunc(lb = a)``, ``trunc(ub = b)`` or brms's positional ``trunc(a, b)``, with numeric
    bounds (``Inf`` / ``-Inf`` for an open side, brms's defaults)."""
    bounds: dict[str, float] = {}
    for i, arg in enumerate(args):
        km = re.fullmatch(rf"({_IDENT})\s*=\s*(.+)", arg, re.S)
        side, value = (km.group(1), km.group(2).strip()) if km else (("lb", "ub")[i] if i < 2 else None, arg)
        if side not in ("lb", "ub") or side in bounds:
            raise FormulaError(f"{formula!r}: {piece!r}: trunc() takes the bounds lb and ub, each at most once")
        if re.fullmatch(_NUMBER, value):
            bounds[side] = float(value)
        elif value in ("Inf", "-Inf"):
            bounds[side] = math.inf if value == "Inf" else -math.inf
        else:
            raise FormulaError(
                f"{formula!r}: {piece!r}: a truncation bound must be a number; per-row bounds read from a column "
                f"({value!r}) are not supported (docs/addition-terms.md)"
            )
    lb, ub = bounds.get("lb", -math.inf), bounds.get("ub", math.inf)
    if not lb < ub:
        raise FormulaError(f"{formula!r}: {piece!r}: the truncation bounds must satisfy lb < ub (brms refuses lb >= ub too)")
    if lb == -math.inf and ub == math.inf:
        raise FormulaError(f"{formula!r}: {piece!r} has no finite bound and truncates nothing; drop it")
    return AdditionTerm("trunc", lb=None if lb == -math.inf else lb, ub=None if ub == math.inf else ub)


def _parse_additions(text: str, formula: str) -> tuple[str | None, tuple[AdditionTerm, ...]]:
    """The addition terms after the ``|`` of brms's left-hand side, joined with ``+``: the ``trials()`` column (or None)
    and the other terms in the order written. Each term at most once; anything else is refused naming the term."""
    trials, additions, seen = None, [], set()
    for piece in _split_top_level(text):
        m = _ADDITION_CALL_RE.match(piece)
        kind = m.group(1) if m else None
        if kind not in ("trials", *ADDITION_KINDS):
            raise FormulaError(
                f"{formula!r}: {piece!r} is not a supported response addition term. brms's left-hand side "
                "'response | term + term' takes weights(col), cens(col) and trunc(lb = a, ub = b) here "
                "(docs/addition-terms.md), se(col) and rate(col) (docs/se-rate.md), dec(col) for the wiener family (docs/wiener.md), "
                "thres(gr = z) for the cumulative family (docs/grouped-thresholds.md), bhaz(...) for the cox family (docs/cox.md), "
                "and mi() in a multivariate list of formulas "
                "(docs/missing-and-measurement-error.md); "
                "a binomial response is exactly 'successes | trials(n)', with any other terms after it."
            )
        if kind in seen:
            raise FormulaError(f"{formula!r}: {kind}() appears more than once on the left-hand side")
        seen.add(kind)
        args = [a.strip() for a in _split_top_level(m.group(2), ",")] if m.group(2).strip() else []
        if kind == "trunc":
            additions.append(_parse_trunc(args, piece, formula))
            continue
        if kind == "thres":                                     # F06b: grouped thresholds of the cumulative family
            from autobayes.grouped_thresholds import parse_thres
            additions.append(parse_thres(args, piece, formula))
            continue
        if kind == "bhaz":                                      # F05: the cox family's baseline hazard
            from autobayes.baseline_hazard import parse_bhaz
            additions.append(parse_bhaz(args, piece, formula))
            continue
        if kind == "cat":                                       # F08: cat(K), an ordinal response's number of categories
            if len(args) != 1 or not _TRIALS_NUMBER_RE.fullmatch(args[0]) or int(args[0]) < 2:
                raise FormulaError(f"{formula!r}: {piece!r}: cat() takes the number of categories, a whole number of at least 2")
            additions.append(AdditionTerm("cat", count=int(args[0])))
            continue
        if kind == "trials" and len(args) == 1 and _TRIALS_NUMBER_RE.fullmatch(args[0]):   # F08: trials(15), every row's number
            trials = str(int(args[0]))
            continue
        if kind == "mi":                                        # C06: the response's missing values are parameters (brms's Ymi)
            if args:
                raise FormulaError(
                    f"{formula!r}: {piece!r}: mi() on the response takes no argument here; brms's mi(sdy), a response measured "
                    "with known noise, is not supported (docs/missing-and-measurement-error.md, divergence D72)"
                )
            additions.append(AdditionTerm("mi"))
            continue
        if kind == "cens" and len(args) == 2:                   # E04: brms's interval censoring cens(col, y2) / cens(col, y2 = col2)
            km = re.fullmatch(rf"(?:y2\s*=\s*)?({_IDENT})", args[1])
            if not re.fullmatch(_IDENT, args[0]) or km is None:
                raise FormulaError(f"{formula!r}: {piece!r}: cens() takes the censoring column and, for interval censoring, the "
                                   "column of the intervals' upper bounds: cens(col) or cens(col, y2)")
            if km.group(1) == args[0]:
                raise FormulaError(f"{formula!r}: {piece!r}: the upper bounds y2 must be a column other than the censoring codes")
            additions.append(AdditionTerm("cens", column=args[0], y2=km.group(1)))
            continue
        if kind == "se" and args and re.fullmatch(_IDENT, args[0]) and len(args) <= 2:   # F06a: se(col), se(col, sigma = TRUE)
            from autobayes.se_rate import parse_se

            additions.append(AdditionTerm("se", column=args[0], sigma=parse_se(args, piece, formula)))
            continue
        if len(args) != 1 or not re.fullmatch(_IDENT, args[0]):
            hint = {"weights": "; brms's weights(col, scale = TRUE), which rescales the weights to sum to the number of rows, "
                               "is not supported: rescale the column",
                    "cens": " or, for interval censoring, cens(col, y2)", "trials": " or a whole number, trials(15)",
                    "dec": " of decisions, 1 or 0",
                    "se": " of standard errors, and sigma = TRUE to learn sigma as well (brms evaluates an expression; compute the "
                          "column; docs/se-rate.md, divergence D157)",
                    "rate": " of denominators (brms evaluates an expression; compute the column; docs/se-rate.md, divergence D157)"}[kind]
            raise FormulaError(f"{formula!r}: {piece!r}: {kind}() takes one column name{hint}")
        if kind == "trials":
            trials = args[0]
        else:
            additions.append(AdditionTerm(kind, column=args[0]))
    return trials, tuple(additions)


def _check_additions(additions: tuple[AdditionTerm, ...], fam, formula: str) -> None:
    """Refuse a withheld addition term (``PARKED_ADDITIONS``, with its reason), a term the family's likelihood does not
    take (``FamilySpec.addition_terms``, naming the families that take it), and ``cens()`` with ``trunc()``: brms writes a
    censored row of a truncated model as the untruncated distribution's tail minus the truncation mass, which is not the
    censored probability of the truncated distribution (docs/addition-terms.md)."""
    from autobayes.families import FAMILIES

    for a in additions:
        if a.kind == "cat":                                     # F08: an ordinal family's, without grouped thresholds
            if not fam.thresholds or fam.hurdle_category is not None or any(b.kind == "thres" for b in additions):
                raise FormulaError(f"{formula!r}: {a.term!r}: brms's cat(), an ordinal response's number of categories, is taken here "
                                   "for the cumulative, sratio, cratio and acat families without thres() (docs/syntax-fixes.md)")
            continue
        if a.kind in PARKED_ADDITIONS:
            raise FormulaError(f"{formula!r}: {a.term!r}: brms's {a.kind}() is withheld: {PARKED_ADDITIONS[a.kind]}")
        if a.kind in fam.parked_additions:                     # E04: implemented for the family and withheld (the Gamma's cens())
            raise FormulaError(f"{formula!r}: {a.term!r}: {fam.parked_additions[a.kind]}")
        if a.kind in fam.refused_additions:                    # F05: refused with the family's own reason (cox's trunc())
            raise FormulaError(f"{formula!r}: {a.term!r}: {fam.refused_additions[a.kind]}")
        if a.kind == "thres" and a.kind not in fam.addition_terms:   # F06b
            raise FormulaError(f"{formula!r}: {a.term!r}: grouped thresholds are offered for the cumulative family's logit link only; "
                               f"brms's thres() in the {fam.name} family is not verified here (docs/grouped-thresholds.md, divergence D158)")
        if a.kind not in fam.addition_terms:
            offering = [name for name, other in FAMILIES.items() if a.kind in other.addition_terms and a.kind not in other.parked_additions]
            raise FormulaError(
                f"{formula!r}: {a.term!r} is not available for the {fam.name} family; brms's {a.kind}() is verified here "
                f"for the {', '.join(offering) or 'no'} famil{'y' if len(offering) == 1 else 'ies'} (docs/addition-terms.md)"
            )
        if a.kind == "trunc" and fam.discrete:                 # E04: a count response's bounds (docs/cens-trunc-families.md)
            _check_count_bounds(a, formula)
    if {"cens", "trunc"} <= {a.kind for a in additions}:
        raise FormulaError(
            f"{formula!r}: cens() together with trunc() is not supported: brms adds a censored row of a truncated model as "
            "the untruncated tail log P(Y <= y) or log P(Y > y) minus the log mass between the bounds, which is not the "
            "censored probability of the truncated distribution (docs/addition-terms.md, divergence D25)"
        )
    from autobayes.se_rate import check_additions

    check_additions(additions, formula)                        # F06a: se() and rate() alone on the left-hand side (D157)
    others = [a.term for a in additions if a.kind != "mi"]
    if others and len(others) < len(additions):                # C06: mi() is verified alone on the left-hand side
        raise FormulaError(
            f"{formula!r}: mi() together with {', '.join(others)} on the left-hand side is not supported: brms "
            "would weight, censor or truncate the imputed rows too (docs/missing-and-measurement-error.md, divergence D72)"
        )


def _check_count_bounds(a: AdditionTerm, formula: str) -> None:
    """E04: the truncation bounds of a count response are integers, inclusive (brms normalises by P(lb <= Y <= ub)), at most
    ``COUNT_BOUND_LIMIT``; a lower bound would be withheld while ``PARKED_TRUNCATION`` held a reason (none since D121's
    acceptance)."""
    for side, v in (("lb", a.lb), ("ub", a.ub)):
        if v is not None and v != math.floor(v):
            raise FormulaError(f"{formula!r}: {a.term!r}: the truncation bounds of a count response are integers (brms's bounds "
                               f"are inclusive: P(lb <= Y <= ub)); {side} = {_number_text(v)}")
    if a.ub is not None and a.ub < 0:
        raise FormulaError(f"{formula!r}: {a.term!r}: an upper bound below 0 leaves a count response no value")
    if max(abs(v) for v in (a.lb, a.ub) if v is not None) > COUNT_BOUND_LIMIT:
        raise FormulaError(f"{formula!r}: {a.term!r}: a count response's truncation bound is at most {COUNT_BOUND_LIMIT} here (its "
                           "log mass is the log of a sum of the masses up to the bound; docs/cens-trunc-families.md, divergence D121)")
    if a.lb is not None and "count_lower_bound" in PARKED_TRUNCATION:
        raise FormulaError(f"{formula!r}: {a.term!r}: {PARKED_TRUNCATION['count_lower_bound']}")


def _weights_values(column: str, s: pd.Series, where: str) -> np.ndarray:
    reject_complex(f"{where} {column!r}", s)
    if not _is_numeric(s):
        raise FormulaError(f"{where} {column!r} has dtype {s.dtype}; the weights of 'weights({column})' must be numeric")
    v = s.to_numpy(dtype=float)
    if not np.all(np.isfinite(v)):
        raise FormulaError(f"{where} {column!r} of 'weights({column})' has missing or non-finite values")
    if np.any(v <= 0):
        i = int(np.flatnonzero(v <= 0)[0])
        raise FormulaError(
            f"{where} {column!r}: weights must be positive; row {i} has {float(v[i])!r} (brms accepts a zero weight, which "
            "removes the row from the likelihood but not from the centring means and level sets: drop the row instead; "
            "docs/addition-terms.md, divergence D26)"
        )
    return v


CENS_LABELS = MappingProxyType({"left": -1, "none": 0, "right": 1, "interval": 2})   # F08: brms's censoring labels


def _cens_values(column: str, s: pd.Series, where: str, interval: bool = False) -> np.ndarray:
    """The censoring codes of ``cens(col)``: -1 (left), 0 (none), 1 (right) and, under ``cens(col, y2)``, 2 (interval); F08: brms's
    labels ``"left"``, ``"none"``, ``"right"``, ``"interval"`` and a logical column (TRUE right-censored, FALSE not) read as those."""
    reject_complex(f"{where} {column!r}", s)
    if pd.api.types.is_bool_dtype(s):
        return s.to_numpy(dtype=np.int64)
    if not _is_numeric(s):
        values = s.astype(object).tolist()
        bad = next((v for v in values if not isinstance(v, str) or v not in CENS_LABELS), None)
        if bad is not None:
            raise FormulaError(f"{where} {column!r}: the censoring labels of 'cens({column})' are brms's 'left', 'none', 'right' and "
                               f"'interval' (or the codes -1, 0, 1 and 2, or TRUE / FALSE); found {bad!r}")
        s = pd.Series([CENS_LABELS[v] for v in values], index=s.index, dtype=float)
    v = s.to_numpy(dtype=float)
    if not np.all(np.isfinite(v)):
        raise FormulaError(f"{where} {column!r} of 'cens({column})' has missing or non-finite values")
    if np.any(v == 2) and not interval:
        raise FormulaError(f"{where} {column!r}: code 2 (interval censoring) needs brms's cens({column}, y2), the column of the "
                           "intervals' upper bounds")
    codes = (-1.0, 0.0, 1.0, 2.0) if interval else (-1.0, 0.0, 1.0)
    bad = v[~np.isin(v, codes)]
    if bad.size:
        codes_text = "-1 (left), 0 (none), 1 (right) or 2 (interval)" if interval else "-1 (left), 0 (none) or 1 (right)"
        raise FormulaError(f"{where} {column!r}: censoring codes must be {codes_text}; found {float(bad[0])!r}")
    return v.astype(np.int64)


def _rcens_values(a: AdditionTerm, y: np.ndarray, cens: np.ndarray, s: pd.Series, where: str) -> np.ndarray:
    """brms's ``rcens`` of ``cens(c, y2)`` (E04): the upper bound ``y2`` on the interval-censored rows (code 2) and 0 on every
    other row, as brms's standata writes it; an interval's upper bound must be finite and above its lower bound ``y``."""
    reject_complex(f"{where} {a.y2!r}", s)
    if not _is_numeric(s):
        raise FormulaError(f"{where} {a.y2!r} has dtype {s.dtype}; the upper bounds of {a.term!r} must be numeric")
    y2 = s.to_numpy(dtype=float)
    interval = cens == 2
    bad = np.flatnonzero(interval & ~(np.isfinite(y2) & (y2 > y)))
    if bad.size:
        i = int(bad[0])
        raise FormulaError(f"{where} {a.y2!r}: an interval-censored row of {a.term!r} lies in (y, y2] with y2 > y; row {i} has "
                           f"y = {float(y[i])!r} and y2 = {float(y2[i])!r}")
    return np.where(interval, y2, 0.0)


def _dec_values(column: str, s: pd.Series, where: str) -> np.ndarray:
    """F04: the decisions of ``dec(col)``, 1 (the upper boundary) or 0 (the lower one) per row, numeric or boolean, as int64.
    brms also reads the labels 'upper' / 'lower' and codes every nonzero number as the upper boundary (as.logical()), so that -1
    or 0.5 would silently be an upper-boundary decision; any value but 0 and 1 is refused here (divergence D151)."""
    reject_complex(f"{where} {column!r}", s)
    if pd.api.types.is_bool_dtype(s):
        return s.to_numpy(dtype=np.int64)
    if not _is_numeric(s):
        raise FormulaError(f"{where} {column!r} has dtype {s.dtype}; the decisions of 'dec({column})' are 1 (upper boundary) or 0 "
                           "(lower boundary), numeric or boolean: recode brms's labels 'upper' / 'lower' explicitly")
    v = s.to_numpy(dtype=float)
    if not np.all(np.isfinite(v)):
        raise FormulaError(f"{where} {column!r} of 'dec({column})' has missing or non-finite values")
    bad = v[~np.isin(v, (0.0, 1.0))]
    if bad.size:
        raise FormulaError(f"{where} {column!r}: the decisions of 'dec({column})' are 1 (upper boundary) or 0 (lower boundary); found "
                           f"{float(bad[0])!r} (brms codes every nonzero value as the upper boundary; divergence D151)")
    return v.astype(np.int64)


def addition_data(spec: "ModelSpec", df: pd.DataFrame, *, where: str = "column") -> dict[str, np.ndarray]:
    """brms's Stan data of the formula's addition terms on ``df`` (B02), under brms's names: ``weights`` (positive finite
    weights), ``cens`` (-1, 0 or 1 per row, int64; 2 too under ``cens(c, y2)``), ``rcens`` (``cens(c, y2)``'s upper bounds on
    the interval-censored rows, 0 elsewhere; E04) and ``lb`` / ``ub`` (the truncation bounds per row, ``-inf`` / ``inf`` on
    an open side, as brms writes both whenever ``trunc()`` is present) and ``dec`` (``dec(col)``'s decisions, 1 or 0 per row,
    int64; F04), ``se`` (``se(col)``'s standard errors) and ``denom`` (``rate(col)``'s denominators; F06a). Each is checked
    here: a response outside the truncation bounds is refused, as brms refuses it. Empty without addition terms; ``mi()`` (C06)
    has no such data (its missing rows are the model's ``Design.missing``)."""
    out: dict[str, np.ndarray] = {}
    for a in spec.additions:
        if a.kind == "weights":
            out["weights"] = _weights_values(a.column, df[a.column], where)
        elif a.kind == "cens":
            out["cens"] = _cens_values(a.column, df[a.column], where, interval=a.y2 is not None)
            if a.y2 is not None:
                out["rcens"] = _rcens_values(a, df[spec.response].to_numpy(dtype=float), out["cens"], df[a.y2], where)
        elif a.kind in ("mi", "thres", "bhaz", "cat"):         # F06b: thres()'s levels are the model's Design.thresholds; F05:
            continue                                           # bhaz()'s bases its Design.bhaz; F08: cat(K) is the data's
        elif a.kind == "dec":                                  # F04: the wiener family's decisions
            out["dec"] = _dec_values(a.column, df[a.column], where)
        elif a.kind == "se":                                   # F06a: brms's se, each row's known standard error
            from autobayes.se_rate import se_values

            out["se"] = se_values(a.column, df[a.column], where, sigma=a.sigma)
        elif a.kind == "rate":                                 # F06a: brms's denom, each row's denominator
            from autobayes.se_rate import rate_values

            out["denom"] = rate_values(a.column, df[a.column], where)
        else:
            lb = -math.inf if a.lb is None else a.lb
            ub = math.inf if a.ub is None else a.ub
            y = df[spec.response].to_numpy(dtype=float)
            outside = np.flatnonzero((y < lb) | (y > ub))
            if outside.size:
                i = int(outside[0])
                raise FormulaError(
                    f"response {spec.response!r} at row {i} is {float(y[i])!r}, outside the bounds of {a.term!r} "
                    f"({outside.size} row(s) outside); brms refuses responses outside the truncation bounds too"
                )
            out["lb"], out["ub"] = np.full(len(df), lb), np.full(len(df), ub)
    return out


def bambi_group_name(factor: str, coef: str) -> str:
    """Bambi's name of one group-level coefficient: ``1|g`` for the varying intercept of ``g``, ``x|g`` for the
    slope of ``x``; a derived factor ``g:h`` appears under its column name, ``1|g_h``. PyMC's variables are this
    name (the effects per level), ``<name>_sigma`` and ``<name>_offset``."""
    return f"{'1' if coef == 'Intercept' else coef}|{factor_column(factor)}"


def sd_tag(factor: str, coef: str) -> str:
    """How messages, ``describe()`` and fit records label one group SD: ``g`` for the varying intercept of ``g``
    (``sd:g``, ``sd_g``, as they have always read) and ``x|g`` for the slope of ``x`` (``sd:x|g``, ``sd_x|g``)."""
    return factor if coef == "Intercept" else f"{coef}|{factor}"


def _find_categorical(categoricals, name: str) -> Categorical:
    for c in categoricals:
        if c.name == name:
            return c
    raise KeyError(name)


def interaction_cells(z: Categorical, h: Categorical) -> tuple[tuple[str, str], ...]:
    """The cells of the categorical-by-categorical interaction ``z:h``: every pair of non-reference levels, the
    first operand's level changing slowest (the order Bambi/formulae give the columns ``z[l]:h[m]``). R codes
    the interaction of two treatment-coded factors whose main effects are present the same way."""
    return tuple((a, b) for a in z.contrasts for b in h.contrasts)


def pop_term(name: str, kind: str, categoricals=()) -> PopTerm:
    """The population-level term ``name`` of the given kind, with its coefficient levels and design columns
    read from the declared categorical terms: a categorical term's coefficient levels; for an interaction, the
    non-reference levels of its one categorical operand (``x:z[l]``), the cells of its two categorical operands
    (``z[l]:h[m]``, levels ``"l, m"``), or no levels at all when both operands are numeric (``x:w``); none for a
    numeric term; a special term (``mo(col)``, B03; ``me(x, sdx)`` and ``mi(col)``, C06) has neither."""
    if kind == "transform" and parse_transform(name) is None:   # G04: an in-formula expression, one placeholder until fitted
        return PopTerm(name, kind, (name,), (), (), basis=name)
    if kind in ("numeric", "transform"):
        return PopTerm(name, kind, (name,), (), ())
    if kind in SPECIAL_KINDS:
        return PopTerm(name, kind, (), (), ())
    if kind == "categorical":
        levels = _find_categorical(categoricals, name).coefficients
        return PopTerm(name, kind, tuple(f"{name}[{l}]" for l in levels) if levels else (name,), levels, (name,))
    if kind != "interaction":
        raise ValueError(f"PopTerm kind must be one of {list(POP_TERM_KINDS)}, got {kind!r}")
    operands = tuple(name.split(":"))
    cats = tuple(c for c in operands if any(k.name == c for k in categoricals))
    if not cats:                                                   # x:w: the product column, one coefficient
        return PopTerm(name, kind, (name,), (), ())
    if len(cats) == 1:                                             # x:z: the numeric column times each indicator
        levels = _find_categorical(categoricals, cats[0]).contrasts
        return PopTerm(name, kind, tuple(f"{name}[{l}]" for l in levels) if levels else (name,), levels, cats)
    z, h = (_find_categorical(categoricals, c) for c in cats)      # z:h: one indicator product per cell
    cells = interaction_cells(z, h)
    levels = tuple(f"{a}, {b}" for a, b in cells)
    if len(set(levels)) != len(levels):
        dup = next(l for l in levels if levels.count(l) > 1)
        raise FormulaError(
            f"interaction {name!r}: two cells both label as {dup!r} (cells are labelled 'level, level', as Bambi labels "
            "them); rename the levels so that the cell labels are distinct"
        )
    columns = tuple(f"{z.name}[{a}]:{h.name}[{b}]" for a, b in cells) if cells else (name,)
    return PopTerm(name, kind, columns, levels, cats)


def contrast_terms(cat: Categorical) -> tuple[PopTerm, ...]:
    """F08: the population-level terms of an ordered factor coded with polynomial contrasts, one per contrast, in degree order
    (``fo.L``, ``fo.Q``, ...); before its levels are known, the one placeholder term of its name."""
    return tuple(PopTerm(col, "contrast", (col,), factor=cat.name) for col in (cat.contrast_columns or (cat.term_name,)))


def contrast_values(term: PopTerm, df: pd.DataFrame, categoricals, *, where: str = "column") -> np.ndarray:
    """F08: the design column of the polynomial contrast ``term`` on ``df``: R's ``contr.poly`` over the ordered factor's fitted
    levels, at each row's level; a level the factor was not fitted with is refused."""
    cat = _find_categorical(categoricals, term.factor)
    j = cat.contrast_columns.index(term.name)
    labels = df[cat.name].astype(str).to_numpy()
    index = {lvl: i for i, lvl in enumerate(cat.levels)}
    unseen = sorted(set(labels.tolist()) - set(index))
    if unseen:
        raise FormulaError(f"{where} {cat.name!r} has levels {unseen} that the ordered factor {cat.term_name!r} was not fitted with "
                           f"(levels {list(cat.levels)}); its polynomial contrasts are defined on those levels only")
    return poly_contrasts(len(cat.levels))[[index[v] for v in labels], j]


def pop_term_design(term: PopTerm, df: pd.DataFrame, categoricals=()) -> np.ndarray:
    """The raw design block of one population-level term on ``df``: ``(n, len(term.columns))``, one column per
    entry of ``term.columns``. A numeric term is its column as given; a categorical term one 0/1 indicator
    per coefficient level (reference rows all zero); an interaction ``x:z`` the numeric column times each
    indicator, ``x:w`` the elementwise product of the two columns, ``z:h`` the product of the two indicators
    of each cell, which needs the declared ``Categorical`` terms for the operands' non-reference levels.
    Categorical columns are read as string labels (a fitted frame holds them recoded). A monotonic term ``mo(col)`` has no
    column in the design (``(n, 0)``): its block is its codes, ``Monotonic.codes`` (B03); nor have ``me(x, sdx)`` and
    ``mi(col)`` (C06), whose values are the model's (``Design.measurement_error``, ``Design.missing``)."""
    n = len(df)
    if term.kind == "numeric":
        return df[term.name].to_numpy(dtype=float)[:, None]
    if term.kind in SPECIAL_KINDS:
        return np.zeros((n, 0))
    if term.kind == "transform":                                 # evaluated from the raw column, never read from a column of its name
        return term.transform.values(df)[:, None]
    if term.kind == "contrast":                                  # F08: from the ordered factor's labels, never from a column of its name
        return contrast_values(term, df, categoricals)[:, None]
    if term.kind == "product":                                   # G03: from the raw columns, never from a column of its name
        return term.product.values(df)[:, None]
    if term.kind == "interaction" and not term.categorical:
        a, b = (df[c].to_numpy(dtype=float) for c in term.operands)
        return (a * b)[:, None]
    if len(term.categorical) == 2:
        if not categoricals:
            raise ValueError(f"pop_term_design needs the declared Categorical terms to build the cells of {term.name!r}")
        z, h = (_find_categorical(categoricals, c) for c in term.categorical)
        lz, lh = df[z.name].astype(str).to_numpy(), df[h.name].astype(str).to_numpy()
        cells = interaction_cells(z, h)
        if len(cells) != len(term.levels):
            raise ValueError(f"{term.name!r} has {len(term.levels)} cells but its categorical terms give {len(cells)}")
        if not cells:
            return np.zeros((n, 0))
        return np.column_stack([(lz == a) & (lh == b) for a, b in cells]).astype(float)
    (z,) = term.categorical
    numeric = [c for c in term.operands if c != z]
    labels = df[z].astype(str).to_numpy()
    x = df[numeric[0]].to_numpy(dtype=float) if numeric else np.ones(n)
    if not term.levels:
        return np.zeros((n, 0))
    return np.column_stack([x * (labels == lvl) for lvl in term.levels])


def group_covariate(spec: "ModelSpec", coef: str, df: pd.DataFrame) -> np.ndarray:
    """G05a: the covariate of the group-level coefficient ``coef`` on the rows of ``df``, brms's ``Z_m_c``: ones for the varying
    intercept; the raw column of a numeric slope (a population-level term or not, ``GroupTerm.slope_columns``); the design column
    of a transform (``I(x^2)``), a product (``x:w``) or a factor level (``z[q]``), the population-level term's own
    (``pop_term_design``). A monotonic slope has none (its covariate is ``mo(simo, Xmo)``, which depends on the simplex)."""
    if coef == "Intercept" or re.fullmatch(r"Intercept\[\d+\]", coef):   # G10: (cs(1) | g)'s per-threshold intercepts
        return np.ones(len(df))
    term = next((t for t in spec.pop_terms if coef in t.columns and t.kind != "numeric"), None)
    if term is None:
        return df[coef].to_numpy(dtype=float)
    return pop_term_design(term, df, spec.categoricals)[:, term.columns.index(coef)]


def derived_group_columns(spec: "ModelSpec") -> tuple[str, ...]:
    """G05a: the group-level coefficients whose covariate is a population-level term's design column but no column of the frame:
    a product ``x:w`` and a factor level ``z[q]`` (a transform's column is in the fitted frame already, A05), which the model
    adds to the frame under that name for Bambi (``GroupTerm.bambi_canonical`` quotes them)."""
    kinds = {c: t.kind for t in spec.pop_terms for c in t.columns}
    return tuple(dict.fromkeys(c for t in spec.group_terms for c in t.slopes if kinds.get(c) in ("interaction", "categorical")))


def _flat_pop_terms(predictors, terms, categoricals, interactions) -> tuple[PopTerm, ...]:
    """The term model of the flat description (``predictors``, ``terms``, ``categoricals``, ``interactions``)
    that the original ``ModelSpec`` constructor takes."""
    names = tuple(terms) or tuple(predictors)
    cat_names = {c.name for c in categoricals}
    inter_names = {f"{x}:{z}" for x, z in interactions}
    return tuple(pop_term(t, "categorical" if t in cat_names else "interaction" if t in inter_names else "numeric",
                          categoricals) for t in names)


class _GroupLevels(Mapping):
    """Owned immutable level tuples, with ordinary copy/pickle reconstruction."""

    __slots__ = ("_items",)

    def __init__(self, items):
        object.__setattr__(self, "_items", tuple((g, tuple(v)) for g, v in items))

    def __setattr__(self, name, value):
        raise TypeError("group levels are immutable")

    def __delattr__(self, name):
        raise TypeError("group levels are immutable")

    def __getitem__(self, key):
        for group, levels in self._items:
            if group == key:
                return levels
        raise KeyError(key)

    def __iter__(self):
        return (group for group, _ in self._items)

    def __len__(self):
        return len(self._items)

    def __reduce__(self):
        return type(self), (self._items,)

    def __repr__(self):
        return repr(dict(self))


@dataclass(frozen=True, init=False)
class ModelSpec:
    """A parsed formula. ``pop_terms`` and ``group_terms`` are the source of truth; ``predictors``, ``terms``,
    ``columns``, ``categorical_names``, ``interactions``, ``groups`` and the per-term lookups are views of them.
    ``categoricals`` carries what a categorical term needs beyond its name (reference, levels, coding) and
    ``levels_by_group`` the fitted levels of each grouping factor, both filled in once the data are seen.
    ``offset`` is the formula's ``offset()`` term, or None (docs/offset.md). ``additions`` are the response addition
    terms after ``|`` other than ``trials()`` (``weights()``, ``cens()``, ``trunc()``; B02, docs/addition-terms.md).
    ``dpars`` are the formulas of distributional parameters (B01, docs/distributional.md: brms's ``bf(y ~ x, sigma ~ z)``),
    each a ``ModelSpec`` of its own whose ``response`` is the parameter's brms name (``sigma``, ``shape``, ``phi``) and
    whose population-level terms make that parameter's linear predictor; empty for a single formula. ``monotonics`` holds
    the coding of each monotonic term's column (B03, ``mo(col)``; ``Monotonic``), in term order, known once the data are
    seen, as ``categoricals`` does for the categorical terms. ``gp_terms`` are the formula's Gaussian processes (C03,
    ``gp(x)``, ``gp(x, k = 10, c = 5/4)``; ``GaussianProcess``), in formula order, their inputs known once the data are seen:
    terms of the linear predictor that are not population-level terms (no coefficient of class ``b``, no design column).
    ``autocor`` is the formula's autocorrelation term (C04, ``ar()``, ``ma()`` or ``arma()``; ``autocor.Autocor``), or None.
    ``sar`` is its simultaneous autoregressive term (F02b, ``sar(M, type = "lag")``; ``sar.Sar``), or None.
    ``fcor`` is the formula's fixed residual covariance ``fcor(M)`` (F03a, ``fcor.Fcor``; docs/fcor.md), or None; ``car`` its
    spatial CAR term (F02a, ``car(M, gr, type)``; ``car.Car``), or None.
    ``response_columns`` (F01b) are the K columns of a response written ``cbind(y1, ..., yK)`` (brms's matrix response of the
    simplex families, ``FamilySpec.simplex``), in the order written; ``response`` is then the synthetic name of that response
    (``matrix_response_name``), which no data frame holds. Empty for a response of one column.
    ``timecor`` is its residual correlation term (F03b, ``unstr()`` or ``cosy()``; ``timecor.TimeCor``), or None."""

    formula: str
    response: str
    intercept: bool
    levels_by_group: Mapping[str, tuple[str, ...]]
    trials: str | None
    rhs: str
    categoricals: tuple[Categorical, ...]
    pop_terms: tuple[PopTerm, ...]
    group_terms: tuple[GroupTerm, ...]
    offset: Offset | None
    additions: tuple[AdditionTerm, ...]
    dpars: tuple["ModelSpec", ...]
    monotonics: tuple[Monotonic, ...]
    gp_terms: tuple[GaussianProcess, ...]
    autocor: "Autocor | None" = None
    sar: "Sar | None" = None
    fcor: "Fcor | None" = None
    car: "Car | None" = None
    response_columns: tuple[str, ...] = ()
    timecor: "TimeCor | None" = None

    def __init__(self, formula, response, predictors=(), group=None, intercept=True,
                 levels=(), trials=None, rhs="", terms=(), categoricals=(), interactions=(),
                 *, groups=None, levels_by_group=None, pop_terms=None, group_terms=None, offset=None, additions=(), dpars=(),
                 monotonics=None, gp_terms=(), autocor=None, sar=None, fcor=None, car=None, response_columns=(),
                 timecor=None):
        """Keep the original positional constructor: without ``pop_terms`` / ``group_terms`` the term model is
        built from the flat ``predictors``, ``terms``, ``categoricals``, ``interactions`` and ``group(s)``.
        Terms given as mappings (``dataclasses.asdict`` output) are rebuilt, the distributional formulas and the
        monotonic codings too; without ``monotonics`` each monotonic term's coding is its column alone (not yet seen)."""
        categoricals = tuple(c if isinstance(c, Categorical) else Categorical(**c) for c in categoricals)
        if offset is not None and not isinstance(offset, Offset):
            offset = Offset(**offset)
        additions = tuple(a if isinstance(a, AdditionTerm) else AdditionTerm(**a) for a in additions)
        dpars = tuple(d if isinstance(d, ModelSpec) else ModelSpec(**d) for d in dpars)
        if autocor is not None:                                  # C04: rebuilt from a mapping (dataclasses.asdict output)
            from autobayes.autocor import Autocor
            if not isinstance(autocor, Autocor):
                autocor = Autocor(**autocor)
        if sar is not None:                                      # F02b: likewise
            from autobayes.sar import Sar
            if not isinstance(sar, Sar):
                sar = Sar(**sar)
        if fcor is not None:                                     # F03a: likewise
            from autobayes.fcor import Fcor
            if not isinstance(fcor, Fcor):
                fcor = Fcor(**fcor)
        if car is not None:                                      # F02a: rebuilt from a mapping (dataclasses.asdict output)
            from autobayes.car import Car
            if not isinstance(car, Car):
                car = Car(**car)
        if timecor is not None:                                  # F03b: rebuilt from a mapping (dataclasses.asdict output)
            from autobayes.timecor import TimeCor
            if not isinstance(timecor, TimeCor):
                timecor = TimeCor(**timecor)
        if group_terms is not None:
            if groups is not None or group is not None:
                raise ValueError("supply group_terms or group/groups, not both")
            group_terms = tuple(t if isinstance(t, GroupTerm) else GroupTerm(**t) for t in group_terms)
        else:
            if groups is not None and group is not None:
                raise ValueError("supply group or groups, not both")
            groups = tuple(groups) if groups is not None else (() if group is None else (group,))
            group_terms = tuple(GroupTerm(g) for g in groups)
        factors = tuple(t.factor for t in group_terms)
        if len(set(factors)) != len(factors):
            raise ValueError("duplicate grouping factors")
        if pop_terms is not None:
            if predictors or terms or interactions:
                raise ValueError("supply pop_terms or predictors/terms/interactions, not both")
            pop_terms = tuple(t if isinstance(t, PopTerm) else PopTerm(**t) for t in pop_terms)
        else:
            pop_terms = _flat_pop_terms(predictors, terms, categoricals, interactions)
        if levels_by_group is not None and levels:
            raise ValueError("supply levels or levels_by_group, not both")
        if levels and len(factors) != 1:
            raise ValueError("singular levels require one grouping factor")
        level_map = ({g: tuple(levels) for g in factors} if levels_by_group is None
                     else {g: tuple(v) for g, v in levels_by_group.items()})
        if set(level_map) != set(factors):
            raise ValueError("levels_by_group must cover exactly the grouping factors")
        mo_columns = tuple(t.operands[0] for t in pop_terms if t.is_monotonic)
        if monotonics is None:
            monotonics = tuple(Monotonic(c) for c in mo_columns)
        monotonics = tuple(m if isinstance(m, Monotonic) else Monotonic(**m) for m in monotonics)
        if tuple(m.column for m in monotonics) != mo_columns:
            raise ValueError(f"monotonics must give the coding of exactly the monotonic terms' columns {list(mo_columns)}, in order")
        gp_terms = tuple(g if isinstance(g, GaussianProcess) else GaussianProcess(**g) for g in gp_terms)   # C03
        if len({g.key for g in gp_terms}) != len(gp_terms):
            raise ValueError("gp_terms must name each column once")
        values = dict(formula=formula, response=response, intercept=intercept,
                      levels_by_group=_GroupLevels((g, level_map[g]) for g in factors),
                      trials=trials, rhs=rhs, categoricals=categoricals,
                      pop_terms=pop_terms, group_terms=group_terms, offset=offset, additions=additions, dpars=dpars,
                      monotonics=monotonics, gp_terms=gp_terms, autocor=autocor, sar=sar, fcor=fcor, car=car,
                      response_columns=tuple(response_columns), timecor=timecor)   # F01b: cbind(y1, ..., yK)
        for key, value in values.items():
            object.__setattr__(self, key, value)

    def __hash__(self):
        # Preserve hashability of the frozen specification; factor metadata is ordered.
        return hash((self.formula, self.response, self.intercept,
                     tuple(self.levels_by_group[g] for g in self.groups), self.trials, self.rhs,
                     self.categoricals, self.pop_terms, self.group_terms, self.offset, self.additions)
                    + ((self.dpars,) if self.dpars else ()) + ((self.monotonics,) if self.monotonics else ())
                    + ((self.gp_terms,) if self.gp_terms else ())
                    + ((self.autocor,) if self.autocor is not None else ())
                    + ((self.sar,) if self.sar is not None else ())
                    + ((self.fcor,) if self.fcor is not None else ())
                    + ((self.car,) if self.car is not None else ())
                    + ((self.response_columns,) if self.response_columns else ())
                    + ((self.timecor,) if self.timecor is not None else ()))

    @property
    def data2_names(self) -> tuple[str, ...]:
        """The names of the ``data2`` matrices the formula's terms read (Tier F): ``sar(M, ...)``'s ``M`` (F02b), ``fcor(M)``'s
        ``M`` (F03a) and ``car(W, ...)``'s ``W`` (F02a), in that order, then each ``gr(g, cov = A)``'s ``A`` (G05b) in formula order;
        ``check_data2`` refuses any other name."""
        own = tuple(dict.fromkeys(t.cov for t in self.group_terms if t.cov is not None))
        return tuple(t.matrix for t in (self.sar, self.fcor, self.car) if t is not None) + own

    def addition(self, kind: str) -> AdditionTerm | None:
        """The addition term of ``kind`` (``"weights"``, ``"cens"``, ``"trunc"``), or None when the formula has none."""
        return next((a for a in self.additions if a.kind == kind), None)

    # -- distributional formulas (B01) ---------------------------------------------------------
    @property
    def dpar_names(self) -> tuple[str, ...]:
        """The distributional parameters that have their own formula, by brms name, in the order written."""
        return tuple(d.response for d in self.dpars)

    def dpar(self, name: str) -> "ModelSpec":
        """The formula of distributional parameter ``name`` (``KeyError`` when it has none)."""
        for d in self.dpars:
            if d.response == name:
                return d
        raise KeyError(name)

    @property
    def formulas(self) -> tuple[str, ...]:
        """Every formula as written: the response formula, then each distributional parameter's."""
        return (self.formula, *(d.formula for d in self.dpars))

    @property
    def all_categoricals(self) -> tuple[Categorical, ...]:
        """The declared categorical columns of every formula, each once (the response formula's first, then those only a
        distributional formula uses): what the fitted frame recodes."""
        out = list(self.categoricals)
        for d in self.dpars:
            out += [c for c in d.categoricals if all(c.name != o.name for o in out)]
        return tuple(out)

    @property
    def model_columns(self) -> tuple[str, ...]:
        """The data columns the population-level terms of every formula read, without repeats (``pop_columns`` of the
        response formula, then of each distributional formula)."""
        return tuple(dict.fromkeys([*self.pop_columns, *(c for d in self.dpars for c in d.pop_columns)]))

    # -- views of the term model -------------------------------------------------------------
    @property
    def terms(self) -> tuple[str, ...]:
        """Population-level term names in design order (main effects, then interactions)."""
        return tuple(t.name for t in self.pop_terms)

    @property
    def predictors(self) -> tuple[str, ...]:
        """The numeric terms."""
        return tuple(t.name for t in self.pop_terms if t.kind == "numeric")

    @property
    def interactions(self) -> tuple[tuple[str, str], ...]:
        """The operand pair of every interaction term, in term order: ``(numeric, categorical)`` for ``x:z``,
        ``(x, w)`` or ``(z, h)`` in main-effect order otherwise."""
        return tuple(t.operands for t in self.pop_terms if t.kind == "interaction")

    @property
    def pop_columns(self) -> tuple[str, ...]:
        """The data columns the population-level terms read, in formula order without repeats: the numeric and
        categorical main effects and the raw columns inside transforms (an interaction reads its main effects'
        columns), then the inputs of the Gaussian processes (C03; G09: every input and the by variable)."""
        return tuple(dict.fromkeys([*(c for t in self.pop_terms for c in t.operands),
                                    *(c for g in self.gp_terms for c in (*g.columns, *([g.by] if g.by is not None else [])))]))

    def gp(self, column: str) -> GaussianProcess:
        """The Gaussian process of ``column`` (C03; ``KeyError`` when the formula has no ``gp(column)``). G09: ``column`` is the
        process's ``key`` (its column for ``gp(x)``), or a factor by's level process's, which returns that level's process."""
        for g in self.gp_terms:
            if g.key == column:
                return g
            for part in g.parts:
                if part.key == column:
                    return part
        raise KeyError(column)

    def gp_owner(self, key: str) -> GaussianProcess:
        """G09: the Gaussian process term (of ``gp_terms``) that the process ``key`` belongs to (itself, or a factor by's term)."""
        for g in self.gp_terms:
            if key == g.key or any(part.key == key for part in g.parts):
                return g
        raise KeyError(key)

    @property
    def gp_processes(self) -> tuple[GaussianProcess, ...]:
        """G09: every process with parameters of its own, in formula order (a factor by's per level, in level order)."""
        return tuple(p for g in self.gp_terms for p in g.subprocesses)

    @property
    def transform_terms(self) -> tuple[PopTerm, ...]:
        """The in-formula transform terms (A05), in formula order."""
        return tuple(t for t in self.pop_terms if t.kind == "transform")

    @property
    def expression_terms(self) -> tuple[PopTerm, ...]:
        """G04: the design columns of the in-formula expressions beyond A05's forms (``PopTerm.basis``), in formula order."""
        return tuple(t for t in self.pop_terms if t.basis is not None)

    # -- monotonic terms (B03) -------------------------------------------------------------
    @property
    def mo_terms(self) -> tuple[PopTerm, ...]:
        """The monotonic terms ``mo(col)`` (B03), in formula order: population-level terms with no design column."""
        return tuple(t for t in self.pop_terms if t.is_monotonic)

    def monotonic(self, column: str) -> Monotonic:
        """The coding of the monotonic term of ``column`` (``KeyError`` when the formula has no ``mo(column)``)."""
        for m in self.monotonics:
            if m.column == column:
                return m
        raise KeyError(column)

    # -- measurement-error and missing-value terms (C06) ------------------------------------
    @property
    def me_terms(self) -> tuple[PopTerm, ...]:
        """The measurement-error terms ``me(x, sdx)`` (C06), in formula order: population-level terms with no design column."""
        return tuple(t for t in self.pop_terms if t.kind == "measurement_error")

    @property
    def mi_terms(self) -> tuple[PopTerm, ...]:
        """The missing-value terms ``mi(col)`` (C06), in formula order: population-level terms with no design column."""
        return tuple(t for t in self.pop_terms if t.kind == "missing")

    @property
    def sp_terms(self) -> tuple[PopTerm, ...]:
        """G10: the special products (``mo(ord):x``, ``mo(ord, id = "a")``, ``me(x, sdx):w``; special_terms.SpecialProduct), in
        formula order: population-level terms with no design column whose coefficient is one of brms's ``bsp``."""
        return tuple(t for t in self.pop_terms if t.kind == "special_product")

    @property
    def has_category_specific(self) -> bool:
        """Whether each threshold has its own linear predictor (brms's ``mucs``): a ``cs()`` term (D04) or a ``(cs(1) | g)`` term
        (G10)."""
        return bool(self.cs_terms) or any(t.thresholds for t in self.group_terms)

    @property
    def cs_terms(self) -> tuple[PopTerm, ...]:
        """The category-specific terms ``cs(col)`` (D04), in formula order: population-level terms with no design column and
        one coefficient per threshold (brms's ``bcs``; its ``Xcs`` columns in this order)."""
        return tuple(t for t in self.pop_terms if t.kind == "category_specific")

    @property
    def missing_columns(self) -> tuple[str, ...]:
        """The columns whose missing values are parameters of this formula's model (C06): the response's under ``| mi()``,
        then each ``mi(col)`` term's column, in formula order without repeats."""
        own = (self.response,) if self.addition("mi") is not None else ()
        return tuple(dict.fromkeys([*own, *(t.operands[0] for t in self.mi_terms)]))

    @property
    def bambi_terms(self) -> tuple[PopTerm, ...]:
        """The population-level terms Bambi builds: all but the special ones (``mo()``, B03; ``me()``, ``mi()``, C06), which this
        library adds to the graph."""
        return tuple(t for t in self.pop_terms if not t.is_special)

    @property
    def coefficient_labels(self) -> tuple[str, ...]:
        """brms's class ``b`` of this formula, one label per coefficient in term order: each design column (``columns``) and
        each special term by its name (``mo(ord)``, B03; ``me(x, sdx)``, ``mi(col)``, C06; brms's ``bsp``), which has a
        coefficient but no design column."""
        return tuple(label for t in self.pop_terms for label in (t.columns if not t.is_special else (t.name,)))

    @property
    def groups(self) -> tuple[str, ...]:
        """Grouping factors in formula order."""
        return tuple(t.factor for t in self.group_terms)

    def pop_term(self, name: str) -> PopTerm:
        for t in self.pop_terms:
            if t.name == name:
                return t
        raise KeyError(name)

    def group_term_of(self, factor: str) -> GroupTerm:
        for t in self.group_terms:
            if t.factor == factor:
                return t
        raise KeyError(factor)

    @property
    def group_coefficients(self) -> tuple[tuple[str, str], ...]:
        """``(factor, coefficient)`` per group-level coefficient in formula order: the keys of
        ``Design.group_blocks`` and ``Model.group_coefficient_names``."""
        return tuple((t.factor, coef) for t in self.group_terms for coef in t.coefs)

    @property
    def has_slopes(self) -> bool:
        """Whether any group-level term has a varying slope."""
        return any(t.slopes for t in self.group_terms)

    @property
    def correlated_terms(self) -> tuple[GroupTerm, ...]:
        """The group-level terms whose coefficients share a correlation matrix, ``(1 + x | g)`` (A02), in formula order."""
        return tuple(t for t in self.group_terms if t.has_correlation)

    @property
    def bambi_group_terms(self) -> tuple[GroupTerm, ...]:
        """The group-level terms Bambi builds: all but the multi-membership and ``by`` terms (D08), which the model adds to
        the linear predictor itself."""
        return tuple(t for t in self.group_terms if not t.custom)

    @property
    def custom_group_terms(self) -> tuple[GroupTerm, ...]:
        """The group-level terms the model builds itself (D08): ``(1 | mm(g, g2, ...))`` and ``(1 | gr(g, by = gby))``."""
        return tuple(t for t in self.group_terms if t.custom)

    @property
    def shared_ids(self) -> tuple["SharedId", ...]:
        """D08: each correlation ID the response formula shares with distributional formulas, ``(1 + x |p| g)`` and
        ``sigma ~ (1 |p| g)``: one group of brms (one ``sd``, ``z``, ``L``) whose coefficients are the response formula's
        term's, then each distributional formula's, in the order of the list. Empty without one."""
        out = []
        for t in self.group_terms:
            if t.id is None or not self.dpars:                # a distributional formula's own spec lists none: its ID is the response's
                continue
            coefs = [("", c) for c in t.coefs]
            coefs += [(d.response, c) for d in self.dpars for u in d.group_terms if u.id == t.id for c in u.coefs]
            out.append(SharedId(t.id, t.factor, tuple(coefs)))
        return tuple(out)

    def shared_id_of(self, factor: str) -> "SharedId | None":
        """The shared correlation ID of ``factor`` (D08), or None."""
        return next((s for s in self.shared_ids if s.factor == factor), None)

    @property
    def has_group(self) -> bool:
        return bool(self.group_terms)

    @property
    def group(self) -> str | None:
        if len(self.groups) > 1:
            raise ValueError("group is ambiguous with multiple grouping factors; use groups")
        return self.groups[0] if self.groups else None

    @property
    def levels(self) -> tuple[str, ...]:
        if len(self.groups) > 1:
            raise ValueError("levels is ambiguous with multiple grouping factors; use levels_by_group")
        return self.levels_by_group[self.groups[0]] if self.groups else ()

    @property
    def group_term(self) -> str:
        """Bambi's name of the single varying intercept, ``1|g``."""
        if self.group is None:
            raise ValueError("this model has no group-level term")
        return f"1|{self.group}"

    @property
    def categorical_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.pop_terms if t.kind == "categorical")

    def categorical(self, name: str) -> Categorical:
        return _find_categorical(self.categoricals, name)

    @property
    def interaction_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.pop_terms if t.kind == "interaction")

    def interaction_of(self, term: str) -> tuple[str, str]:
        """The operands of an interaction term (``(numeric, categorical)`` for ``x:z``); ``KeyError`` for any other name."""
        t = self.pop_term(term)
        if t.kind != "interaction":
            raise KeyError(term)
        return t.operands

    def is_vector_term(self, term: str) -> bool:
        """A categorical or interaction term: coefficient levels given by levels_of."""
        return any(t.name == term and t.is_vector for t in self.pop_terms)

    def levels_of(self, term: str) -> tuple[str, ...]:
        """Coefficient levels of a vector-valued term: a categorical term's coefficient levels, the non-reference
        levels of an interaction's categorical side, or the cells ``"l, m"`` of a categorical-by-categorical
        interaction. ``()`` for a scalar term."""
        return next((t.levels for t in self.pop_terms if t.name == term), ())

    def term_columns(self, term: str) -> tuple[str, ...]:
        """Design-column labels of one term, Bambi/formulae's own: ``x``; ``z[l]``; ``x:z[l]``; ``x:w``; ``z[l]:h[m]``."""
        return next((t.columns for t in self.pop_terms if t.name == term), (term,))

    @property
    def columns(self) -> tuple[str, ...]:
        """Design-column labels in design order: the terms' columns, one after another (a categorical
        term expanded into ``z[level]`` dummies, reference omitted; an interaction into ``x:z[level]``,
        ``x:w`` or ``z[l]:h[m]``)."""
        return tuple(col for t in self.pop_terms for col in t.columns)

    @property
    def column_terms(self) -> tuple[tuple[str, str, int | None], ...]:
        """``(column label, term, index within the term or None for a numeric term)`` per column (a special term, ``mo()``,
        ``me()`` or ``mi()``, has none)."""
        out: list[tuple[str, str, int | None]] = []
        for t in self.pop_terms:
            if t.is_special:
                continue
            if t.levels:
                out.extend((col, t.name, j) for j, col in enumerate(t.columns))
            else:
                out.append((t.name, t.name, None))
        return tuple(out)

    @property
    def canonical_formula(self) -> str:
        """The formula as expanded: main effects, then interactions (``numeric:categorical``; otherwise the two
        operands in main-effect order), then the offset and the group terms; on the left, ``trials()`` first and the
        other addition terms in the order written."""
        extra = ([f"trials({self.trials})"] if self.trials is not None else []) + [a.term for a in self.additions]
        response = f"cbind({', '.join(self.response_columns)})" if self.response_columns else self.response   # F01b
        lhs = response if not extra else f"{response} | {' + '.join(extra)}"
        return f"{lhs} ~ {self.rhs}"

    @property
    def bambi_formula(self) -> str:
        """What is handed to Bambi: the canonical right-hand side rebuilt term by term; brms's ``k | trials(n)``
        becomes Bambi's ``p(k, n)``, ``(1 + x || g)`` becomes ``(1 + x | g)``, which Bambi (formulae has no
        ``||``) builds as the independent terms ``1|g`` and ``x|g``, a derived factor ``g:h`` appears under its
        column name, ``(1 | g_h)``, and a transform term under its own name in backticks, the evaluated column
        the fitted frame carries; ``Model._extract_design`` verifies all of that. The other addition terms never reach
        Bambi's formula: they act on the likelihood (``likelihoods.addition_family``)."""
        if self.trials is None:
            return f"{self.response} ~ {self.bambi_rhs}"
        return f"p({self.response}, {self.trials}) ~ {self.bambi_rhs}"

    @property
    def bambi_rhs(self) -> str:
        """The right-hand side of ``bambi_formula``, rebuilt term by term; a distributional formula (B01) is handed to Bambi
        as ``<parameter> ~ <bambi_rhs>`` under Bambi's name for the parameter (``alpha`` for brms's ``shape``). A monotonic
        term (B03) is not handed to Bambi: the model adds it to the linear predictor Bambi builds."""
        parts = ([] if self.intercept else ["0"]) + [t.bambi_name for t in self.bambi_terms]
        parts += ([self.offset.bambi_term] if self.offset is not None else []) + [t.bambi_canonical for t in self.bambi_group_terms]
        return " + ".join(parts) if parts else "1"

    @property
    def bambi_population_formula(self) -> str:
        """G11 (docs/scaling.md): ``bambi_formula`` without its group-level terms, which is what Bambi is handed: the model adds
        each group-level coefficient to Bambi's component from its level codes (``group_index.IndexGroupTerm``)."""
        lhs = self.response if self.trials is None else f"p({self.response}, {self.trials})"
        return f"{lhs} ~ {self.bambi_population_rhs}"

    @property
    def bambi_population_rhs(self) -> str:
        """G11: ``bambi_rhs`` without its group-level terms."""
        parts = ([] if self.intercept else ["0"]) + [t.bambi_name for t in self.bambi_terms]
        parts += [self.offset.bambi_term] if self.offset is not None else []
        return " + ".join(parts) if parts else "1"


# -- Tier F: brms's data2, the matrices a formula's terms read by name ----------------------------------------------------
DATA2_UNIVARIATE = ("data2 is read by a SAR term sar(M, type = ...), a fixed residual covariance fcor(M) or a CAR term car(W, gr = "
                    "...), which a non-linear or multivariate model does not take (docs/spatial-sar.md, docs/fcor.md, "
                    "docs/spatial-car.md, divergences D141, D143, D144)")


def data2_mapping(data2) -> None:
    """``data2`` is None or a mapping from a matrix's name to the matrix (brms's ``data2 = list(M = ...)``)."""
    if data2 is not None and not isinstance(data2, Mapping):
        raise FormulaError(f"data2 must be a mapping from a matrix's name to the matrix, got {type(data2).__name__}")


def check_data2(spec, data2) -> None:
    """``data2`` holds exactly the matrices the formula's terms read (``ModelSpec.data2_names``: ``sar(M, ...)``'s M, F02b,
    ``fcor(M)``'s M, F03a, and ``car(W, ...)``'s W, F02a), keyed by name: an entry no term reads is refused rather than ignored
    (brms ignores it). Each term reads and checks its own matrix (``sar.sar_design``, ``fcor.fcor_design``, ``car.car_layout``)."""
    data2_mapping(data2)
    unread = sorted(str(k) for k in (data2 or {}) if k not in spec.data2_names)
    if unread:
        raise FormulaError(f"data2 holds {unread}, which no term of the formula reads (data2 is read by sar(M, ...), fcor(M) and "
                           "car(W, ...) here; docs/spatial-sar.md, docs/fcor.md, docs/spatial-car.md); a group-level term "
                           "gr(g, cov = A) reads its known covariance A from data2 too (docs/gr-cov-dist.md)")


def _split_top_level(rhs: str, sep: str = "+") -> list[str]:
    """Split on ``sep`` outside parentheses."""
    parts, depth, buf = [], 0, []
    for ch in rhs:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise FormulaError(f"unbalanced parentheses in {rhs!r}")
        if ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if depth != 0:
        raise FormulaError(f"unbalanced parentheses in {rhs!r}")
    parts.append("".join(buf).strip())
    return parts


def _refuse_r_construct(piece: str) -> None:
    """F08 (docs/syntax-fixes.md): R's formula operators and brms's reserved names that this grammar does not read, each refused
    naming it rather than as a column name or an interaction: ``.``, backticks, brms's ``Intercept``, ``::`` and ``%in%`` (G03 reads
    ``^``, term_algebra)."""
    if piece == ".":
        raise FormulaError("'.': R's '.' (every column of the data not otherwise in the formula) is not supported; name the predictors")
    if "`" in piece:
        inner = piece.strip("`")
        hint = (f"; {inner!r} is a column name as it stands: write it without the backticks" if re.fullmatch(_IDENT, inner)
                else "; rename the column to a name of letters, digits, '.' and '_'")
        raise FormulaError(f"{piece!r}: backtick-quoted names are not supported{hint}")
    if piece == "Intercept":
        raise FormulaError(
            "'Intercept': brms's reserved term 'Intercept' (y ~ 0 + Intercept + x: the intercept as an ordinary coefficient of class "
            "b, with b's prior and an uncentred design) is not supported; write 'y ~ 1 + x', with center_predictors=False for an "
            "uncentred design (the intercept then keeps its own prior class)")
    if "::" in piece:
        raise FormulaError(f"{piece!r}: R's namespace operator '::' (a function of another package, such as a spline basis) is not "
                           "supported in a formula; compute the columns in the data frame and name them")
    om = re.search(r"%[^%\s]*%", piece)
    if om:
        raise FormulaError(f"{piece!r}: R's operator {om.group(0)} is not supported in a formula" +
                           ("; nesting x %in% f is R's interaction x:f: write that (docs/term-algebra.md)"
                            if om.group(0) == "%in%" else ""))


def _group_piece_parts(piece: str) -> tuple[str, str, str | None, str] | None:
    """F08: ``(inner, bars, ID, grouping)`` of a group-level piece as written, for the advice of a slope-only term's refusal."""
    gm = _GROUP_RE.match(piece)
    if gm is None:
        return None
    inner, bars, rest = gm.group(1).strip(), gm.group(2), gm.group(3).strip()
    term_id, grouping = (p.strip() for p in rest.split("|", 1)) if "|" in rest else (None, rest)
    return inner, bars, term_id, grouping


def _slope_only_refusal(piece: str, slopes: list[str], factor: str, term_id: str, siblings: tuple[str, ...]) -> FormulaError:
    """The refusal of a group-level term without its varying intercept that carries a correlation ID, ``(0 + z |p| g)`` (G05a takes
    such a term without an ID), with the advice that gives brms's model (F08): sharing its ID with a term of ``g`` that has the
    intercept, brms's one correlated block, ``(1 + x + z | g)``."""
    others = [p for p in (_group_piece_parts(x) for x in siblings if x != piece) if p is not None and p[3] == factor]
    tokens = [[t.strip() for t in _split_top_level(p[0])] for p in others]
    with_intercept = [(p, t) for p, t in zip(others, tokens) if "1" in t or "0" not in t]
    what = f"{piece!r}: '0' removes the varying intercept of {factor!r}"
    if any(p[2] == term_id for p, _ in with_intercept):
        p, t = next((p, t) for p, t in with_intercept if p[2] == term_id)
        block = " + ".join(["1", *(x for x in t if x not in ("0", "1")), *slopes])
        return FormulaError(f"{what}; brms reads the terms of {factor!r} that share the correlation ID {term_id!r} as one block of "
                            f"correlated coefficients, which is one term here: write '({block} | {factor})' (docs/varying-slopes.md)")
    return FormulaError(f"{what}: a term without the varying intercept is not supported with a correlation ID ({term_id!r}); write "
                        f"'(1 + {' + '.join(slopes)} |{term_id}| {factor})' (docs/multi-membership-and-by.md, divergence D106)")


def _gr_option(name: str, value: str, piece: str) -> str | bool:
    """F08: brms's gr() options offered as the spellings they are: ``cor = FALSE`` (``||``) and ``id = "p"`` (``|p|``)."""
    if name == "cor":
        if value not in ("TRUE", "FALSE"):
            raise FormulaError(f"{piece!r}: gr()'s cor = takes TRUE or FALSE, got {value!r}")
        return value == "TRUE"
    im = re.fullmatch(rf"(['\"])({_IDENT})\1", value)
    if im is None:
        raise FormulaError(f"{piece!r}: gr()'s id = takes a quoted name, id = \"p\" (brms's |p|), got {value!r}")
    return im.group(2)


def _parse_group_term(inner: str, bars: str, factor: str, piece: str, response: str, trials: str | None,
                      siblings: tuple[str, ...] = ()) -> list[GroupTerm]:
    """The ``GroupTerm``s of one ``(inner | factor)`` or ``(inner || factor)`` piece: the varying intercept
    ``(1 | g)`` (``(1 || g)`` is the same term, one coefficient having nothing to correlate with), the
    independent varying intercept and numeric slopes ``(1 + x [+ w ...] || g)`` (A01), or the correlated ones
    ``(1 + x [+ w ...] | g)`` (A02, an LKJ prior on their correlation matrix). The factor is a column ``g``,
    the derived factor ``g:h`` (the observed combinations of two columns: one term) or brms's nesting shorthand
    ``g/h`` (``(1 | g) + (1 | g:h)``: two terms, in that order). Everything else brms accepts here is refused
    with a message naming the construct. Whether a slope is a numeric population-level term of the formula is
    checked by ``parse_formula`` once every term is read.

    D08: brms's correlation ID ``(1 + x |p| g)`` (``id``), the multi-membership term ``(1 | mm(g, g2, weights = cbind(w1,
    w2)))`` and ``(1 | gr(g, by = gby))``, each in the subset docs/multi-membership-and-by.md describes (divergences
    D104-D106); ``gr(g)`` alone is ``g``.

    F08 (docs/syntax-fixes.md): the intercept is implied as in brms, ``(x | g)`` is ``(1 + x | g)`` and ``(x || g)`` is ``(1 + x ||
    g)``; ``gr(g, cor = FALSE)`` is ``||`` and ``gr(g, id = "p")`` is ``|p|``. ``siblings`` are the formula's other pieces, for the
    advice of a slope-only term's refusal (``_slope_only_refusal``).

    G05a (docs/group-term-syntax.md): the slopes alone, ``(0 + x | g)`` and ``(x - 1 | g)``; a slope may be a column, a factor, an
    A05 transform, a product ``x:w`` or ``mo(col)`` (``_group_slope``); three columns combine, ``g:h:f2`` and ``g/h/f2`` (``(1 | g) +
    (1 | g:h) + (1 | g:h:f2)``). The terms of one factor are merged by ``_merge_factor_terms``.

    G05b (docs/gr-cov-dist.md): ``gr(g, cov = A)`` (the name of a matrix in ``data2``) and ``gr(g, dist = "student")``, with or
    without slopes, ``|`` or ``||``; ``dist = "gaussian"`` is brms's default and the plain term. Two of ``by``, ``cov`` and
    ``dist`` in one term, and ``cov`` or ``dist`` with a correlation ID, are refused (divergence D186); so are, in these terms,
    the slopes alone and slopes other than numeric columns (``_resolve_group_slopes``)."""
    term_id = None
    if "|" in factor:                                            # D08: brms's correlation ID, (1 + x |p| g)
        term_id, factor = (p.strip() for p in factor.split("|", 1))
        if bars == "||":
            raise FormulaError(f"{piece!r}: a correlation ID is written '(1 + x |{term_id}| g)'; '||' with an ID is not brms "
                               "syntax ('Invalid syntax used in group-level terms')")
        if not re.fullmatch(_IDENT, term_id) or "|" in factor:
            raise FormulaError(f"{piece!r}: a correlation ID is a name between two bars, '(1 + x |p| g)'")
        if "(" in factor:
            raise FormulaError(f"{piece!r}: a correlation ID with mm() or gr() is not supported; the ID's grouping "
                               "factor is a column (docs/multi-membership-and-by.md, divergence D106)")
    if re.match(r"mm\s*\(", factor):                              # D08: brms's multi-membership grouping
        return [_parse_mm_term(inner, bars, factor, piece, response, trials)]
    by = cov = dist = None
    gm = re.fullmatch(r"gr\s*\((.*)\)", factor, re.S)
    if gm:                                                       # D08: brms's gr(g) and gr(g, by = gby); its other options refused
        args = [a.strip() for a in _split_top_level(gm.group(1), ",")]
        named = {}
        for a in args[1:]:
            na = re.fullmatch(rf"({_IDENT})\s*=\s*(.+)", a, re.S)
            if not na:
                raise FormulaError(f"{piece!r}: gr() takes the grouping column and by = <column> here (docs/multi-membership-and-by.md)")
            named[na.group(1)] = na.group(2).strip()
        other = [k for k in named if k not in ("by", "cor", "id", "cov", "dist")]
        if other or not args or not re.fullmatch(_IDENT, args[0]):
            raise FormulaError(
                f"{piece!r}: brms's gr() options {other or ''} are not supported; gr() takes one grouping column, by = <column>, "
                "cor = FALSE (brms's '||'), id = \"p\" (brms's '|p|'), cov = <a matrix in data2> and dist = \"student\" here; a "
                "grouping expression is not offered (docs/multi-membership-and-by.md, docs/gr-cov-dist.md, divergences D105, D186)"
            )
        if "cov" in named:                                       # G05b: brms's gr(g, cov = A), A a matrix in data2
            cov = named["cov"]
            if not re.fullmatch(_IDENT, cov):
                raise FormulaError(f"{piece!r}: gr()'s cov = takes the name of a matrix in data2, cov = A (data2={{'A': ...}}), got {cov!r}")
        if "dist" in named:                                      # G05b: brms's gr(g, dist = "student"); "gaussian" is the default
            dm = re.fullmatch(r"(['\"])(\w+)\1", named["dist"])
            if dm is None or dm.group(2) not in GROUP_DISTRIBUTIONS:
                raise FormulaError(f"{piece!r}: gr()'s dist = takes \"gaussian\" or \"student\" (brms: 'arg' should be one of "
                                   f"\"gaussian\", \"student\"), got {named['dist']!r}")
            dist = dm.group(2) if dm.group(2) == "student" else None   # "gaussian" is brms's default: the plain term
        if named.get("cor") is not None and not _gr_option("cor", named["cor"], piece):   # F08: gr(g, cor = FALSE) is '||'
            bars = "||"
        elif named.get("cor") is not None and bars == "||":
            raise FormulaError(f"{piece!r}: '||' leaves the coefficients uncorrelated and gr()'s cor = TRUE correlates them; write one")
        if "id" in named:                                        # F08: gr(g, id = "p") is '|p|' ('|p| gr(...)' is refused above)
            if bars == "||":
                raise FormulaError(f"{piece!r}: a correlation ID is written '(1 + x |p| g)'; '||' with an ID is not brms syntax ('Invalid "
                                   "syntax used in group-level terms')")
            term_id = _gr_option("id", named["id"], piece)
        factor = args[0]
        if "by" in named:
            by = named["by"]
            if not re.fullmatch(_IDENT, by):
                raise FormulaError(f"{piece!r}: by = takes a column name here, got {by!r}")
            if by == factor:
                raise FormulaError(f"{piece!r}: the grouping column {factor!r} cannot be its own by column")
            if by in (response, trials):
                raise FormulaError(f"{piece!r}: the {'response' if by == response else 'trials column'} {by!r} cannot be the by column")
            if term_id is not None:
                raise FormulaError(f"{piece!r}: a correlation ID with gr(by = ) is not supported (divergence D106)")
        given = [k for k, v in (("by", by), ("cov", cov), ("dist", dist)) if v is not None]
        if len(given) > 1:                                       # G05b: brms takes them together; no frozen case verifies the pair
            raise FormulaError(f"{piece!r}: gr()'s {' and '.join(given)} together are not supported: no frozen "
                               "brms case verifies the combination; one of them per term is offered (docs/gr-cov-dist.md, "
                               "divergence D186)")
        if given and given != ["by"] and term_id is not None:
            raise FormulaError(f"{piece!r}: a correlation ID with gr({given[0]} = ) is not supported: no frozen brms case verifies "
                               "it (docs/gr-cov-dist.md, divergence D186)")
    if "(" in factor:
        raise FormulaError(f"{piece!r}: transformed grouping factors are not supported; use a column name")
    if "/" in factor and ":" in factor:
        raise FormulaError(
            f"{piece!r}: mixing '/' and ':' in a grouping factor ({factor!r}) is not supported; write the "
            "group terms out, '(1 | g) + (1 | g:h)'"
        )
    sep = "/" if "/" in factor else ":" if ":" in factor else None
    operands = [p.strip() for p in factor.split(sep)] if sep else [factor]
    if len(operands) > GROUPING_COLUMNS_MAX:                     # G05a: three columns, g:h:f2 and g/h/f2, are verified
        raise FormulaError(
            f"{piece!r}: at most {GROUPING_COLUMNS_MAX} columns can be combined in a grouping factor ({factor!r} names "
            f"{len(operands)} columns): no frozen case verifies more (docs/group-term-syntax.md, divergence D183)"
        )
    for p in operands:
        if not re.fullmatch(_IDENT, p):
            raise FormulaError(f"{piece!r}: {p!r} is not a column name" if sep else f"{piece!r}: grouping factor must be a single column name")
    if len(set(operands)) != len(operands):
        raise FormulaError(f"{piece!r}: a grouping factor cannot be combined with itself ({factor!r})")
    combined = ":".join(operands)                                   # the derived factor as the term model spells it
    # (1 | g/h) is (1 | g) + (1 | g:h), and (1 | g/h/f2) is (1 | g) + (1 | g:h) + (1 | g:h:f2) (G05a), as brms expands them
    factors = [":".join(operands[:k]) for k in range(1, len(operands) + 1)] if sep == "/" else [combined]
    minus = _split_top_level(inner, "-")
    if len(minus) > 1:                                          # F08: R's '- 1' inside a group term, (x - 1 | g)
        if any(not re.fullmatch(r"\s*1\s*", m) for m in minus[1:]) or not minus[0]:
            raise FormulaError(f"{piece!r}: '-' inside a group term removes only the varying intercept, '- 1' (brms's (0 + x | g))")
        inner = " + ".join([minus[0], "0"])
    tokens = [t.strip() for t in _split_top_level(inner)]
    if any(t == "" for t in tokens):
        raise FormulaError(f"{piece!r}: empty term inside the group term")
    if any(_CS_RE.match(t) for t in tokens):                    # G10: brms's (cs(1) | g), per-threshold varying intercepts
        if (len(tokens) != 1 or not re.fullmatch(r"cs\(\s*1\s*\)", tokens[0]) or bars != "|" or sep is not None
                or any(v is not None for v in (by, cov, dist, term_id))):
            raise FormulaError(f"{piece!r}: a category-specific group-level term is offered as (cs(1) | g), the per-threshold "
                               "intercepts of one grouping column, correlated; category-specific slopes, '||', gr() options, IDs and "
                               "combined factors are not supported (docs/special-term-ext.md, divergence D89)")
        return [GroupTerm(factor, ("Intercept",), correlated=True, thresholds=True)]
    if "0" not in tokens and "1" not in tokens:                 # F08: the intercept is implied, as in brms: (x | g) is (1 + x | g)
        tokens = ["1", *tokens]
    slopes = [_group_slope(t, piece, bars, factor, operands, response, trials) for t in tokens if t not in ("0", "1")]
    keys = [frozenset(s.split(":")) if ":" in s else s for s in slopes]   # x:w and w:x are one product
    duplicated = [s for s, k in zip(slopes, keys) if keys.count(k) > 1]
    if duplicated:
        raise FormulaError(f"{piece!r}: duplicated varying slope {duplicated[0]!r}")
    if "0" in tokens:
        if not slopes:
            raise FormulaError(
                f"{piece!r}: '0' removes the varying intercept and leaves no group-level coefficient; a group term is "
                f"'(1 | {factor})', or '(1 + x || {factor})' for varying slopes"
            )
        if "1" in tokens:
            raise FormulaError(f"{piece!r}: '0' removes the varying intercept and '1' adds it; write one of them")
        if term_id is not None:                                 # G05a: slopes alone are taken, but not with a correlation ID
            raise _slope_only_refusal(piece, slopes, factor, term_id, siblings)
    if tokens.count("1") > 1:
        raise FormulaError(f"{piece!r}: '1' appears more than once in the group term")
    if (by is not None or term_id is not None) and sep is not None:
        raise FormulaError(f"{piece!r}: {'gr(by = )' if by is not None else 'a correlation ID'} with a combined grouping factor "
                           f"({factor!r}) is not supported (docs/multi-membership-and-by.md)")
    if by is not None and slopes:
        raise FormulaError(
            f"{piece!r}: varying slopes with gr(by = ) are not supported: brms gives each level of {by!r} its own "
            "SD of every coefficient and, with '|', its own correlation matrix, which no frozen case verifies; "
            f"'(1 | gr({factor}, by = {by}))' is offered (docs/multi-membership-and-by.md, divergence D105)"
        )
    if not slopes:
        return [GroupTerm(f, ("Intercept",), correlated=True, by=by, id=term_id, cov=cov, dist=dist) for f in factors]
    # '|' is brms's correlated form (A02): the intercept and slope(s) share a correlation matrix under an LKJ prior;
    # '||' the independent form (A01). '(1 + x | g/h)' gives '(1 + x | g) + (1 + x | g:h)', both correlated, as brms.
    # G05a: '(0 + x | g)' (and R's '(x - 1 | g)') lets the slopes alone vary, brms's term without the varying intercept.
    coefs = (*(("Intercept",) if "0" not in tokens else ()), *slopes)
    # G05b: gr(cov = ) and gr(dist = "student") take slopes, '|' and '||' alike (docs/gr-cov-dist.md)
    return [GroupTerm(f, coefs, correlated=(bars == "|"), id=term_id, cov=cov, dist=dist) for f in factors]


GROUPING_COLUMNS_MAX = 3   # G05a: the most columns a grouping factor combines (g:h:f2, g/h/f2), as the frozen cases verify
GROUP_SLOPES = ("a varying slope is a numeric column, a factor declared categorical, a population-level transform (log(col), "
                "exp(col), sqrt(col), I(col^k), I(col * k), I(col + k), I(col - k)), a product of two numeric columns x:w or a "
                "monotonic term mo(col) (docs/group-term-syntax.md)")


def _group_slope(s: str, piece: str, bars: str, factor: str, operands, response: str, trials: str | None) -> str:
    """G05a: one varying slope as written inside a group term, in its canonical spelling: a column name, an A05 transform
    (``I(x^2)``), a product of two columns (``x:w``) or a monotonic term (``mo(ord)``); every other term is refused naming it.
    Which of them are population-level terms of the formula (all but a plain column must be) is checked once the formula is
    read (``_resolve_group_slopes``)."""
    if _OFFSET_RE.match(s):
        raise FormulaError(
            f"{piece!r}: offset() cannot be placed inside a group term; write it as a population-level term, "
            f"'{response} ~ ... + {s} + (1 {bars} {factor})'"
        )
    if _MMC_RE.match(s):                                         # G05b: brms's mmc() belongs to a multi-membership term
        raise FormulaError(f"{piece!r}: mmc() is only supported in multi-membership terms, (1 + {s} | mm(g, g2)), as in brms "
                           "('mmc' is only supported in multi-membership terms; docs/gr-cov-dist.md)")
    mo = _MO_RE.match(s)
    if mo:
        inner = mo.group(1).strip()
        if not re.fullmatch(_IDENT, inner):
            raise FormulaError(f"{piece!r}: {s!r}: mo() takes one column name here (docs/monotonic.md)")
        return f"mo({inner})"
    if _ME_RE.match(s) or _MI_RE.match(s):                       # C06
        which = ("a measurement-error term", "D73") if _ME_RE.match(s) else ("a missing-value term", "D72")
        raise FormulaError(
            f"{piece!r}: {which[0]} cannot vary by {factor!r}: brms's '(1 + {s} {bars} {factor})' gives every "
            f"level its own coefficient of it, which is not verified here (docs/missing-and-measurement-error.md, divergence "
            f"{which[1]}); keep {s} as a population-level term"
        )
    if "(" in s or ")" in s:
        tr = parse_transform(s)
        if tr is None:
            raise FormulaError(f"{piece!r}: function calls and transformations inside a group term are not supported ({s!r}); "
                               f"{GROUP_SLOPES}; transform the column in the data frame instead.")
        return tr.term
    if len(_split_top_level(s, "*")) > 1:
        raise FormulaError(f"{piece!r}: '*' inside a group term is not supported: an interaction cannot be a varying slope "
                           f"as {s!r}; write its terms out, '1 + x + w + x:w' ({GROUP_SLOPES})")
    parts = [p.strip() for p in _split_top_level(s, ":")]
    for p in parts:
        if not re.fullmatch(_IDENT, p):
            raise FormulaError(f"{piece!r}: {p!r} is not a column name")
        if p in operands:
            raise FormulaError(f"{piece!r}: the grouping factor {p!r} cannot also be a varying slope")
        if p == response:
            raise FormulaError(f"{piece!r}: the response {response!r} cannot be a varying slope")
        if trials is not None and p == trials:
            raise FormulaError(f"{piece!r}: the trials column {trials!r} cannot be a varying slope")
    if len(parts) > 2 or (len(parts) == 2 and parts[0] == parts[1]):
        raise FormulaError(f"{piece!r}: {s!r}: an interaction varying slope is a product of two different columns, x:w "
                           f"({GROUP_SLOPES})")
    return ":".join(parts)


def _merge_factor_terms(group_terms: list[GroupTerm], pieces: list[str], formula: str) -> tuple[list[GroupTerm], list[str]]:
    """G05a: the terms of a factor written more than once, ``(1 | g) + (0 + x | g)``, as one term of the factor. brms gives each
    term its own group ID, with its own SDs and no correlation with the factor's other terms: a factor whose terms each have one
    coefficient or are written with ``||`` is therefore the term of all their coefficients without a correlation, ``blocks``
    recording the terms as written (brms's IDs, in formula order). Refused, naming the construct: a coefficient in two terms of
    the factor (``(1 | g) + (1 | g)``, ``(1 | g) + (1 | g/h)``), a term of several correlated coefficients next to another term of
    its factor (brms's correlation within one ID only), and a correlation ID, ``mm()`` or ``gr(by = )`` in such a factor (D183)."""
    order: dict[str, list[tuple[GroupTerm, str]]] = {}
    for t, p in zip(group_terms, pieces):
        order.setdefault(t.factor, []).append((t, p))
    out_terms, out_pieces = [], []
    for factor, items in order.items():
        if len(items) == 1:
            out_terms.append(items[0][0])
            out_pieces.append(items[0][1])
            continue
        seen: dict[str, str] = {}
        for t, p in items:
            for c in t.coefs:
                if c in seen:
                    slash = next((q for q in (seen[c], p) if "/" in _GROUP_RE.match(q).group(3)), None)
                    hint = ""
                    if slash is not None:
                        parts = [x.strip() for x in _GROUP_RE.match(slash).group(3).split("/")]
                        hint = f" ('{slash}' expands to '" + " + ".join(f"(1 | {':'.join(parts[:k])})" for k in range(1, len(parts) + 1)) + "')"
                    raise FormulaError(
                        f"{formula!r}: duplicate grouping factor {factor!r}: its coefficient {c!r} varies in '{seen[c]}' and in "
                        f"'{p}'{hint}; each coefficient of a factor varies in one of its terms (docs/group-term-syntax.md)")
                seen[c] = p
        for t, p in items:
            if t.custom or t.id is not None:
                raise FormulaError(f"{formula!r}: '{p}' is one of several terms of {factor!r}; a factor in several terms with "
                                   f"{'a correlation ID' if t.id is not None else 'mm() or gr(by = )'} is not supported "
                                   "(docs/group-term-syntax.md, divergence D183)")
            if t.has_correlation or t.monotonic_slopes:
                raise FormulaError(
                    f"{formula!r}: '{p}' is one of several terms of {factor!r} and "
                    + ("correlates its coefficients (brms gives each term of a factor its own correlation matrix)"
                       if t.has_correlation else f"has the monotonic slope {t.monotonic_slopes[0]!r}")
                    + ", which no frozen case verifies; write the coefficients of the factor in one term, or each of its terms with "
                    "one coefficient or with '||' (docs/group-term-syntax.md, divergence D183)")
        coefs = (*(("Intercept",) if "Intercept" in seen else ()), *(c for c in seen if c != "Intercept"))
        out_terms.append(GroupTerm(factor, coefs, correlated=False, blocks=tuple(t.coefs for t, _ in items)))
        out_pieces.append(" + ".join(p for _, p in items))
    return out_terms, out_pieces


def extended_group_syntax(spec) -> str | None:
    """G05a: the first group-level construct of ``spec`` beyond the terms every kind of model takes, named for a refusal, or None:
    a factor written in several terms, a term without its varying intercept, a grouping factor of three columns, a varying slope
    without its population-level term, and a factor, transform, product or monotonic slope. These are verified in univariate
    models (docs/group-term-syntax.md); a multivariate, non-linear or count-matrix model refuses them (divergence D183)."""
    for t in getattr(spec, "group_terms", ()):
        odd = next((c for c in (t.written or t.coefs) if c != "Intercept" and (not re.fullmatch(_IDENT, c) or c in spec.categorical_names)),
                   None)
        what = (f"the factor {t.factor!r} written in several terms" if t.blocks else
                "a term without its varying intercept" if not t.has_intercept else
                f"the grouping factor of three columns {t.factor!r}" if len(t.operands) > 2 and not t.is_mm else
                f"the varying slope {t.slope_columns[0]!r} without its population-level term" if t.slope_columns else
                f"the varying slope {odd!r}" if odd is not None else None)
        if what is not None:
            return f"{what} ('{t.canonical}')"
    return None


def _slope_refusal(piece: str, what: str) -> FormulaError:
    return FormulaError(f"{piece!r}: {what} (docs/group-term-syntax.md, divergence D184)")


def _resolve_group_slopes(spec: "ModelSpec", pieces: list[str], formula: str) -> "ModelSpec":
    """G05a: each varying slope against the formula's population-level terms. A column that is a numeric population-level term,
    or no population-level term at all (``slope_columns``: brms's Z is then the raw column, divergence D8), varies as written; a
    transform (``I(x^2)``), a product of two numeric columns (``x:w``, under the population term's spelling) and a monotonic term
    must be population-level terms, whose design column (or, for ``mo()``, whose ``mo(simo, Xmo)``) is the slope's covariate; a
    factor declared categorical varies by one coefficient per non-reference level, coded as the population design codes it
    (expanded once the data are seen, ``_seen_group_terms``). A factor or monotonic slope is taken in the form the frozen cases
    verify: correlated with the varying intercept in the factor's one term, next to a population intercept; everything else is
    refused naming it (divergence D184)."""
    if not any(t.slopes for t in spec.group_terms):
        return spec
    pop = {t.name: t for t in spec.pop_terms}
    products = {frozenset(t.operands): t for t in spec.pop_terms if t.kind in ("interaction", "product")}
    terms, rhs = [], spec.rhs
    for t, piece in zip(spec.group_terms, pieces):
        rename, columns = {}, []
        verified = t.has_intercept and t.has_correlation and not t.blocks and spec.intercept
        if t.custom and t.slopes and not t.has_intercept:         # G05b: a term the model builds itself keeps its intercept
            raise FormulaError(f"{piece!r}: '{t.canonical}' without its varying intercept is not supported: no frozen brms case "
                               "verifies the slopes alone in mm(), gr(cov = ) or gr(dist = \"student\") (docs/gr-cov-dist.md, "
                               "divergence D186)")
        for c in t.slopes:
            if t.custom and mmc_columns(c) is not None:           # G05b: mmc()'s member columns, no population-level term
                continue
            pt = products.get(frozenset(c.split(":"))) if ":" in c else pop.get(c)
            special = ":" in c or "(" in c                       # a product, a transform or mo(): its population term's
            if t.custom and (special or (pt is not None and pt.kind != "numeric")):   # G05b: numeric columns only, there
                raise FormulaError(
                    f"{piece!r}: the varying slope {c!r} of '{t.canonical}' is not supported: in mm(), gr(cov = ) and gr(dist = "
                    "\"student\") a varying slope is a numeric column (a population-level term or not) or mmc(); a factor, "
                    "transform, product or monotonic slope there is not verified by a frozen case (docs/gr-cov-dist.md, "
                    "divergence D186)")
            if pt is None and special:
                raise FormulaError(
                    f"{piece!r}: the varying slope {c!r} must also be a population-level term of the formula, as in "
                    f"'{spec.response} ~ ... + {c} + (1 + {c} | {t.factor})' (a plain column varies without one, as brms's does; "
                    "docs/group-term-syntax.md, divergence D8)")
            if pt is None:                                       # a column no population-level term is (a declared factor is one)
                columns.append(c)
                continue
            if pt.kind == "product":                             # R's coding of an interaction whose margin is absent, or 3-way
                raise _slope_refusal(piece, f"the interaction {pt.name!r}, coded by R's rule (an operand without its main effect, or "
                                            "three operands), as a varying slope is not supported; a product of two numeric main "
                                            "effects is")
            if pt.kind == "interaction" and pt.categorical:
                raise _slope_refusal(piece, f"the interaction {pt.name!r} with a factor as a varying slope (one coefficient per "
                                            "level) is not supported; a product of two numeric columns is")
            if pt.kind in ("categorical", "monotonic") and not verified:
                what = "the factor" if pt.kind == "categorical" else "the monotonic term"
                raise _slope_refusal(piece, f"{what} {c!r} varies by {t.factor!r} here only correlated with the varying intercept, "
                                            f"'(1 + {c} | {t.factor})', in the factor's one term and next to a population intercept, "
                                            "as the frozen cases verify")
            rename[c] = pt.name
        new = replace(t, coefs=tuple(rename.get(c, c) for c in t.coefs), blocks=tuple(tuple(rename.get(c, c) for c in b) for b in t.blocks),
                      slope_columns=tuple(columns))
        rhs = rhs.replace(t.canonical, new.canonical)
        terms.append(new)
    return replace(spec, group_terms=tuple(terms), rhs=rhs)


def _parse_mm_term(inner: str, bars: str, factor: str, piece: str, response: str, trials: str | None) -> GroupTerm:
    """D08: brms's multi-membership term ``(1 | mm(g, g2, ...))`` or ``(1 | mm(g, g2, ..., weights = cbind(w1, w2, ...)))``:
    each row belongs to the levels of its member columns with the weights given (brms's default ``scale = TRUE`` divides
    each row's weights by their sum; no weights: equal weights), and the group's levels are the union of the members'
    labels. brms's group name is ``mm`` followed by the member columns (``mmgg2``), which is the term's factor here.

    G05b (docs/gr-cov-dist.md): varying slopes ``(1 + x | mm(g, g2))`` (correlated with ``|``, independent with ``||``; the
    covariate ``x`` for every member, a population-level term of the formula as every varying slope here, divergence D8),
    brms's ``mmc(x1, x2)``, whose covariate is member ``k``'s own column (one column per member), and ``scale = FALSE``, the
    weights as given. The intercept is implied, as in brms; a term without it, ``mm()``'s other arguments and function calls
    other than ``mmc()`` are refused (divergence D186)."""
    m = re.fullmatch(r"mm\s*\((.*)\)", factor, re.S)
    args = [a.strip() for a in _split_top_level(m.group(1), ",")] if m and m.group(1).strip() else []
    members, weights, unscaled = [], [], False
    for a in args:
        na = re.fullmatch(rf"({_IDENT})\s*=\s*(.+)", a, re.S)
        if na is None:
            if weights:
                raise FormulaError(f"{piece!r}: the member columns of mm() come before weights = ")
            if not re.fullmatch(_IDENT, a):
                raise FormulaError(f"{piece!r}: mm() takes column names here, not {a!r} (docs/multi-membership-and-by.md)")
            members.append(a)
            continue
        key, value = na.group(1), na.group(2).strip()
        if key == "scale":                                       # G05b: brms's scale = FALSE keeps the weights as given
            if value not in ("TRUE", "FALSE"):
                raise FormulaError(f"{piece!r}: mm()'s scale = takes TRUE or FALSE, got {value!r}")
            unscaled = value == "FALSE"
            continue
        if key != "weights":
            raise FormulaError(
                f"{piece!r}: mm()'s argument {key!r} is not supported; mm(g, g2, ..., weights = cbind(w1, w2, ...), scale = TRUE "
                "| FALSE) is offered (docs/multi-membership-and-by.md, docs/gr-cov-dist.md, divergences D104, D186)")
        cm = re.fullmatch(r"cbind\s*\((.*)\)", value, re.S)
        cols = [c.strip() for c in _split_top_level(cm.group(1), ",")] if cm else []
        if not cols or any(not re.fullmatch(_IDENT, c) for c in cols):
            raise FormulaError(f"{piece!r}: weights = takes cbind(<column>, <column>, ...), one weight column per member")
        weights = cols
    if len(members) < 2:
        raise FormulaError(f"{piece!r}: mm() takes two or more member columns, mm(g, g2)")
    if len(set(members)) != len(members):
        raise FormulaError(f"{piece!r}: a member column appears twice in mm()")
    if weights and len(weights) != len(members):
        raise FormulaError(f"{piece!r}: mm() has {len(members)} member columns and {len(weights)} weight columns; give one weight "
                           "column per member")
    for c in (*members, *weights):
        if c in (response, trials):
            raise FormulaError(f"{piece!r}: the {'response' if c == response else 'trials column'} {c!r} cannot be read by mm()")
    if set(members) & set(weights):
        raise FormulaError(f"{piece!r}: a column cannot be both a member and a weight of mm()")
    tokens = [t.strip() for t in _split_top_level(inner)]
    if any(t == "" for t in tokens):
        raise FormulaError(f"{piece!r}: empty term inside the group term")
    if "0" in tokens or len(_split_top_level(inner, "-")) > 1:
        raise FormulaError(f"{piece!r}: a multi-membership term without its varying intercept is not supported; write "
                           f"'(1 + ... {bars} mm(...))' (docs/gr-cov-dist.md, divergence D186)")
    if "1" not in tokens:                                        # the intercept is implied, as in brms (F08)
        tokens = ["1", *tokens]
    if tokens.count("1") > 1:
        raise FormulaError(f"{piece!r}: '1' appears more than once in the group term")
    slopes = []
    for t in (t for t in tokens if t != "1"):
        mc = _MMC_RE.match(t)
        if mc:                                                   # G05b: brms's mmc(x1, x2), one column per member
            cols = [c.strip() for c in _split_top_level(mc.group(1), ",")]
            if any(not re.fullmatch(_IDENT, c) for c in cols):
                raise FormulaError(f"{piece!r}: mmc() takes column names here, one per member of mm(), not {mc.group(1)!r}")
            if len(cols) != len(members):
                raise FormulaError(f"{piece!r}: {t!r} has {len(cols)} columns for the {len(members)} members of mm() (brms: "
                                   f"'Expected {len(members)} coefficients but found {len(cols)}')")
            for c in cols:
                if c in (response, trials) or c in members or c in weights:
                    what = (f"the response {c!r}" if c == response else f"the trials column {c!r}" if c == trials else
                            f"{c!r}, a member or weight column of mm(),")
                    raise FormulaError(f"{piece!r}: {what} cannot be a column of {t!r}")
            slopes.append(f"mmc({', '.join(cols)})")
            continue
        if "(" in t or ")" in t or ":" in t or "*" in t or not re.fullmatch(_IDENT, t):
            raise FormulaError(f"{piece!r}: {t!r} cannot vary by a multi-membership term: its varying slopes are numeric "
                               "population-level terms of the formula and brms's mmc(x1, x2) (docs/gr-cov-dist.md, divergence D186)")
        if t in members or t in weights:
            raise FormulaError(f"{piece!r}: the member or weight column {t!r} of mm() cannot also be a varying slope")
        if t == response or (trials is not None and t == trials):
            raise FormulaError(f"{piece!r}: the {'response' if t == response else 'trials column'} {t!r} cannot be a varying slope")
        slopes.append(t)
    duplicated = [c for c in dict.fromkeys(slopes) if slopes.count(c) > 1]
    if duplicated:
        raise FormulaError(f"{piece!r}: duplicated varying slope {duplicated[0]!r}")
    return GroupTerm("mm" + "".join(members), ("Intercept", *slopes), correlated=bars == "|" or not slopes, members=tuple(members),
                     weights=tuple(weights), unscaled=unscaled)


def _normalise_categorical(categorical, terms: list[str], response: str, groups: list[str], trials: str | None,
                           formula: str) -> tuple[Categorical, ...]:
    if categorical is None:
        return ()
    if not isinstance(categorical, Mapping):
        raise FormulaError(
            "categorical must be a mapping {column: reference_level}, for example categorical={'z': 'a'}"
        )
    out: list[Categorical] = []
    for name, ref in categorical.items():
        if not isinstance(name, str):
            raise FormulaError(f"categorical keys must be column names, got {name!r}")
        if name == response:
            raise FormulaError(f"{name!r} is the response; only predictor terms can be declared categorical")
        if trials is not None and name == trials:
            raise FormulaError(f"{name!r} is the trials column; only predictor terms can be declared categorical")
        if name in groups:
            raise FormulaError(
                f"{name!r} is the grouping factor of '(1 | {name})', which is already a factor with a "
                "varying intercept; only fixed-effect predictor terms are declared categorical"
            )
        if name not in terms:
            raise FormulaError(
                f"{name!r} is declared categorical but is not a term of {formula!r}; add it to the formula"
            )
        from autobayes.column_types import DtypeLevels
        if isinstance(ref, DtypeLevels):                     # D172: an undeclared column whose dtype declares its levels
            out.append(Categorical(name=name, reference="", from_dtype=ref.kind))
            continue
        if ref is None:
            raise FormulaError(
                f"categorical predictor {name!r} needs an explicit reference level: categorical={{{name!r}: <level>}}"
            )
        out.append(Categorical(name=name, reference=_scalar(f"categorical predictor {name!r}", ref, where="reference level")))
    return tuple(c for t in terms for c in out if c.name == t)          # formula order


_FLOAT_EXACT = 2 ** 53          # float64 represents every integer up to here exactly


def _label(v) -> str:
    """The string label of one categorical value (docs/history/m3a1-decision.md at commit 1dcaef5, repair record).

    Integers of any width and sign map to their exact decimal string; floats only when finite,
    integral and at most 2**53 in magnitude; strings are themselves. Booleans, complex numbers,
    bytes, missing values and every other type are refused. No float intermediate anywhere."""
    if isinstance(v, (bool, np.bool_)):
        raise FormulaError("boolean values are not accepted as categorical labels; recode them explicitly")
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            raise FormulaError(f"{v!r} is not a finite categorical value")
        if float(v) != math.floor(float(v)):
            raise FormulaError(f"categorical values must be integral or labels, got {v!r}")
        if abs(float(v)) > _FLOAT_EXACT:
            raise FormulaError(
                f"float categorical value {v!r} exceeds 2**53 in magnitude, beyond which float64 does not represent "
                "integers exactly; store large codes as integers (int64/uint64/object) or as strings"
            )
        return str(int(v))
    if isinstance(v, str):
        return str(v)
    if isinstance(v, (complex, np.complexfloating)):
        raise FormulaError(f"complex value {v!r} is not accepted as a categorical label")
    if v is None or v is pd.NA or v is pd.NaT:
        raise FormulaError("missing value is not accepted as a categorical label")
    raise FormulaError(f"unsupported categorical value type {type(v).__name__} ({v!r}); use integers or strings")


def _kind(v) -> str:
    return "text" if isinstance(v, str) else "number"


def categorical_labels(label: str, s: pd.Series, *, logical: bool = False) -> tuple[np.ndarray, tuple[str, ...]]:
    """String labels of a categorical predictor column, checked scalar by scalar before any
    coding (``_label``), and the column's declared-but-absent categories (pandas Categorical
    only). Containers are read as Python objects, which is exact for every integer width and
    for nullable types; a column mixing text labels with numeric codes is refused as ambiguous. ``logical=True`` (D172, a
    population-level predictor) reads a boolean column as brms reads a logical, the labels ``FALSE`` and ``TRUE``."""
    reject_complex(label, s)
    if logical and pd.api.types.is_bool_dtype(s):
        from autobayes.column_types import logical_labels
        return logical_labels(label, s), ()
    if pd.api.types.is_bool_dtype(s):
        raise FormulaError(
            f"{label} is boolean; a categorical predictor needs explicit labels or integer codes "
            "(recode it, for example data[col].map({False: 'no', True: 'yes'}))"
        )
    declared: tuple[str, ...] = ()
    if isinstance(s.dtype, pd.CategoricalDtype):
        declared = tuple(_scalar(label, c, where="declared category") for c in s.cat.categories)
        if len(set(declared)) != len(declared):
            raise FormulaError(f"{label} has declared categories that collide after normalisation: {list(declared)}")
        if len({_kind(c) for c in s.cat.categories}) > 1:
            raise FormulaError(f"{label} mixes text labels and numeric codes in its declared categories; recode it explicitly")
    values = s.astype(object)
    na = pd.isna(values.to_numpy())
    if na.any():
        raise FormulaError(f"{label} has missing values; drop or impute them explicitly before fitting.")
    raw = values.tolist()
    labels = np.array([_scalar(label, v) for v in raw], dtype=object)
    if len({_kind(v) for v in raw}) > 1:
        raise FormulaError(
            f"{label} mixes text labels and numeric codes (for example a string '1' next to an integer 1), which "
            "would silently merge under label normalisation; recode the column to one kind"
        )
    unused = tuple(c for c in declared if c not in set(labels.tolist()))
    return labels, unused


def _scalar(label: str, v, *, where: str = "value") -> str:
    try:
        return _label(v)
    except FormulaError as e:
        raise FormulaError(f"{label}: {where} {v!r} refused: {e}") from None


DISTRIBUTIONAL_FORM = ("a list of formulas, the response formula first and then one formula per distributional parameter, "
                       "['y ~ x + (1 | g)', 'sigma ~ z'] (brms's bf(y ~ x + (1 | g), sigma ~ z); docs/distributional.md)")


def _distributional_offer(fam) -> str:
    """Which parameters take a formula here, for the refusals below."""
    from autobayes.families import FAMILIES

    offering = [f"{name} ({spec.scale_parameter})" for name, spec in FAMILIES.items() if spec.distributional_link is not None]
    others = [f"{name} ({f.parameter}, {f.link} link)" for name, spec in FAMILIES.items() for f in spec.distributional_formulas]
    return (f"a distributional formula is offered for the auxiliary parameter of the {', '.join(offering)} families, with a "
            "log link (docs/distributional.md, divergence D33)"
            + (f", and for the {', '.join(others)} families (docs/contexts-newer-families.md, divergence D116)" if others else ""))


# G06 (docs/distributional-groups.md): the fields a group-level term of a distributional formula may set; mm(), gr(by = ) and
# whatever else a term can carry are refused there by name
_DPAR_GROUP_FIELDS = frozenset({"factor", "coefs", "correlated", "id"})
# how the refusal names the other fields of a group-level term
_DPAR_GROUP_FIELD_TEXT = {"members": "mm()", "weights": "mm()'s weights", "by": "gr(by = )",
                          "blocks": "its factor in several terms", "written": "a factor's varying slope",
                          "slope_columns": "a varying slope without its population-level term",
                          "cov": "gr(cov = )", "dist": "gr(dist = )", "unscaled": "mm()'s scale = FALSE"}


def check_dpar_terms(d: ModelSpec, name: str, text: str, fam, spec: ModelSpec, main: str) -> None:
    """G06 (docs/distributional-groups.md): the group-level terms and the offset of distributional parameter ``name``'s formula
    ``d``, where a frozen brms case verifies them. A term without an ID is brms's group of its own (``sigma ~ z + (1 | g)``:
    ``sd``, ``z`` and ``r`` of the parameter, uncorrelated with every other group), a varying intercept of one grouping column,
    for the scale parameter of a family whose ``FamilySpec.distributional_constructs`` has ``"own_groups"`` (the Gaussian's
    sigma) and for a ``DistributionalFormula`` with ``group_terms`` (the zero-inflated Poisson's zi). A term with an ID shares one
    correlation matrix with the response formula's term of that ID and factor (D08) for the scale parameter of a family with
    ``distributional_group_terms``, with varying slopes where ``distributional_constructs`` has ``"shared_slopes"`` (the
    Gaussian's: ``(1 + x |p| g)`` in both formulas, four correlated coefficients). ``offset()`` where it has ``"offset"`` (the
    Gaussian's sigma, brms's ``offsets_sigma``). Refused, naming the construct: everything else, with D32 (a group of its own,
    an offset, varying slopes in a term of the formula's own, a term without its varying intercept, a factor of two columns,
    ``mm()`` and ``gr()`` arguments), D116 (a shared ID in the formula of a parameter that takes none) or D106 (varying slopes
    in a shared ID, an ID that names no term of the response formula or one of another factor)."""
    scale = name == fam.scale_parameter
    formula = fam.distributional_formula(name)
    constructs = fam.distributional_constructs if scale else frozenset()
    where = f"{name} of the {fam.name} family"
    if d.offset is not None and d.offset.parts:            # G04's summed offsets and expressions inside offset(): not verified here
        raise FormulaError(f"{text!r}: {d.offset.term!r} in a distributional formula is not supported: several offset() terms or an "
                           "expression inside one are summed in the response formula only; offset(col) and offset(log(col)) are "
                           "offered in sigma's formula of the gaussian family (docs/distributional-groups.md, divergence D32)")
    if d.offset is not None and "offset" not in constructs:
        raise FormulaError(f"{text!r}: {d.offset.term!r} in a distributional formula is not supported for {where}: no frozen brms "
                           "case verifies it; an offset of a distributional formula is offered for the gaussian family's sigma "
                           "(docs/distributional-groups.md, divergence D32)")
    for t in d.group_terms:
        extra = [f.name for f in fields(t) if f.name not in _DPAR_GROUP_FIELDS
                 and (getattr(t, f.name) != f.default if f.default is not MISSING else bool(getattr(t, f.name)))]
        if extra or t.derived:
            what = (", ".join(dict.fromkeys(_DPAR_GROUP_FIELD_TEXT.get(f, f"its {f}") for f in extra)) if extra
                    else "a grouping factor of two columns")
            raise FormulaError(f"{text!r}: '{t.canonical}' ({what}) in a distributional formula is not supported: a distributional "
                               "formula's group-level terms are varying intercepts of one grouping column, or a correlation ID "
                               "shared with the response formula (docs/distributional-groups.md, divergence D32)")
        if "Intercept" not in t.coefs:
            raise FormulaError(f"{text!r}: '{t.canonical}' has no varying intercept; a distributional formula's group-level term "
                               "keeps it here (docs/distributional-groups.md, divergence D32)")
        odd = next((c for c in t.slopes if c not in d.predictors), None)   # G05a's other slopes (transform, product, mo())
        if odd is not None:
            raise FormulaError(f"{text!r}: '{t.canonical}': the varying slope {odd!r} in a distributional formula is not supported: its "
                               "slopes are numeric population-level terms of that formula (docs/distributional-groups.md, divergence D32)")
        if t.id is None:
            if not (("own_groups" in constructs) or (formula is not None and formula.group_terms)):
                raise FormulaError(
                    f"{text!r}: group-level terms in a distributional formula ({t.canonical}) are not supported for {where}: no "
                    f"frozen brms case verifies {name}'s own group there; a group of a distributional formula's own is offered for "
                    "the gaussian family's sigma and the zero_inflated_poisson family's zi, and a correlation ID shared with the "
                    f"response formula's term of the same factor, '{name} ~ ... + (1 |p| g)' next to '... + (1 + x |p| g)', where "
                    "D08 offers it (docs/distributional-groups.md, divergence D32; docs/multi-membership-and-by.md, D106)")
            if t.slopes:
                raise FormulaError(
                    f"{text!r}: '{t.canonical}': varying slopes in a group-level term of a distributional formula's own are not "
                    f"supported (no frozen brms case verifies them); write '(1 | {t.factor})', or share a correlation ID with the "
                    f"response formula's term of {t.factor!r}, '(1 + ... |p| {t.factor})' in both (docs/distributional-groups.md, "
                    "divergence D32)")
            continue
        if not (scale and fam.distributional_group_terms):   # E03's parameters and families: no shared ID (D116)
            raise FormulaError(
                f"{text!r}: group-level terms in the formula of {where} ({t.canonical}) are not supported: no frozen brms case "
                "verifies a correlation ID shared with that formula; it takes population-level terms only"
                + (f", and a group of its own, '(1 | {t.factor})'" if formula is not None and formula.group_terms else "")
                + " (docs/contexts-newer-families.md, divergence D116)")
        partner = next((u for u in spec.group_terms if u.id == t.id), None)   # D08: the ID's term in the response formula
        if partner is None:
            raise FormulaError(f"{text!r}: the correlation ID {t.id!r} of '{t.canonical}' names no group-level term of the response "
                               f"formula {main!r}; an ID shares a correlation matrix with that formula's term here (divergence D106)")
        if partner.factor != t.factor:
            raise FormulaError(f"{text!r}: the correlation ID {t.id!r} joins '{partner.canonical}' and '{t.canonical}', two grouping "
                               "factors; brms refuses it too ('Can only combine group-level terms of the same grouping factors')")
        if t.slopes and "shared_slopes" not in constructs:
            raise FormulaError(f"{text!r}: '{t.canonical}': varying slopes in a distributional formula are not supported for {where} "
                               f"(no frozen brms case verifies them); '(1 |{t.id}| {t.factor})' is offered (docs/multi-membership-and-by.md, "
                               "divergence D106)")


def _parse_formulas(formulas, data: pd.DataFrame | None, family: str, categorical) -> ModelSpec:
    """A list of formulas (B01, docs/distributional.md): the response formula and the formulas of distributional
    parameters, brms's ``bf(y ~ x + (1 | g), sigma ~ z)``. Each distributional formula is ``<parameter> ~ <terms>`` with
    the parameter's brms name on the left, and is parsed as a formula of its own (population-level terms of every kind the
    response formula takes: numeric, declared categorical, interactions, transforms; its own intercept and centring),
    held in ``ModelSpec.dpars``. ``categorical`` is shared: a declared column is declared in every formula that names it
    as a main effect. Refused, naming the construct: a parameter the family has not, or one whose formula is not offered
    here (D33); group-level terms and ``offset()`` in a distributional formula (D32); a distributional formula that reads
    the response, the trials column or a grouping factor of the response formula (D35)."""
    from autobayes.families import get_family

    fam = get_family(family)
    if not isinstance(formulas, (list, tuple)) or not formulas or not all(isinstance(f, str) for f in formulas):
        raise FormulaError(f"a formula is a string, or {DISTRIBUTIONAL_FORM}; got {formulas!r}")
    main, *rest = formulas
    if not rest:
        return parse_formula(main, data, family, categorical)
    if fam.simplex is not None:                                # F01b: no parameter of a simplex family takes a formula here
        raise FormulaError(
            f"{list(formulas)!r}: a distributional formula is not offered for the {fam.name} family (brms's formulas of phi, "
            f"sigma<k> or a category's mu<k>; no frozen case verifies them; docs/dirichlet-logistic-normal.md, divergence "
            f"{fam.simplex.divergence})")
    if any(MI_CALL_RE.search(text) for text in formulas):     # C06: a formula per response with mi() is a multivariate model
        raise FormulaError(
            f"{list(formulas)!r}: a list of formulas with mi() is brms's multivariate model with one formula per response, "
            "bf(y ~ mi(x) + ...) + bf(x | mi() ~ ...): it is built by ab.gaussian([...], data, ab.Priors(resp={...}), "
            "rescor=False) for the gaussian family only (docs/missing-and-measurement-error.md, divergence D72)"
        )
    head = _ADDITIONS_FORMULA_RE.match(main) or _FORMULA_RE.match(main)
    response = head.group(1) if head else None
    parsed: list[tuple[str, str, str]] = []                   # (parameter, right-hand side, formula as written)
    for text in rest:
        m = _FORMULA_RE.match(text)
        if not m or "|" in text.split("~", 1)[0]:
            raise FormulaError(
                f"{text!r}: a distributional formula is '<parameter> ~ <terms>' with the parameter's name on the left, as "
                "brms writes 'sigma ~ z'; addition terms belong to the response formula, which comes first in the list"
            )
        name, rhs = m.group(1), m.group(2)
        if name == response or name in ("mu", fam.parent):
            raise FormulaError(
                f"{text!r}: {name!r} is the response formula's; the first formula of the list is the response's ({main!r}) "
                f"and the others are distributional parameters' ({DISTRIBUTIONAL_FORM})"
            )
        if name in (p for p, _, _ in parsed):
            raise FormulaError(f"{text!r}: {name!r} has two formulas; give each distributional parameter one")
        if name not in fam.distributional_parameters:              # B01's scale parameter, or E03's zi, hu, alpha
            nl_hint = ""
            extras = [e.name for e in fam.extra_parameters]            # D01: beta, ndt take no formula here (D79); E03: alpha may
            owner = next((m.group(1) for m in (_FORMULA_RE.match(t) for t in rest if t != text) if m is not None
                          and m.group(1) in fam.distributional_parameters
                          and re.search(rf"(?<![A-Za-z0-9_.]){re.escape(name)}(?![A-Za-z0-9_.(])", m.group(2))), None)
            if owner is not None:                                       # F08: brms's nlf(sigma ~ a * exp(c * z)) + lf(a ~ 1, ...)
                raise FormulaError(
                    f"{text!r}: {name!r} is a parameter of a non-linear formula of {owner} (brms's nlf({owner} ~ ...) with lf({name} ~ "
                    f"...)); a non-linear formula of a distributional parameter is not supported (docs/nonlinear.md, divergence D62)")
            if name == "disc" and fam.thresholds:                       # F08: the ordinal families' discrimination
                raise FormulaError(f"{text!r}: brms's disc ~ ... (the discrimination of an ordinal family, 1 unless it has a formula) is "
                                   f"not offered for the {fam.name} family here (docs/ordinal-categorical.md, divergence D38)")
            if name in (fam.scale_parameter, fam.zero_parameter, *fam.fixed_parameters, *fam.learnable_parameters, *extras):
                why = f"brms's {name} ~ ... is not offered here"
            else:
                own = [p for p in (fam.scale_parameter, fam.zero_parameter, *fam.fixed_parameters, *extras) if p is not None]
                why = (f"the {fam.name} family has no parameter {name!r}"
                       + (f" (its parameters besides the mean are {own})" if own else " (it has no parameter besides the mean)"))
                from autobayes.families import FAMILIES

                if not any(name in (o.scale_parameter, o.zero_parameter, *o.fixed_parameters, *o.learnable_parameters,
                                    *(e.name for e in o.extra_parameters)) for o in FAMILIES.values()):   # C01: a second response
                    why += (f"; if {name!r} is a second response, a formula of its own per response (brms's bf(y ~ ...) + "
                            f"bf({name} ~ ...) + set_rescor(FALSE)) is a multivariate model: pass rescor=False (docs/subset.md; "
                            f"with rescor=True the responses share one right-hand side, 'mvbind(y, {name}) ~ ...', "
                            "docs/multivariate.md, divergence D56)")
                nl_hint = (f". If {name!r} is a non-linear parameter of the first formula, build the model with nl=True "
                           "(brms's nl = TRUE; docs/nonlinear.md)")              # C02
            raise FormulaError(f"{text!r}: {why}; {_distributional_offer(fam)}{nl_hint}")
        parsed.append((name, rhs, text.strip()))

    # Route the declared categorical columns: each formula receives the declarations of its own main effects (read
    # without the data); a declaration that names no formula's main effect stays with the response formula, which
    # refuses it as it always has.
    main0 = parse_formula(main, None, family, None, _ids=True)
    if main0.car is not None:                                 # F02a: not next to a distributional formula (D141)
        raise FormulaError(f"{main!r}: the CAR term {main0.car.term!r} with a distributional formula is not supported "
                           "(docs/spatial-car.md, divergence D141)")
    if main0.autocor is not None:                             # C04: not next to a distributional formula (D70)
        raise FormulaError(
            f"{main!r}: the autocorrelation term {main0.autocor.term!r} with a distributional formula is not supported"
            " (brms accepts bf(y ~ x + ar(...), sigma ~ z); docs/autocorrelation.md, divergence D70)"
        )
    if main0.sar is not None:                                 # F02b: brms refuses it too ('SAR models are not implemented when
        raise FormulaError(                                   # predicting 'sigma' or 'nu'')
            f"{main!r}: the SAR term {main0.sar.term!r} with a distributional formula is not supported, as in brms ('SAR models are "
            "not implemented when predicting 'sigma' or 'nu''; docs/spatial-sar.md, divergence D143)"
        )
    if main0.fcor is not None:                                # F03a: brms's heterogeneous normal_fcor_het, not verified (D144)
        raise FormulaError(
            f"{main!r}: {main0.fcor.term} with a distributional formula is not supported (brms accepts "
            "bf(y ~ x + fcor(M), sigma ~ z), its normal_fcor_het; docs/fcor.md, divergence D144)"
        )
    if main0.timecor is not None:                             # F03b: brms's heterogeneous sigma is not verified (D146)
        raise FormulaError(
            f"{main!r}: the residual correlation term {main0.timecor.term!r} with a distributional formula is not supported"
            " (brms accepts bf(y ~ x + unstr(...), sigma ~ z); docs/unstr-cosy.md, divergence D146)"
        )
    dpar0 = [parse_formula(f"{name} ~ {rhs}", None, family, None, _ids=True, _dpar=True) for name, rhs, _ in parsed]
    mains = [{t.name for t in s.pop_terms if t.kind == "numeric"} | {c for t in s.pop_terms if t.kind == "product" for c in t.operands}
             for s in (main0, *dpar0)]                       # G03: and the columns of R's interactions
    if isinstance(categorical, Mapping):                    # a declared column is categorical in every formula
        for t in (t for s in (main0, *dpar0) for t in s.transform_terms):
            for col in t.transform.columns:
                if col in categorical:
                    raise FormulaError(f"{t.name!r}: {col!r} is declared categorical; an in-formula transform applies to a numeric column")
        reads = ([(main0.offset.term, c) for c in main0.offset.columns] if main0.offset is not None else []) + (
                 [(a.term, c) for a in main0.additions for c in a.columns])        # columns the response formula reads as numbers
        for term, col in reads:
            if col in categorical:
                raise FormulaError(f"{term!r}: {col!r} is declared categorical; the response formula reads it as a number")
        main_cat = {k: v for k, v in categorical.items() if k in mains[0] or not any(k in m for m in mains[1:])}
        dpar_cat = [{k: v for k, v in categorical.items() if k in m} for m in mains[1:]]
    else:
        main_cat, dpar_cat = categorical, [None] * len(parsed)
    spec = parse_formula(main, data, family, main_cat, _ids=True)
    from autobayes.se_rate import check_distributional

    check_distributional(spec.additions, parsed[0][2], main)   # F06a: se() and rate() take no distributional formula (D157)
    thres = spec.addition("thres")
    if thres is not None:                                    # G06: grouped thresholds next to the cumulative disc's formula (D38)
        raise FormulaError(f"{main!r}: {thres.term!r} next to the distributional formula {parsed[0][2]!r} is not supported: no frozen "
                           "brms case verifies grouped thresholds with a formula of disc (docs/distributional-groups.md, divergence D38)")
    operands = {c for t in spec.group_terms for c in t.operands}
    dpars = []
    for (name, rhs, text), cat in zip(parsed, dpar_cat):
        d = parse_formula(f"{name} ~ {rhs}", None, family, cat or None, _ids=True, _dpar=True)
        check_dpar_terms(d, name, text, fam, spec, main)   # G06: an ID of their own, one shared with the response formula, offset()
        if d.mo_terms:
            raise FormulaError(
                f"{text!r}: a monotonic term in a distributional formula ({', '.join(t.name for t in d.mo_terms)}) is not supported"
                f": brms would give {name} a monotonic coefficient and simplex of its own; mo() belongs to the response "
                "formula here (docs/monotonic.md, divergence D42)"
            )
        if d.gp_terms:
            raise FormulaError(
                f"{text!r}: a Gaussian process in a distributional formula ({', '.join(g.term for g in d.gp_terms)}) is not supported"
                f": brms would give {name} a Gaussian process of its own; gp() belongs to the response formula here "
                "(docs/gaussian-processes.md, divergence D64)"
            )
        if d.car is not None:                                 # F02a: the term belongs to the response formula (D141)
            raise FormulaError(f"{text!r}: a CAR term in a distributional formula ({d.car.term}) is not supported: it belongs to the "
                               "response formula here (docs/spatial-car.md, divergence D141)")
        if d.autocor is not None:                             # C04: brms too ('Explicit covariance terms can only be specified on mu')
            raise FormulaError(
                f"{text!r}: an autocorrelation term in a distributional formula ({d.autocor.term}) is not supported: it belongs "
                "to the response formula, as in brms (docs/autocorrelation.md, divergence D70)"
            )
        if d.sar is not None:                                 # F02b
            raise FormulaError(
                f"{text!r}: a SAR term in a distributional formula ({d.sar.term}) is not supported: it belongs to the response "
                "formula (docs/spatial-sar.md, divergence D143)"
            )
        if d.fcor is not None:                                # F03a: brms refuses it too
            raise FormulaError(
                f"{text!r}: {d.fcor.term} in a distributional formula is not supported: it belongs to the response formula, as in "
                "brms ('Explicit covariance terms can only be specified on mu'; docs/fcor.md)"
            )
        if d.timecor is not None:                             # F03b: brms too ('Explicit covariance terms can only be specified on mu')
            raise FormulaError(
                f"{text!r}: a residual correlation term in a distributional formula ({d.timecor.term}) is not supported: it belongs "
                "to the response formula, as in brms (docs/unstr-cosy.md, divergence D146)"
            )
        if d.me_terms:                                       # C06
            raise FormulaError(
                f"{text!r}: a measurement-error term in a distributional formula ({', '.join(t.name for t in d.me_terms)}) is not "
                "supported; me() belongs to the response formula of a univariate Gaussian model here "
                "(docs/missing-and-measurement-error.md, divergence D73)"
            )
        for col in d.pop_columns:
            role = ("the response" if col == spec.response else "the trials column" if col == spec.trials
                    else "a grouping factor of the response formula" if col in operands else None)
            if role is not None:
                raise FormulaError(
                    f"{text!r}: {col!r} is {role}; it cannot also be a predictor of {name} "
                    "(docs/distributional.md, divergence D35)"
                )
        if data is not None:
            d = validate_data(d, data, family, dpar=True)
        dpars.append(d)
    shared = {t.id for d in dpars for t in d.group_terms}
    for t in spec.group_terms:                               # D08: an ID of the response formula is shared, or refused
        if t.id is not None and t.id not in shared:
            raise FormulaError(f"{main!r}: the correlation ID {t.id!r} of '{t.canonical}' is used by no distributional formula of the "
                               "list; an ID shares one correlation matrix between the response formula and a distributional formula's "
                               f"term of {t.factor!r} here (write '{t.canonical.replace(f'|{t.id}|', '|')}' without one; divergence D106)")
    custom = [t for t in spec.group_terms if t.custom]
    if custom:                                               # D08: mm() and gr(by = ) are verified without distributional formulas
        raise FormulaError(f"{main!r}: '{custom[0].canonical}' next to a distributional formula is not supported: no "
                           "frozen brms case verifies the pair (docs/multi-membership-and-by.md, divergences D104, D105)")
    return replace(spec, dpars=tuple(dpars))


def _check_special_terms(spec: ModelSpec, fam, formula: str) -> None:
    """C06: ``me(x, sdx)`` and ``mi(col)`` where a frozen brms case verifies them (``FamilySpec.measurement_error``,
    ``FamilySpec.missing_values``): one ``me()`` term at most (brms correlates the latent values of several, its default
    ``set_mecor(TRUE)``), and one kind of special term per formula (``mo()``, ``me()`` and ``mi()`` share brms's ``bsp``
    vector, whose order is verified for one kind only); ``me()`` is not taken in a formula whose response has ``| mi()``;
    neither term, nor the response's ``| mi()``, next to a Gaussian process ``gp()`` (C03) or an autocorrelation term
    ``ar()``, ``ma()``, ``arma()`` (C04), as no frozen case verifies either pair."""
    from autobayes.families import FAMILIES

    for terms, flag, what, did in ((spec.me_terms, "measurement_error", "measurement-error", "D73"),
                                   (spec.mi_terms, "missing_values", "missing-value", "D72")):
        if terms and not getattr(fam, flag):
            offering = [name for name, other in FAMILIES.items() if getattr(other, flag)]
            raise FormulaError(
                f"{formula!r}: the {what} term {terms[0].name!r} is not available for the {fam.name} family; brms's "
                f"{terms[0].name.split('(')[0]}() is verified here for the {', '.join(offering) or 'no'} "
                f"famil{'y' if len(offering) == 1 else 'ies'} (docs/missing-and-measurement-error.md, divergence {did})"
            )
    if len(spec.me_terms) > 1:
        raise FormulaError(
            f"{formula!r}: several measurement-error terms ({', '.join(t.name for t in spec.me_terms)}) are not supported"
            ": brms correlates their latent values by default (set_mecor(TRUE), a correlation matrix Lme), which is not "
            "verified here; one me() term per formula (docs/missing-and-measurement-error.md, divergence D73)"
        )
    sp = getattr(spec, "sp_terms", ())                      # G10: a special product counts as its parts' kind
    kinds = [k for k, terms in (("mo()", (*spec.mo_terms, *(t for t in sp if t.special.mo_parts))),
                                ("me()", (*spec.me_terms, *(t for t in sp if t.special.me_parts))), ("mi()", spec.mi_terms)) if terms]
    if len(kinds) > 1:
        raise FormulaError(
            f"{formula!r}: {' and '.join(kinds)} terms in one formula are not supported: they share brms's vector of "
            "special coefficients (bsp), whose order is verified for one kind of term only "
            f"(docs/missing-and-measurement-error.md, divergence {'D73' if 'me()' in kinds else 'D72'})"
        )
    if spec.me_terms and spec.addition("mi") is not None:
        raise FormulaError(
            f"{formula!r}: a measurement-error term in a formula whose response has mi() is not supported; me() "
            "belongs to a univariate Gaussian model here (docs/missing-and-measurement-error.md, divergence D73)"
        )
    special = ([f"the measurement-error term {t.name!r}" for t in spec.me_terms]
               + [f"the missing-value term {t.name!r}" for t in spec.mi_terms]
               + ([f"the response's mi() ('{spec.response} | mi()')"] if spec.addition("mi") is not None else []))
    others = ([f"the Gaussian process {g.term!r}" for g in spec.gp_terms]
              + ([f"the autocorrelation term {spec.autocor.term!r}"] if spec.autocor is not None else []))
    if special and others:                                   # C03 / C04: no frozen brms case verifies either pair
        raise FormulaError(
            f"{formula!r}: {special[0]} next to {others[0]} is not supported: no frozen brms case verifies the pair "
            f"(docs/missing-and-measurement-error.md, divergence {'D73' if spec.me_terms else 'D72'})"
        )


def check_imputation(spec: ModelSpec, imputed=()) -> None:
    """C06: the missing values a formula's model holds must be imputed by a formula of the same (multivariate) model:
    ``imputed`` names the responses of that model's ``col | mi() ~ ...`` formulas (empty for a univariate model). An
    ``mi(col)`` term needs ``col`` among them (brms refuses an ``mi()`` predictor without its sub-model too), and a response
    with ``| mi()`` must be one of them: a univariate ``y | mi() ~ ...`` is not part of this slice."""
    for t in spec.mi_terms:
        col = t.operands[0]
        if col not in imputed:
            raise FormulaError(
                f"{spec.formula!r}: {t.name!r} reads a column whose missing values are modelled by a formula of its own, "
                f"'{col} | mi() ~ ...', in the same model (brms's bf({spec.formula}) + bf({col} | mi() ~ ...)); write the model as "
                f"a list of formulas, ab.gaussian(['{spec.formula}', '{col} | mi() ~ <terms>'], data, priors, rescor=False) "
                "(docs/missing-and-measurement-error.md, divergence D72)"
            )
    if spec.addition("mi") is not None and spec.response not in imputed:
        raise FormulaError(
            f"{spec.formula!r}: the response's own missing values are imputed here only by the formula of an mi() predictor of "
            f"another response, ab.gaussian(['y ~ mi({spec.response}) + ...', '{spec.formula}'], data, priors, rescor=False); a "
            "univariate y | mi() ~ ... model is not supported (docs/missing-and-measurement-error.md, divergence D72)"
        )


def matrix_response_name(columns) -> str:
    """F01b: the synthetic name of the response ``cbind(y1, ..., yK)`` (``ModelSpec.response``): ``cbind_y1_..._yK``, the column
    the model hands Bambi (the reference category's values; the likelihood reads the K columns) and the stem of its coordinates
    (``<name>_reduced_dim`` over the non-reference categories, as for the categorical family)."""
    return "cbind_" + "_".join(columns)


def _parse_matrix_response(formula: str, data: pd.DataFrame | None, family: str, categorical, *, _ids: bool = False) -> ModelSpec:
    """F01b: ``cbind(y1, ..., yK) ~ <terms>``, brms's matrix response, for a family whose response lies on the simplex
    (``FamilySpec.simplex``: dirichlet, logistic_normal). The right-hand side is parsed as any formula's, under the synthetic
    response name ``matrix_response_name(columns)``; the spec keeps the columns (``ModelSpec.response_columns``) and the formula
    as written. Refused, naming the construct: ``cbind()`` for a family of one response column, fewer columns than the family
    takes, a column that is not a name or is named twice, addition terms after ``|`` (D138, D139), and a response column that
    is also a predictor, a grouping factor or the offset."""
    from autobayes.families import FAMILIES, get_family

    fam = get_family(family)
    m = _CBIND_FORMULA_RE.match(formula)
    if fam.simplex is None:
        simplex = [name for name, other in FAMILIES.items() if other.simplex is not None]
        counts = [name for name, other in FAMILIES.items() if other.matrix_response]
        raise FormulaError(
            f"{formula!r}: a cbind(...) response of several columns is the response of the {' and '.join(simplex)} families "
            f"(proportions; docs/dirichlet-logistic-normal.md)" + (f" and of the {' and '.join(counts)} families (counts with "
                                                                    f"trials(); docs/multinomial.md)" if counts else "")
            + f"; the {fam.name} family takes one response column"
            + ("; several Gaussian responses are brms's mvbind(y, y2) ~ ..., ab.gaussian(..., rescor=...) (docs/multivariate.md; "
               "brms reads cbind(y, y2) ~ x as one response with a two-column Y)" if fam.multivariate else "")
        )
    if not m:
        raise FormulaError(f"{formula!r}: expected 'cbind(y1, y2, ...) ~ terms', the response's columns named inside cbind()")
    inside, additions, rhs = m.group(1), m.group(2), m.group(3)
    columns = [c.strip() for c in inside.split(",")]
    bad = [c for c in columns if not re.fullmatch(_IDENT, c)]
    if bad:
        raise FormulaError(f"{formula!r}: cbind() takes the response's column names, got {bad[0]!r}")
    if len(set(columns)) != len(columns):
        raise FormulaError(f"{formula!r}: cbind() names the column {next(c for c in columns if columns.count(c) > 1)!r} twice")
    if len(columns) < fam.simplex.min_categories:
        raise FormulaError(
            f"{formula!r}: the {fam.name} family needs at least {fam.simplex.min_categories} response columns, got {len(columns)}"
            + (f" ({fam.simplex.few_categories})" if fam.simplex.few_categories else ""))
    if additions is not None:
        raise FormulaError(
            f"{formula!r}: addition terms after the cbind() response ('{additions.strip()}') are not offered for the {fam.name} "
            f"family (no frozen case verifies them; docs/dirichlet-logistic-normal.md, divergence {fam.simplex.divergence})")
    response = matrix_response_name(columns)
    rewritten = f"{response} ~ {rhs}"
    try:
        inner = parse_formula(rewritten, None, family, categorical, _ids=_ids, _matrix=True)
    except FormulaError as e:                                    # the refusals of the right-hand side, quoting the formula as written
        raise FormulaError(str(e).replace(rewritten, formula.strip())) from None
    reads = [*inner.pop_columns, *(c for t in inner.group_terms for c in t.data_columns),
             *(inner.offset.columns if inner.offset is not None else ()), *(inner.autocor.columns if inner.autocor is not None else ())]
    shared = [c for c in columns if c in reads]
    if shared:
        raise FormulaError(f"{formula!r}: the response column {shared[0]!r} cannot also be a predictor, a grouping factor or the offset")
    spec = ModelSpec(
        formula=formula.strip(), response=response, intercept=inner.intercept, levels_by_group=dict(inner.levels_by_group),
        trials=None, rhs=inner.rhs, categoricals=inner.categoricals, pop_terms=inner.pop_terms, group_terms=inner.group_terms,
        offset=inner.offset, additions=(), dpars=inner.dpars, monotonics=inner.monotonics, gp_terms=inner.gp_terms,
        autocor=inner.autocor, sar=inner.sar, fcor=inner.fcor, car=inner.car, response_columns=tuple(columns),
    )
    if data is not None:
        spec = validate_data(spec, data, family)
    return spec


def parse_formula(formula: str | list[str], data: pd.DataFrame | None = None, family: str = "gaussian",
                  categorical: Mapping[str, object] | None = None, *, _ids: bool = False, _dpar: bool = False,
                  _matrix: bool = False) -> ModelSpec:
    """Parse and validate a formula in the supported subset, optionally against a data frame.

    ``categorical`` maps a predictor column to its reference level (treatment coding); every
    other predictor term must be numeric. ``formula`` may also be a list (B01): the response formula, then one formula
    per distributional parameter, ``["y ~ x + (1 | g)", "sigma ~ z"]`` (``_parse_formulas``, docs/distributional.md).
    ``_matrix`` (F01b) is set by ``_parse_matrix_response`` alone, for the right-hand side of a ``cbind()`` response; a simplex
    family's formula without one is refused. ``_ids`` is set by ``_parse_formulas`` alone: a correlation ID ``(1 + x |p| g)`` (D08) is taken in a list of formulas,
    where a distributional formula shares it, and refused in a formula on its own. ``_dpar`` (set by ``_parse_formulas``
    alone) parses a distributional parameter's formula, whose left-hand side is the parameter: a family with trials (E03: the
    beta-binomial's ``phi ~ z``) does not ask it for ``| trials()``.
    """
    from autobayes.families import get_family

    if not isinstance(formula, str):
        return _parse_formulas(formula, data, family, categorical)
    fam = get_family(family)
    if CBIND_RE.match(formula) and not fam.matrix_response:   # F01b: brms's matrix response of the simplex families (F01a's
        return _parse_matrix_response(formula, data, family, categorical, _ids=_ids)   # count matrices are parsed below)
    if MVBIND_RE.match(formula):                           # C01: a multivariate formula is one model per response, built elsewhere
        from autobayes.families import FAMILIES

        offering = [name for name, other in FAMILIES.items() if other.multivariate]
        raise FormulaError(
            f"{formula!r}: brms's multivariate formula mvbind(...) ~ ... is built by "
            + ("ab.gaussian(formula, data, ab.Priors(resp={...}), rescor=True | False), one model per response "
               "(docs/multivariate.md); a univariate formula has one response" if fam.multivariate else
               f"ab.{offering[0] if offering else 'gaussian'}(..., rescor=...) for the {', '.join(offering) or 'no'} "
               f"family only; a multivariate {fam.name} model is not offered (docs/multivariate.md, divergence D58)")
        )
    if fam.matrix_response and CBIND_RE.match(formula):   # F01a: the count-matrix families' response is parsed elsewhere
        raise FormulaError(f"{formula!r}: the {fam.name} family's matrix response is parsed by "
                           f"autobayes.multinomial.parse_multinomial (ab.{fam.name}); parse_formula reads one response column")
    if fam.simplex is not None and not _matrix:            # F01b: the simplex families' response is K columns, cbind()
        raise FormulaError(f"{formula!r}: {SIMPLEX_RESPONSE.format(family=fam.name)}")
    if "~" in formula and SUBSET_CALL_RE.search(formula.split("~", 1)[0]):   # F06c: a multivariate list's response term
        term = re.search(r"(?<![A-Za-z0-9_.])subset\s*\([^()]*\)?", formula.split("~", 1)[0]).group(0)
        raise FormulaError(
            f"{formula!r}: {term!r}: brms's subset() is offered here in a multivariate model with a formula per response, each response's "
            "likelihood on the rows of its subset: ab.gaussian(['y | subset(s1) ~ ...', 'y2 | subset(s2) ~ ...'], data, "
            "ab.Priors(resp={...}), rescor=False) (docs/subset.md); in a univariate model, which brms fits to the subset's rows, "
            "it is not: pass those rows as the data (divergence D160)"
        )
    trials, additions = None, ()
    if _BAMBI_PROPORTION_RE.match(formula):
        raise FormulaError(
            f"{formula!r}: Bambi's 'p(successes, trials)' left-hand side is not accepted; write the brms "
            "form 'successes | trials(n) ~ ...' (ab.binomial)."
        )
    ma = _ADDITIONS_FORMULA_RE.match(formula)              # brms's 'response | term + term ~ ...' (trials(), B02's terms)
    if ma:
        response, rhs = ma.group(1), ma.group(3)
        trials, additions = _parse_additions(ma.group(2), formula)
        if trials is not None and not fam.has_trials:
            raise FormulaError(
                f"{formula!r}: 'successes | trials(n)' is the binomial family's left-hand side; use "
                "ab.binomial, or drop '| trials(...)' for a Gaussian or Bernoulli response."
            )
        if trials is None and fam.has_trials:
            raise FormulaError(
                f"{formula!r}: the {fam.name} family needs exactly 'successes | trials(n)' on the left-hand side (brms "
                "syntax), with any other addition terms after it: 'k | trials(n) + weights(w) ~ ...'."
            )
        if trials == response:
            raise FormulaError(f"{trials!r}: the trials column cannot also be the response")
        _check_additions(additions, fam, formula)
    else:
        if "~" in formula and "|" in formula.split("~", 1)[0]:
            raise FormulaError(
                f"{formula!r}: the left-hand side must be 'response | term + term' with a column name as the response "
                "and brms's addition terms after the '|' (weights(col), cens(col), trunc(lb = a, ub = b); exactly "
                "'successes | trials(n)' for a binomial response; docs/addition-terms.md)."
            )
        m = _FORMULA_RE.match(formula)
        lhs = formula.split("~", 1)[0].strip() if "~" in formula else ""
        if not m and "(" in lhs:                                # F08: brms evaluates a transformed response; not here
            raise FormulaError(
                f"{formula!r}: the response {lhs!r} is an expression; a transformed response (brms evaluates it, log(y) ~ x) is not "
                "supported: compute the column in the data frame and name it, or choose the family for the response as it is "
                "(ab.lognormal for log(y) ~ x with y positive; docs/families.md)")
        if not m:
            raise FormulaError(
                f"{formula!r}: expected 'response ~ terms'. Supported: "
                "'y ~ [1 +] x1 [+ x2 ...] [+ (1 | factor) ...]' and, for ab.binomial, "
                "'successes | trials(n) ~ [1 +] x1 [+ x2 ...] [+ (1 | factor) ...]'."
            )
        if fam.has_trials and not _dpar:
            raise FormulaError(
                f"{formula!r}: the {fam.name} family needs 'successes | trials(n) ~ ...' (brms syntax); "
                f"counts without a trials column are not a {fam.name} model."
            )
        response, rhs = m.group(1), m.group(2)
    from autobayes.term_algebra import expand_rhs

    expanded = expand_rhs(rhs, formula)                    # G03: R's term algebra (*, :, ^, -, repeats), in R's term order

    predictors: list[str] = []                             # main effects as written: numeric, categorical, transform and monotonic terms
    transforms: dict[str, Transform] = {}                  # the transform terms among them, by canonical name
    monotonics: dict[str, str] = {}                        # the monotonic terms among them (B03): canonical name -> column
    special_columns: dict[str, tuple[str, ...]] = {}       # the me() and mi() terms among them (C06): canonical name -> columns
    category_specific: dict[str, str] = {}                 # the cs() terms among them (D04): canonical name -> column
    special_products: dict = {}                            # G10: the special products among them: name -> special_terms.SpecialProduct
    ordered_terms: dict[str, str] = {}                     # the ordered() terms among them (F08): canonical name -> column
    group_terms: list[GroupTerm] = []
    group_pieces: list[str] = []                           # each group term as written, for the messages below
    groups: list[str] = []                                 # the factors of group_terms, for the checks below
    raw_interactions: list[tuple[tuple[str, ...], str]] = []   # (operands in order of appearance, piece as written); G03: any order
    offsets: list[tuple[Offset, str]] = []                 # (offset term, piece as written); at most one
    gps: list[tuple[GaussianProcess, str]] = []            # the Gaussian processes (C03): (term, piece as written)
    autocors: list = []                                    # (autocorrelation term, piece as written); at most one (C04)
    sars: list = []                                        # (SAR term, piece as written); at most one (F02b)
    fcors: list = []                                       # (fcor() term, piece as written); at most one (F03a)
    cars: list = []                                        # (CAR term, piece as written); at most one (F02a)
    timecors: list = []                                    # (residual correlation term, piece as written); at most one (F03b)
    saw_intercept_token = False
    remove_intercept = False

    def _main(name: str, piece: str, *, transform: Transform | None = None, call: bool = False) -> None:
        if transform is None and not call and not re.fullmatch(_IDENT, name):
            raise FormulaError(f"{piece!r}: {name!r} is not a column name")
        if name == response:
            raise FormulaError(f"{name!r}: the response cannot also be a predictor")
        if name in predictors:
            if transform is not None or call:
                hint = f" ({piece!r} spells {name!r} again)" if piece != name else ""
            else:
                hint = f" after expanding {piece!r} (a*b means a + b + a:b; write 'a + b + a:b' or 'a*b', not both)" if piece != name else ""
            raise FormulaError(f"{name!r}: duplicated predictor{hint}")
        predictors.append(name)

    for piece, written in expanded:
        if piece == "1":
            saw_intercept_token = True
            continue
        if piece == "0":
            remove_intercept = True
            continue
        _refuse_r_construct(piece)                              # F08: R's formula operators and brms's reserved names, by name
        gm = _GROUP_RE.match(piece)
        if gm:
            inner, bars, factor = gm.group(1).strip(), gm.group(2), gm.group(3).strip()
            for term in _parse_group_term(inner, bars, factor, piece, response, trials,   # '(1 | g)', '(1 + x || g)', '(1 | g:h)';
                                          tuple(p for p, _ in expanded)):                  # '(1 | g/h)' gives two
                group_terms.append(term)
                group_pieces.append(piece)
                groups.append(term.factor)
            continue
        if piece.startswith("("):
            raise FormulaError(f"{piece!r}: parenthesised term is not a '(1 | group)' or '(1 + x || group)' term")
        if "|" in piece:
            raise FormulaError(f"{piece!r}: a '|' term must be written '(1 | group)' or '(1 + x || group)'")
        om = _OFFSET_RE.match(piece)
        if om:                                                  # offset(col) or offset(log(col)), brms's offset(); G04: any
            inner = om.group(1).strip()                         # expression, and several offset() terms summed
            lm = _OFFSET_LOG_RE.match(inner)
            if lm:
                offset = Offset(lm.group(1), log=True)
            elif re.fullmatch(_IDENT, inner):
                offset = Offset(inner)
            else:
                offset = Offset(parts=(offset_expression(inner, piece),))
            for col in offset.columns:
                if col == response:
                    raise FormulaError(f"{piece!r}: the response {response!r} cannot be the offset")
                if trials is not None and col == trials:
                    raise FormulaError(f"{piece!r}: the trials column {trials!r} cannot be the offset")
            twin = next((p for o, p in offsets if o.expression == offset.expression), None)
            if twin is not None:                                # R's terms keep one of two identical offsets; written twice is a slip
                raise FormulaError(f"{piece!r}: the offset is written twice ({twin!r} and {piece!r}); R reads it once, so write it once")
            offsets.append((offset, piece))
            continue
        if _SAR_RE.match(piece):                                # brms's sar(M, type) (F02b)
            from autobayes.sar import parse_sar

            term = parse_sar(piece, formula)
            if term is None:
                raise FormulaError(f"{piece!r}: a SAR term is written sar(M, type = \"lag\") or sar(M, type = \"error\") (docs/spatial-sar.md)")
            sars.append((term, piece))
            continue
        if _FCOR_RE.match(piece):                               # brms's fixed residual covariance fcor(M) (F03a)
            from autobayes.fcor import parse_fcor

            fcors.append((parse_fcor(piece), piece))
            continue
        if _CAR_RE.match(piece):                                # brms's car() (F02a, docs/spatial-car.md)
            from autobayes.car import parse_car

            cars.append((parse_car(piece, formula), piece))
            continue
        if _TIMECOR_RE.match(piece):                            # brms's unstr() and cosy() (F03b, autobayes.timecor)
            from autobayes.timecor import parse_timecor

            timecors.append((parse_timecor(piece, formula), piece))
            continue
        if _AUTOCOR_RE.match(piece):                            # brms's ar(), ma(), arma() (C04)
            from autobayes.autocor import parse_autocor

            term = parse_autocor(piece, formula)
            if term is None:
                raise FormulaError(f"{piece!r}: an autocorrelation term is written ar(...), ma(...) or arma(...) (docs/autocorrelation.md)")
            autocors.append((term, piece))
            continue
        colons = _split_top_level(piece, ":")
        if len(colons) > 1:                                     # an interaction a:b[:c ...] of R's term algebra (G03: expand_rhs)
            factors = [f.strip() for f in colons]
            piece = written                                     # the messages below quote the term as the formula writes it
            if any(_MO_RE.match(side) or _ME_RE.match(side) for side in factors):   # G10: brms's special term of an interaction
                from autobayes.special_terms import parse_product

                sp = parse_product(factors, piece, response, trials)
                _main(sp.written, piece, call=True)
                special_products[sp.written] = sp
                continue
            for side in factors:
                if side == response or (trials is not None and side == trials):
                    raise FormulaError(f"{piece!r}: the response or trials column cannot enter an interaction")
                if _OFFSET_RE.match(side):
                    raise FormulaError(
                        f"{piece!r}: offset() cannot enter an interaction; an offset is a known column added to the linear "
                        "predictor with no coefficient"
                    )
                if _MO_RE.match(side):
                    raise FormulaError(
                        f"{piece!r}: an interaction with a monotonic term ({side!r}) is not supported: brms's "
                        "mo(x):z gives each interaction its own coefficient (and mo(x):mo(w) a simplex per factor), which is not "
                        "verified here (docs/monotonic.md, divergence D40)"
                    )
                if _CS_RE.match(side):                              # D04
                    raise FormulaError(
                        f"{piece!r}: an interaction with a category-specific term ({side!r}) is not supported: brms's "
                        "cs(x):z is not verified here; compute the product column in the data frame and write cs(<column>) "
                        "(docs/ordinal-categorical.md, divergence D89)"
                    )
                if _GP_RE.match(side):
                    raise FormulaError(
                        f"{piece!r}: an interaction with a Gaussian process ({side!r}) is not supported; a Gaussian "
                        "process that changes with another variable is brms's gp(x, by = z), which is not offered either "
                        "(docs/gaussian-processes.md, divergence D64)"
                    )
                if _ME_RE.match(side) or _MI_RE.match(side):        # C06
                    which = ("a measurement-error term", "D73") if _ME_RE.match(side) else ("a missing-value term", "D72")
                    raise FormulaError(
                        f"{piece!r}: an interaction with {which[0]} ({side!r}) is not supported: brms gives it a "
                        "special coefficient of its own times the product, which is not verified here "
                        f"(docs/missing-and-measurement-error.md, divergence {which[1]})"
                    )
                if _ORDERED_RE.match(side):                         # F08
                    raise FormulaError(
                        f"{piece!r}: an interaction with an ordered factor ({side!r}) is not supported: brms gives each "
                        "of its polynomial contrasts its own interaction column, which no frozen case verifies here "
                        "(docs/ordered-factors.md, divergence D168)"
                    )
                if "(" in side or ")" in side:
                    if parse_transform(side) is None and not is_expression_term(side):
                        raise FormulaError(f"{side!r}: {SUPPORTED_TRANSFORMS}")
                    raise FormulaError(
                        f"{piece!r}: an interaction with a transformed term ({side!r}) is not supported; "
                        "compute the column in the data frame and interact the column instead."
                    )
            raw_interactions.append((tuple(factors), written))
            continue
        csm = _CS_RE.match(piece)
        if csm:                                                 # brms's category-specific effect cs(col) (D04; D08 parked it, D107)
            if not fam.category_specific:
                from autobayes.families import FAMILIES

                offering = [name for name, other in FAMILIES.items() if other.category_specific]
                raise FormulaError(
                    f"{piece!r}: brms's category-specific effect cs() is not supported for the {fam.name} family: brms takes it in its "
                    f"ordinal families, and this library in the {', '.join(offering)} families (one coefficient per threshold, brms's "
                    "bcs; docs/ordinal-categorical.md, divergence D89)"
                )
            inner = csm.group(1).strip()
            sides = [a.strip() for a in _split_top_level(inner, "+")]   # G10: cs(x + z), one cs() term per variable
            if not all(re.fullmatch(_IDENT, a) for a in sides):
                raise FormulaError(
                    f"{piece!r}: cs() takes column names joined by '+' here, not {inner!r}; brms's cs(1) in the population-level formula, "
                    "interactions and expressions inside cs() are not supported (docs/ordinal-categorical.md, divergence D89)"
                )
            for inner in sides:                                 # (the families that take cs() have no trials())
                if inner == response:
                    raise FormulaError(f"{piece!r}: the response {response!r} cannot be a category-specific predictor")
                _main(f"cs({inner})", piece, call=True)            # under its canonical spelling, 'cs( x )' duplicates 'cs(x)'
                category_specific[f"cs({inner})"] = inner
            continue
        gpm = _GP_RE.match(piece)
        if gpm:                                                 # brms's Gaussian process gp(x), gp(x, k = 10, c = 5/4) (C03)
            gp = _parse_gp(piece, gpm.group(1), response, trials)
            twin = next(((p, c) for g, p in gps for c in gp.columns if c in g.columns), None)
            if twin is not None:                                # G09: any input shared with an earlier process
                raise FormulaError(f"{piece!r}: a second Gaussian process of {twin[1]!r} (after {twin[0]!r}); one gp() per column here")
            clash = next((p for g, p in gps if g.key == gp.key), None)
            if clash is not None:                               # G09: gp(o2b2) and gp(o2, b2) would share their names
                raise FormulaError(f"{piece!r} and {clash!r} would share the name {gp.key!r} of their parameters (sdgp_{gp.key}); "
                                   "rename a column")
            gps.append((gp, piece))
            continue
        mm = _MO_RE.match(piece)
        if mm:                                                  # brms's monotonic effect mo(col) (B03)
            inner = mm.group(1).strip()
            if len(_split_top_level(inner, ",")) > 1 or _dpar:  # G10: mo(x, id = "a"), and mo() in a distributional formula, are
                from autobayes.special_terms import SpecialProduct, mo_call, mo_name   # special products (docs/special-term-ext.md)

                column, mo_id = mo_call(piece, piece)
                for col, what in ((response, "the response"), (trials, "the trials column")):
                    if column == col:
                        raise FormulaError(f"{piece!r}: {what} {col!r} cannot be a monotonic predictor")
                sp = SpecialProduct((mo_name(column, mo_id),))
                _main(sp.written, piece, call=True)
                special_products[sp.written] = sp
                continue
            if not re.fullmatch(_IDENT, inner):
                raise FormulaError(
                    f"{piece!r}: mo() takes a column name here, not an expression ({inner!r}; brms evaluates one): compute the "
                    "column in the data frame and write mo(<column>) (docs/monotonic.md, divergence D42)"
                )
            if inner == response:
                raise FormulaError(f"{piece!r}: the response {response!r} cannot be a monotonic predictor")
            if trials is not None and inner == trials:
                raise FormulaError(f"{piece!r}: the trials column {trials!r} cannot be a monotonic predictor")
            _main(f"mo({inner})", piece, call=True)                # under its canonical spelling, so 'mo( x )' duplicates 'mo(x)'
            monotonics[f"mo({inner})"] = inner
            continue
        me = _ME_RE.match(piece)
        if me:                                                  # brms's measurement error me(x, sdx) (C06)
            args = [a.strip() for a in _split_top_level(me.group(1), ",")] if me.group(1).strip() else []
            me_gr = None
            if len(args) == 3 and re.match(rf"^gr\s*=", args[2]):   # G10: me(x, sdx, gr = g), latent values per level of g
                from autobayes.special_terms import me_call

                me_gr = me_call(piece, piece)[2]
                args = args[:2]
            named = [a for a in args if re.match(rf"^{_IDENT}\s*=", a)]
            if named or len(args) > 2:
                raise FormulaError(
                    f"{piece!r}: me() takes the noisy column, the column of its known standard deviations and optionally brms's gr, "
                    "me(x, sdx) or me(x, sdx, gr = g) (docs/missing-and-measurement-error.md, divergence D73)"
                )
            if len(args) != 2:
                raise FormulaError(f"{piece!r}: me() takes two column names, the noisy values and their known standard deviations, "
                                   "me(x, sdx) (brms's me())")
            bad = [a for a in args if not re.fullmatch(_IDENT, a)]
            if bad:
                raise FormulaError(
                    f"{piece!r}: me() takes column names here, not expressions ({bad[0]!r}; brms evaluates one): compute the "
                    "column in the data frame and write me(<column>, <noise column>) (docs/missing-and-measurement-error.md, "
                    "divergence D73)"
                )
            x, sdx = args
            for col in (x, sdx, *((me_gr,) if me_gr else ())):
                if col == response:
                    raise FormulaError(f"{piece!r}: the response {response!r} cannot be read by me()")
                if trials is not None and col == trials:
                    raise FormulaError(f"{piece!r}: the trials column {trials!r} cannot be read by me()")
            if x == sdx:
                raise FormulaError(f"{piece!r}: the noisy column and the column of its standard deviations must differ")
            if me_gr in (x, sdx):                               # G10
                raise FormulaError(f"{piece!r}: gr's column {me_gr!r} is the noisy column or its noise column; they must differ")
            name = f"me({x}, {sdx})" if me_gr is None else f"me({x}, {sdx}, gr = {me_gr})"
            _main(name, piece, call=True)                         # under its canonical spelling, 'me(x,sdx)' is 'me(x, sdx)'
            special_columns[name] = (x, sdx, *((me_gr,) if me_gr else ()))
            continue
        mi = _MI_RE.match(piece)
        if mi:                                                  # brms's missing values mi(col) (C06)
            inner = mi.group(1).strip()
            if len(_split_top_level(inner, ",")) > 1:
                raise FormulaError(
                    f"{piece!r}: mi() takes one column here; brms's idx argument (mi(x, idx), the rows of x's own formula that "
                    "each row of this one reads) is not supported (docs/missing-and-measurement-error.md, "
                    "divergence D72)"
                )
            if not re.fullmatch(_IDENT, inner):
                raise FormulaError(
                    f"{piece!r}: mi() takes a column name here, the response of another formula of the model, written "
                    "'<column> | mi() ~ ...' (docs/missing-and-measurement-error.md, divergence D72)"
                )
            if inner == response:
                raise FormulaError(f"{piece!r}: the response {response!r} cannot be its own mi() predictor")
            if trials is not None and inner == trials:
                raise FormulaError(f"{piece!r}: the trials column {trials!r} cannot be an mi() predictor")
            _main(f"mi({inner})", piece, call=True)
            special_columns[f"mi({inner})"] = (inner,)
            continue
        orm = _ORDERED_RE.match(piece)
        if orm:                                                 # F08: R's ordered(col), polynomial contrasts (docs/ordered-factors.md)
            inner = orm.group(1).strip()
            if not re.fullmatch(_IDENT, inner):
                raise FormulaError(f"{piece!r}: ordered() takes one column name here, not {inner!r} (brms evaluates an expression): "
                                   "compute the column in the data frame and write ordered(<column>) (docs/ordered-factors.md)")
            if inner in (response, trials):
                raise FormulaError(f"{piece!r}: the {'response' if inner == response else 'trials column'} {inner!r} cannot be an "
                                   "ordered factor predictor")
            _main(f"ordered({inner})", piece, call=True)            # under its canonical spelling, 'ordered( z )' is 'ordered(z)'
            ordered_terms[f"ordered({inner})"] = inner
            continue
        sm = _SMOOTH_RE.match(piece)
        if sm:                                                  # F08: brms's smooth terms, refused by name (not as a transform)
            raise FormulaError(
                f"{piece!r}: brms's smooth term {sm.group(1)}() (mgcv's penalised splines, a basis whose coefficients have their own "
                "standard deviation, brms's sds_ and zs_) is not supported; a smooth function of one column can be approached with "
                "gp(col) or with polynomial terms I(col^2) (docs/gaussian-processes.md, docs/transforms.md)")
        if "(" in piece or ")" in piece:                       # an in-formula transform, log(col), I(col^2), ... (A05)
            tr = parse_transform(piece) or expression_term(piece)   # G04: any other expression of the grammar, scale(), poly(), factor()
            for col in tr.columns:
                if col == response:
                    raise FormulaError(f"{piece!r}: the response {response!r} cannot be transformed into a predictor")
                if trials is not None and col == trials:
                    raise FormulaError(f"{piece!r}: the trials column {trials!r} cannot be transformed into a predictor")
            _main(tr.term, piece, transform=tr)                   # under its canonical spelling, so 'log( x )' duplicates 'log(x)'
            transforms[tr.term] = tr
            continue
        _main(piece, piece)

    if saw_intercept_token and remove_intercept:
        raise FormulaError(f"{formula!r}: conflicting intercept inclusion/removal; use '0 + terms' or 'terms - 1'")
    coded = [n for n, tr in transforms.items() if isinstance(tr, expressions.Expression) and tr.form in ("factor", "logical")]
    if remove_intercept and coded:                           # G04: R's full-rank coding of the first factor, not verified (D182)
        raise FormulaError(
            f"{formula!r}: {coded[0]!r} in a formula without an intercept is not supported: R codes the first factor (a logical "
            "included) of a '0 +' formula with one indicator per level, which no frozen case verifies here; keep the intercept, or "
            "declare the column categorical (docs/expressions.md, divergence D182)")
    made = [n for n, tr in transforms.items() if isinstance(tr, expressions.Expression)]
    if _dpar and made:                                       # G04: in a distributional formula, not verified (D182)
        raise FormulaError(
            f"{formula!r}: the in-formula transform {made[0]!r} in a distributional parameter's formula is not supported: no frozen "
            "case verifies it; compute the column in the data frame and name it (docs/expressions.md, divergence D182)")

    shared = next((p for t, p in zip(group_terms, group_pieces) if t.thresholds
                   and sum(1 for o in group_terms if set(o.operands) & set(t.operands)) > 1), None)
    if shared is not None or (any(t.thresholds for t in group_terms) and sum(t.custom for t in group_terms) > 1):   # G10
        raise FormulaError(f"{formula!r}: {shared or 'the category-specific group-level term'} next to another group-level term of its "
                           "factor, or of a term the model builds itself (mm(), gr() options), is not supported: no frozen brms case "
                           "verifies the pair (docs/special-term-ext.md, divergence D89)")
    group_terms, group_pieces = _merge_factor_terms(group_terms, group_pieces, formula)   # G05a: one factor in several terms
    operands_all = list(dict.fromkeys(c for t in group_terms for c in t.operands))   # every column a grouping factor reads

    if remove_intercept and not predictors and not raw_interactions and not gps:   # 'y ~ 0 + gp(x)' leaves the GP (C03); G03: 0 + x:z
        raise FormulaError(f"{formula!r}: no intercept requires at least one population-level predictor")
    seen_partition: dict[frozenset, int] = {}                # a factor, or the same pair of columns in either order, once
    for i, (term, piece) in enumerate(zip(group_terms, group_pieces)):
        key = frozenset(term.operands)
        if key not in seen_partition:
            seen_partition[key] = i
            continue
        other, other_piece = group_terms[seen_partition[key]], group_pieces[seen_partition[key]]
        raise FormulaError(
            f"{formula!r}: '{piece}' groups by the same columns as '{other_piece}' ({term.factor!r} and {other.factor!r} "
            "induce the same partition of the rows); keep one of them"
        )
    if len(predictors) == 0 and not raw_interactions and not saw_intercept_token and not gps and not group_terms:   # G03: 'y ~ x:w'
        raise FormulaError(                                                       # has terms; G05a: y ~ (1 + x | g) implies the intercept
            f"{formula!r}: no population-level predictor; write 'y ~ 1 + (1 | group)' "
            "for an intercept-only model."
        )
    transform_columns = [c for tr in transforms.values() for c in tr.columns]   # the raw columns the transform terms read
    mo_columns = list(monotonics.values())                           # and the monotonic terms (B03)
    gp_columns = [g.column for g, _ in gps]                          # and the Gaussian processes (C03)
    special_cols = [c for cols in special_columns.values() for c in cols]   # and the me() and mi() terms (C06)
    special_cols += list(category_specific.values())                 # and the cs() terms (D04)
    special_cols += list(ordered_terms.values())                     # and the ordered() terms (F08)
    special_cols += [c for sp in special_products.values() for c in sp.operands if c not in special_cols]   # and G10's special terms
    for col in operands_all:
        if (col in predictors or col in transform_columns or col in mo_columns or col in gp_columns or col in special_cols
                or col == response):
            raise FormulaError(f"{col!r}: the grouping factor cannot also be a predictor or the response")
    for term, piece in zip(group_terms, group_pieces):       # D08: an mm() term's weights and a gr() term's by column
        for col in (*term.weights, *((term.by,) if term.by is not None else ())):
            if (col in predictors or col in transform_columns or col in mo_columns or col in gp_columns or col in special_cols
                    or col in operands_all):
                raise FormulaError(f"{piece!r}: {col!r} is a {'weight' if col in term.weights else 'by'} column of the group term and "
                                   "cannot also be a predictor or a grouping column")
        for col in (c for coef in term.slopes for c in (mmc_columns(coef) or ())):   # G05b: an mmc() column
            if col in operands_all:
                raise FormulaError(f"{piece!r}: {col!r}, a column of an mmc() coefficient, cannot also be a grouping column")
    ids: dict[str, GroupTerm] = {}
    for term, piece in zip(group_terms, group_pieces):       # D08: one grouping factor per correlation ID, as brms requires
        if term.id is None:
            continue
        if term.id in ids:
            raise FormulaError(f"{formula!r}: the correlation ID {term.id!r} is used by '{ids[term.id].canonical}' and '{piece}' in one "
                               "formula; brms writes the coefficients of one factor in one term ('Can only combine group-level terms "
                               "of the same grouping factors' for different factors); docs/multi-membership-and-by.md, divergence D106")
        ids[term.id] = term
    custom = [(t, p) for t, p in zip(group_terms, group_pieces) if t.custom]
    if custom:                                               # D08: mm() and gr(by = ) next to the terms no frozen case verifies with them
        t, p = custom[0]                                     # G05b: and gr(cov = ), gr(dist = "student")
        what = ("the multi-membership term" if t.is_mm else "the term with gr(by = )" if t.by is not None else
                "the term with gr(cov = )" if t.cov is not None else "the term with gr(dist = \"student\")")
        rows = "D104, D105" if t.is_mm and not t.slopes and not t.unscaled or t.by is not None else "D186"
        if t.thresholds:                                     # G10: (cs(1) | g)
            what, rows = "the category-specific term", "D89"
        others = ([f"the monotonic term {next(iter(monotonics))!r}"] if monotonics else []) + [f"the Gaussian process {g.term!r}" for g, _ in gps]
        others += [f"the term {name!r}" for name in special_columns] + [f"the autocorrelation term {a.term!r}" for a, _ in autocors]
        others += [f"the residual correlation term {t.term!r}" for t, _ in timecors]   # F03b
        others += [f"the addition term {a.term!r}" for a in additions]
        doc = "docs/multi-membership-and-by.md" if rows != "D186" else "docs/gr-cov-dist.md"
        doc = "docs/special-term-ext.md" if t.thresholds else doc   # G10
        if others:
            raise FormulaError(f"{formula!r}: {what} '{p}' next to {others[0]} is not supported: no frozen brms case "
                               f"verifies the pair ({doc}, divergence{'s' if ',' in rows else ''} {rows})")
        if t.thresholds and not fam.category_specific:   # G10: (cs(1) | g) in the families that take cs() (D89)
            raise FormulaError(f"{formula!r}: '{p}' is not available for the {fam.name} family: brms's category-specific terms belong to "
                               "the acat, sratio and cratio families here (docs/ordinal-categorical.md, divergence D89)")
        if not t.thresholds and (fam.link not in ("identity", "log") or not fam.monotonic or fam.per_category or fam.thresholds
                                 or fam.mixture):
            raise FormulaError(
                f"{formula!r}: {what} '{p}' is not available for the {fam.name} family ({fam.link} link): it is added to the linear "
                "predictor as the library builds it and checked there under the identity and log links, for the families whose "
                f"linear predictor takes such terms ({doc}, divergence{'s' if ',' in rows else ''} {rows})")
    if trials is not None and (trials in predictors or trials in operands_all):
        raise FormulaError(f"{trials!r}: the trials column cannot also be a predictor or the grouping factor")
    offset = offsets[0][0] if len(offsets) == 1 else (Offset(parts=tuple(o.expression for o, _ in offsets)) if offsets else None)
    autocor = None
    if autocors:                                             # C04: one autocorrelation term, for a family that takes it (D70)
        from autobayes.autocor import check_autocor

        if len(autocors) > 1:
            raise FormulaError(
                f"{formula!r}: {autocors[0][1]!r} and {autocors[1][1]!r}: one autocorrelation term per formula (brms: 'Can only "
                "model one term per autocorrelation class'); write arma(time, gr, p, q) for an AR and an MA part"
            )
        autocor = autocors[0][0]
        check_autocor(autocor, autocors[0][1], response=response, trials=trials, fam=fam, additions=additions, formula=formula)
        if gps:                                              # C03: not verified together (brms accepts the pair; D70)
            raise FormulaError(
                f"{formula!r}: the autocorrelation term {autocor.term!r} next to the Gaussian process {gps[0][0].term!r} is not "
                "supported: no frozen brms case verifies the pair (brms takes it, the residuals then those of the "
                "predictor with the process); docs/autocorrelation.md, divergence D70"
            )
    car = None
    if cars:                                                 # F02a: one CAR term, for a family that takes it, alone (D141)
        from autobayes.car import check_car

        if len(cars) > 1:
            raise FormulaError(f"{formula!r}: {cars[0][1]!r} and {cars[1][1]!r}: one car() term per formula (brms: 'Can only model "
                               "one term per autocorrelation class')")
        car = cars[0][0]
        others = ([f"the addition term {a.term!r}" for a in additions] + [f"the autocorrelation term {a.term!r}" for a, _ in autocors]
                  + [f"the monotonic term {name!r}" for name in monotonics] + [f"the Gaussian process {g.term!r}" for g, _ in gps]
                  + [f"the term {name!r}" for name in (*special_columns, *category_specific)]
                  + [f"the group term '{t.canonical}'" for t in group_terms if t.custom]
                  + [f"the SAR term {s.term!r}" for s, _ in sars] + [f"the fixed residual covariance {f.term!r}" for f, _ in fcors])
        check_car(car, cars[0][1], response=response, trials=trials, fam=fam, others=others, formula=formula)
    timecor = None
    if timecors:                                             # F03b: one residual correlation term, for a family that takes it
        from autobayes.timecor import check_timecor

        if len(timecors) > 1:
            raise FormulaError(f"{formula!r}: {timecors[0][1]!r} and {timecors[1][1]!r}: one residual correlation term per formula"
                               " (docs/unstr-cosy.md, divergence D146)")
        timecor = timecors[0][0]
        others = ([f"the Gaussian process {g.term!r}" for g, _ in gps] + [f"the term {name!r}" for name in special_columns]
                  + [f"the autocorrelation term {a.term!r}" for a, _ in autocors] + [f"the SAR term {t.term!r}" for t, _ in sars]
                  + [f"the fixed residual covariance {t.term!r}" for t, _ in fcors] + [f"the CAR term {t.term!r}" for t, _ in cars])
        check_timecor(timecor, timecors[0][1], response=response, trials=trials, fam=fam, additions=additions, formula=formula,
                      others=others)
    for name, cols in special_columns.items():                # C06: a column me() or mi() reads is read by nothing else
        elsewhere = [*(p for p in predictors if p != name and p not in special_columns), *transform_columns, *mo_columns, *gp_columns,
                     *(c for other, oc in special_columns.items() if other != name for c in oc),
                     *(offset.columns if offset is not None else ()), *(c for a in additions for c in a.columns),
                     *(c for ops, _ in raw_interactions for c in ops)]
        shared = [c for c in cols if c in elsewhere]
        if shared:
            raise FormulaError(
                f"{formula!r}: {shared[0]!r} is read by {name!r} and by another term of the formula; a column inside me() or "
                "mi() is read by that term alone (docs/missing-and-measurement-error.md)"
            )
    for name, col in category_specific.items():                # D04: a column inside cs() is read by that term alone
        elsewhere = [*(p for p in predictors if p != name and p not in category_specific), *transform_columns, *mo_columns, *gp_columns,
                     *(c for cols in special_columns.values() for c in cols), *(offset.columns if offset is not None else ()),
                     *(c for a in additions for c in a.columns), *(c for ops, _ in raw_interactions for c in ops),
                     *(s for t in group_terms for s in t.slopes)]
        if col in elsewhere:
            raise FormulaError(
                f"{formula!r}: {col!r} is read by {name!r} and by another term of the formula; a column inside cs() is read by that "
                "term alone (brms accepts x + cs(x), whose b_x and bcs_x are not separately identified; "
                "docs/ordinal-categorical.md, divergence D89)"
            )
    for name, col in ordered_terms.items():                   # F08: a column inside ordered() is read by that term alone
        elsewhere = [*(p for p in predictors if p != name and p not in ordered_terms), *transform_columns, *mo_columns, *gp_columns,
                     *(c for cols in special_columns.values() for c in cols), *category_specific.values(),
                     *(c for other, oc in ordered_terms.items() if other != name for c in [oc]),
                     *(offset.columns if offset is not None else ()), *(c for a in additions for c in a.columns),
                     *(c for ops, _ in raw_interactions for c in ops), *(s for t in group_terms for s in t.slopes)]
        if col in elsewhere:
            raise FormulaError(f"{formula!r}: {col!r} is read by {name!r} and by another term of the formula; a column inside ordered() "
                               "is read by that term alone here (docs/ordered-factors.md, divergence D168)")
    # A derived factor's column (g_h) is added to the fitted frame: it must not shadow a column the formula uses.
    in_use = {response, *predictors, *transform_columns, *mo_columns, *gp_columns, *special_cols, *operands_all,
              *(c for ops, _ in raw_interactions for c in ops),
              *([trials] if trials is not None else []),
              *(offset.columns if offset is not None else ()), *(c for a in additions for c in a.columns)}
    in_use |= {c for t in group_terms for c in t.slopes if re.fullmatch(_IDENT, c)}   # G05a: a slope's column (one without a population term)
    in_use |= set(autocor.columns) if autocor is not None else set()   # the time and series columns (C04)
    in_use |= set(car.columns) if car is not None else set()   # the column of locations (F02a)
    in_use |= set(timecor.columns) if timecor is not None else set()   # the time and grouping columns (F03b)
    derived_columns: dict[str, GroupTerm] = {}
    for term in group_terms:
        if not term.derived:
            continue
        if term.column in derived_columns:
            raise FormulaError(
                f"{formula!r}: the derived grouping factors {derived_columns[term.column].factor!r} and {term.factor!r} would "
                f"both be handed to Bambi as the column {term.column!r}; rename one of the columns"
            )
        if term.column in in_use:
            raise FormulaError(
                f"{formula!r}: the derived grouping factor {term.factor!r} is handed to Bambi as the column {term.column!r}, "
                "which is also a column of the formula; rename that column"
            )
        derived_columns[term.column] = term
    if offset is not None and any(c in operands_all for c in offset.columns):
        col = next(c for c in offset.columns if c in operands_all)
        raise FormulaError(
            f"{offsets[0][1]!r}: the grouping factor {col!r} cannot be the offset; an offset is a known "
            "numeric column added to the linear predictor"
        )

    if isinstance(categorical, Mapping):                     # a transform applies to a numeric column, never to a declared categorical one
        for name, tr in transforms.items():
            for col in tr.columns:
                if col in categorical:
                    raise FormulaError(f"{name!r}: {col!r} is declared categorical; an in-formula transform applies to a numeric column")
        for name, col in monotonics.items():                 # nor does mo(), which reads the column's own values (B03)
            if col in categorical:
                raise FormulaError(f"{name!r}: {col!r} is declared categorical; mo() reads it as an ordinal predictor (whole numbers "
                                   "or an ordered pandas Categorical), and one column cannot be both")
        for g, piece in gps:                                 # nor does gp(), whose input is a number (C03; G09: each input)
            for col in g.columns:
                if col in categorical:
                    raise FormulaError(f"{piece!r}: {col!r} is declared categorical; the input of a Gaussian process is a numeric "
                                       "column, and one column cannot be both")
        for name, cols in special_columns.items():           # nor do me() and mi(), which read numbers (C06)
            declared = [c for c in cols if c in categorical]
            if declared:
                raise FormulaError(f"{name!r}: {declared[0]!r} is declared categorical; {name.split('(')[0]}() reads numbers")
        for name, col in ordered_terms.items():              # nor does ordered(), which declares the column a factor itself (F08)
            if col in categorical:
                raise FormulaError(f"{name!r}: {col!r} is declared categorical; ordered() reads it as an ordered factor with polynomial "
                                   "contrasts itself, and one column cannot be both (docs/ordered-factors.md)")
    if special_products:                                     # G10: each special product's factor and coding (special_terms.resolve)
        from autobayes.special_terms import resolve

        special_products = resolve(special_products, categorical, {*predictors, *(":".join(ops) for ops, _ in raw_interactions)},
                                   {n: c for n, c in special_columns.items() if n.startswith("me(")}, formula,
                                   response if _dpar else None)
    # G03: a factor may enter interactions only, after the main effects in the order the formula names it
    inner_only = list(dict.fromkeys(c for ops, _ in raw_interactions for c in ops if c not in predictors))
    inner_only += [sp.factor for sp in special_products.values() if sp.factor is not None and sp.factor not in [*predictors, *inner_only]]
    inner_only += [c for c in category_specific.values() if isinstance(categorical, Mapping) and c in categorical]   # G10: cs(z)
    categoricals = _normalise_categorical(categorical, [*predictors, *inner_only], response, operands_all, trials, formula)
    if ordered_terms:                                        # F08: ordered(col)'s factor, in formula order with the declared ones
        own = {name: Categorical(name=col, reference="", coding="poly", term=name) for name, col in ordered_terms.items()}
        declared = {c.name: c for c in categoricals}
        categoricals = tuple(own[p] if p in own else declared[p] for p in [*predictors, *inner_only] if p in own or p in declared)
    if offset is not None and any(c.name in offset.columns for c in categoricals):
        col = next(c.name for c in categoricals if c.name in offset.columns)
        raise FormulaError(
            f"{offsets[0][1]!r}: {col!r} is declared categorical; an offset is a known numeric column added "
            "to the linear predictor"
        )
    if remove_intercept and categoricals and categoricals[0].name in [*predictors, *ordered_terms.values()]:   # G03: a main effect
        if categoricals[0].is_poly:                          # F08: R codes the first factor of a '0 +' formula by indicators
            raise FormulaError(
                f"{formula!r}: '{categoricals[0].term_name}' is the first factor of a formula without an intercept, which R codes with "
                "one indicator per level rather than polynomial contrasts; declare the column instead, categorical="
                f"{{{categoricals[0].name!r}: <level>}}, for that coding (docs/ordered-factors.md)")
        categoricals = (replace(categoricals[0], full_rank=True), *categoricals[1:])
    cat_names = {c.name for c in categoricals}
    for ops, piece in raw_interactions:
        for side in ops:
            if not re.fullmatch(_IDENT, side):
                raise FormulaError(f"{piece!r}: {side!r} is not a column name")
            if side in operands_all:
                raise FormulaError(f"{piece!r}: the grouping factor {side!r} cannot enter a fixed interaction")
            if side == response or (trials is not None and side == trials):
                raise FormulaError(f"{piece!r}: the response or trials column cannot enter an interaction")
    from autobayes.term_algebra import Product, factor_coding, r_variable_order

    # G03: the variables of a term in brms's order, and R's coding of each factor of an interaction (term_algebra)
    order = r_variable_order([(p,) for p in predictors] + [ops for ops, _ in raw_interactions])
    ordered_ops = [tuple(sorted(ops, key=order.__getitem__)) for ops, _ in raw_interactions]
    full = factor_coding([(p,) for p in predictors] + ordered_ops, cat_names, not remove_intercept, formula)[len(predictors):]
    interactions: list[str] = []                             # canonical interaction names, in R's term order
    inter_terms: list[PopTerm] = []
    for (ops, _), names, indicators in zip(raw_interactions, ordered_ops, full):
        if len(ops) == 2 and all(s in predictors for s in ops):   # A04: two main effects, both coded by contrasts
            left, right = ops
            cats = [s for s in (left, right) if s in cat_names]
            if len(cats) == 1:                                       # x:z: numeric first, as the term model has always spelled it
                name = f"{[s for s in (left, right) if s not in cat_names][0]}:{cats[0]}"
            else:                                                    # x:w, z:h: main-effect order, as R orders a term's variables
                name = ":".join(sorted((left, right), key=predictors.index))
            interactions.append(name)
            inter_terms.append(pop_term(name, "interaction", categoricals))
            continue
        prod = Product(":".join(names), names, full=tuple(v for v in names if v in indicators),           # G03: any other
                       contrasts=tuple(v for v in names if v in cat_names and v not in indicators))       # interaction
        interactions.append(prod.term)
        inter_terms.append(PopTerm(prod.term, "product", (prod.term,), product=prod))
    parts = ([*predictors, *interactions] + [g.term for g, _ in gps] + ([offset.term] if offset is not None else [])
             + [t.canonical for t in group_terms])
    parts += [autocor.term] if autocor is not None else []        # the autocorrelation term, last (C04)
    if len(sars) > 1:                                             # F02b: brms refuses two as well
        raise FormulaError(f"{formula!r}: {sars[0][1]!r} and {sars[1][1]!r}: one SAR term per formula (brms: 'Can only model one "
                           "term per autocorrelation class')")
    sar = sars[0][0] if sars else None
    parts += [sar.term] if sar is not None else []                # the SAR term, after it (F02b)
    parts += [fcors[0][0].term] if fcors else []                  # the fixed residual covariance, after it (F03a)
    parts += [car.term] if car is not None else []                # the CAR term, last (F02a)
    parts += [timecor.term] if timecor is not None else []        # the residual correlation term, last (F03b)
    canonical_rhs = " + ".join(parts) if parts else "1"           # intercept-only population model: 'y ~ 1'
    if remove_intercept:
        canonical_rhs = "0 + " + canonical_rhs
    kinds = {**{p: "transform" for p in transforms}, **{p: "monotonic" for p in monotonics}, **{p: "categorical" for p in cat_names},
             **{p: "measurement_error" if p.startswith("me(") else "missing" for p in special_columns},   # C06
             **{p: "category_specific" for p in category_specific}}                                     # D04
    if special_products:                                     # G10: a special product's term carries its SpecialProduct
        from autobayes.special_terms import special_term
    pop_terms = (*(t for p in predictors for t in ((special_term(special_products[p]),) if p in special_products else
                                                  (pop_term(p, kinds.get(p, "numeric"), categoricals),) if p not in ordered_terms
                                                  else contrast_terms(_find_categorical(categoricals, ordered_terms[p])))),
                 *inter_terms)
    spec = ModelSpec(
        formula=formula.strip(), response=response, intercept=not remove_intercept, trials=trials,
        rhs=canonical_rhs, categoricals=categoricals, pop_terms=pop_terms, group_terms=tuple(group_terms),
        offset=offset, additions=additions, gp_terms=tuple(g for g, _ in gps), autocor=autocor, sar=sar, car=car, timecor=timecor,
        fcor=fcors[0][0] if fcors else None,
    )
    spec = _resolve_group_slopes(spec, group_pieces, formula)   # G05a: each varying slope against the population-level terms
    if sar is not None:                                      # F02b: the family and the terms next to it (D143)
        from autobayes.sar import check_sar

        check_sar(spec, fam, formula)
    if fcors:                                                # F03a: one term, a family that takes it, nothing unverified beside it
        from autobayes.fcor import check_fcor

        check_fcor(spec, fam, [p for _, p in fcors], formula)
    if spec.gp_terms and fam.per_category:                   # one linear predictor per category (C03)
        raise FormulaError(
            f"{formula!r}: a Gaussian process ({spec.gp_terms[0].term}) is not available for the {fam.name} family: brms would give "
            "each non-reference category its own Gaussian process, which is not supported (docs/gaussian-processes.md, "
            "divergence D64)"
        )
    _check_special_terms(spec, fam, formula)                 # C06: me() and mi() where a frozen brms case verifies them
    if spec.sp_terms:                                        # G10: special products where a frozen brms case verifies them
        from autobayes.special_terms import check_context
        check_context(spec, fam, formula, dpar=_dpar)
    if spec.mo_terms and not fam.monotonic:                  # mo() where a frozen brms case verifies it (B03)
        from autobayes.families import FAMILIES

        offering = [name for name, other in FAMILIES.items() if other.monotonic]
        raise FormulaError(
            f"{formula!r}: the monotonic term {spec.mo_terms[0].name!r} is not available for the {fam.name} family; brms's mo() is "
            f"verified here for the {', '.join(offering) or 'no'} famil{'y' if len(offering) == 1 else 'ies'} "
            "(docs/monotonic.md, divergence D42)"
        )
    if fam.check_formula is not None and not _dpar:         # a family that does not take every formula (B05); G06: of its response
        fam.check_formula(spec)                              # formula (the cumulative disc's may drop its intercept, 'disc ~ 0 + x')
    if spec.addition("thres") is not None:                   # F06b: what combines with grouped thresholds
        from autobayes.grouped_thresholds import check_thres
        check_thres(spec, formula)
    with_id = next((t for t in spec.group_terms if t.id is not None), None)
    if with_id is not None and not _ids:                     # D08: an ID is shared with a distributional formula of a list
        raise FormulaError(
            f"{formula!r}: the correlation ID {with_id.id!r} of '{with_id.canonical}' is offered between the response formula and a "
            f"distributional formula of a list, ['y ~ x + (1 + x |{with_id.id}| g)', 'sigma ~ (1 |{with_id.id}| g)'] (brms's bf(...)); "
            f"in a formula on its own it is not supported here (docs/multi-membership-and-by.md, divergence D106)")
    if data is not None:
        spec = validate_data(spec, data, family)
    return spec


def reject_complex(label: str, s: pd.Series) -> None:
    """Refuse a complex-valued column before anything casts it (a cast would silently drop
    the imaginary part and pandas counts complex as numeric)."""
    if pd.api.types.is_complex_dtype(s):
        raise FormulaError(f"{label} is complex-valued ({s.dtype}); only real numeric columns are supported.")


def _is_numeric(s: pd.Series) -> bool:
    return (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            and not pd.api.types.is_complex_dtype(s))


def validate_numeric_response(name: str, s: pd.Series, family_label: str) -> None:
    """A continuous family's response: a real numeric column."""
    if not _is_numeric(s):
        raise FormulaError(
            f"column {name!r} has dtype {s.dtype}; the {family_label} family needs a numeric response."
        )


def validate_positive_response(name: str, s: pd.Series, family_label: str) -> None:
    """A positive continuous family's response (Gamma): a real numeric column of finite values strictly greater
    than zero. Missing values are left to the shared missing-data check that follows."""
    validate_numeric_response(name, s, family_label)
    v = s.to_numpy(dtype=float)
    v = v[~np.isnan(v)]
    if np.any(np.isinf(v)):
        raise FormulaError(f"response {name!r} has a non-finite value; the {family_label} family needs finite positive responses.")
    if np.any(v <= 0):
        raise FormulaError(
            f"response {name!r} has a non-positive value ({v[v <= 0][0]!r}); the {family_label} family needs strictly "
            "positive responses (a zero is refused, not fitted)."
        )


def validate_proportion_response(name: str, s: pd.Series, family_label: str) -> None:
    """A proportion family's response (Beta): a real numeric column of values strictly inside (0, 1). Missing values
    are left to the shared missing-data check that follows."""
    validate_numeric_response(name, s, family_label)
    v = s.to_numpy(dtype=float)
    v = v[~np.isnan(v)]
    if np.any(np.isinf(v)):
        raise FormulaError(f"response {name!r} has a non-finite value; the {family_label} family needs proportions strictly inside (0, 1).")
    bad = v[(v <= 0) | (v >= 1)]
    if bad.size:
        raise FormulaError(
            f"response {name!r} has a value outside the open interval (0, 1) ({bad[0]!r}); the {family_label} family needs "
            "proportions strictly between 0 and 1 (an exact 0 or 1 is refused, not fitted)."
        )


def validate_nonnegative_response(name: str, s: pd.Series, family_label: str) -> None:
    """A hurdle family's continuous response (hurdle Gamma, hurdle lognormal; D03): a real numeric column of finite values,
    zero or positive (the zeros are the hurdle's). Missing values are left to the shared missing-data check that follows."""
    validate_numeric_response(name, s, family_label)
    v = s.to_numpy(dtype=float)
    v = v[~np.isnan(v)]
    if np.any(np.isinf(v)):
        raise FormulaError(f"response {name!r} has a non-finite value; the {family_label} family needs finite non-negative responses.")
    if np.any(v < 0):
        raise FormulaError(
            f"response {name!r} has a negative value ({float(v[v < 0][0])!r}); the {family_label} family needs non-negative responses "
            "(an exact zero is the hurdle's zero part)."
        )


def validate_finite_response(name: str, s: pd.Series, family_label: str) -> None:
    """A real continuous family's response whose density needs finite values (E02: the asymmetric Laplace and generalized
    extreme value families; the latter's xi is bounded by the standardised responses): a real numeric column of finite
    values. Missing values are left to the shared missing-data check that follows."""
    validate_numeric_response(name, s, family_label)
    v = s.to_numpy(dtype=float)
    if np.any(np.isinf(v[~np.isnan(v)])):
        raise FormulaError(f"response {name!r} has a non-finite value; the {family_label} family needs finite responses.")


def validate_angle_response(name: str, s: pd.Series, family_label: str) -> None:
    """An angle (E02: the von Mises family): a real numeric column of finite values in [-pi, pi], brms's own check
    (``requires response greater than or equal to -pi`` and ``smaller than or equal to pi``, probed with brms 2.23's
    ``make_standata()``). Missing values are left to the shared missing-data check that follows."""
    validate_finite_response(name, s, family_label)
    v = s.to_numpy(dtype=float)
    v = v[~np.isnan(v)]
    bad = v[(v < -math.pi) | (v > math.pi)]
    if bad.size:
        raise FormulaError(
            f"response {name!r} has a value outside [-pi, pi] ({float(bad[0])!r}); the {family_label} family needs angles in "
            "radians between -pi and pi (brms refuses the same values; wrap them into [-pi, pi] first)."
        )


def validate_zero_proportion_response(name: str, s: pd.Series, family_label: str) -> None:
    """A zero-inflated proportion's response (zero-inflated Beta; D03): a real numeric column of values in [0, 1), the exact
    zeros being the zero part. Missing values are left to the shared missing-data check that follows."""
    validate_numeric_response(name, s, family_label)
    v = s.to_numpy(dtype=float)
    v = v[~np.isnan(v)]
    if np.any(np.isinf(v)):
        raise FormulaError(f"response {name!r} has a non-finite value; the {family_label} family needs proportions in [0, 1).")
    bad = v[(v < 0) | (v >= 1)]
    if bad.size:
        raise FormulaError(
            f"response {name!r} has a value outside [0, 1) ({float(bad[0])!r}); the {family_label} family needs proportions in [0, 1): "
            "an exact 0 is the zero part, an exact 1 is refused (brms's zero_one_inflated_beta and xbeta model exact 1s: "
            "ab.zero_one_inflated_beta(), ab.xbeta())."
        )


def validate_unit_interval_response(name: str, s: pd.Series, family_label: str) -> None:
    """A response on the closed unit interval (E01: the zero-one-inflated Beta and the extended-support Beta, xbeta): a real
    numeric column of values in [0, 1], exact zeros and ones included. Missing values are left to the shared missing-data check
    that follows."""
    validate_numeric_response(name, s, family_label)
    v = s.to_numpy(dtype=float)
    v = v[~np.isnan(v)]
    if np.any(np.isinf(v)):
        raise FormulaError(f"response {name!r} has a non-finite value; the {family_label} family needs proportions in [0, 1].")
    bad = v[(v < 0) | (v > 1)]
    if bad.size:
        raise FormulaError(f"response {name!r} has a value outside [0, 1] ({float(bad[0])!r}); the {family_label} family needs "
                           "proportions in [0, 1] (exact 0s and 1s included).")


def validate_binary_response(name: str, s: pd.Series) -> None:
    reject_complex(f"response {name!r}", s)
    if pd.api.types.is_bool_dtype(s):
        raise FormulaError(
            f"response {name!r} is boolean; code it as integers 0/1 explicitly "
            f"(data[{name!r}].astype(int)) so that 1 is unambiguously the modelled outcome."
        )
    if not pd.api.types.is_numeric_dtype(s):
        raise FormulaError(
            f"response {name!r} has dtype {s.dtype}; the Bernoulli family needs a numeric 0/1 "
            "column with 1 the modelled outcome. Recode labels explicitly rather than relying on "
            "the sorted first level."
        )
    vals = set(np.unique(s.dropna().to_numpy(dtype=float)))
    if not vals <= {0.0, 1.0}:
        raise FormulaError(
            f"response {name!r} takes values outside {{0, 1}}: {sorted(vals - {0.0, 1.0})[:5]}. "
            "The Bernoulli family needs exactly 0/1 (successes out of several trials are ab.binomial's 'k | trials(n) ~ ...')."
        )
    if vals != {0.0, 1.0}:
        raise FormulaError(
            f"response {name!r} is constant ({sorted(vals)}); a Bernoulli model needs both outcomes."
        )


def ordinal_categories(name: str, s: pd.Series) -> tuple[tuple[str, ...], np.ndarray, list[str]]:
    """brms's ordinal response (the cumulative family, B05): an ordered pandas Categorical, whose categories in their
    declared order are the response's (every declared category, observed or not: brms's ordered factor), or positive
    whole numbers, whose categories are ``1..max(y)`` (brms's rule for a numeric response, so a value in between that no
    row takes is still a category); anything else is refused as brms refuses it. Returns the categories as labels, each
    row's 1-based category (brms's ``Y``) and a warning naming the categories no fitted row takes."""
    label = f"response {name!r}"
    reject_complex(label, s)
    need = ("the ordinal families (cumulative, sratio, cratio, acat) need an ordinal response: positive integers 1..K or an "
            "ordered pandas Categorical (pd.Categorical(values, categories=[lowest, ..., highest], ordered=True), brms's ordered "
            "factor)")
    if isinstance(s.dtype, pd.CategoricalDtype):
        if not s.cat.ordered:
            raise FormulaError(f"{label} is an unordered pandas Categorical, whose category order means nothing; {need}")
        categories = tuple(_scalar(label, c, where="declared category") for c in s.cat.categories)
        if len(set(categories)) != len(categories):
            raise FormulaError(f"{label} has declared categories that collide after normalisation: {list(categories)}")
        if len({_kind(c) for c in s.cat.categories}) > 1:
            raise FormulaError(f"{label} mixes text labels and numeric codes in its declared categories; recode it explicitly")
        if s.isna().any():
            raise FormulaError(f"{label} has missing values; drop or impute them explicitly before fitting.")
        codes = s.cat.codes.to_numpy().astype(np.int64) + 1
    else:
        if pd.api.types.is_bool_dtype(s):
            raise FormulaError(f"{label} is boolean; {need}")
        if not pd.api.types.is_numeric_dtype(s):
            raise FormulaError(f"{label} has dtype {s.dtype}; {need}. Text labels have no order: declare it with an ordered "
                               "Categorical")
        v = s.to_numpy(dtype=float)
        if np.isnan(v).any():
            raise FormulaError(f"{label} has missing values; drop or impute them explicitly before fitting.")
        bad = v[~np.isfinite(v) | (v != np.floor(v)) | (v < 1)]
        if bad.size:
            raise FormulaError(f"{label} has the value {bad[0]:g}; {need} (brms: 'requires either positive integers or "
                               "ordered factors as responses')")
        if v.max() > COUNT_CAP:
            raise FormulaError(f"{label} has the value {v.max():.0f}, which would make {v.max():.0f} categories; an ordinal "
                               f"response above {COUNT_CAP} is refused")
        categories = tuple(str(k) for k in range(1, int(v.max()) + 1))
        codes = v.astype(np.int64)
    if len(categories) < 2:
        raise FormulaError(f"{label} has one category ({categories[0]!r}); at least two response categories are required")
    unobserved = [c for k, c in enumerate(categories, start=1) if not (codes == k).any()]
    notes = [f"categories {unobserved} of the ordinal response {name!r} have no fitted rows: the thresholds next to them "
             "are informed by the ordering and the prior alone (brms keeps them too)"] if unobserved else []
    return categories, codes, notes


def hurdle_ordinal_categories(name: str, s: pd.Series) -> tuple[tuple[str, ...], np.ndarray, list[str], str]:
    """brms's hurdle_cumulative response (E01, docs/bounded-families.md), as brms 2.23's ``standata()`` codes it (probed): whole
    numbers ``0..max(y)``, 0 the hurdle category and ``1..max(y)`` the ordinal part's categories (every one, observed or not,
    as for the cumulative family; brms: "requires either non-negative integers or ordered factors as responses"), or an ordered
    pandas Categorical, whose first declared category is the hurdle (coded 0, as brms codes an ordered factor's first level) and
    whose others, in their declared order, the ordinal part's. The ordinal part needs at least two categories (one threshold;
    brms: "Could not extract the number of thresholds"). Returns the ordinal part's categories as labels, each row's code
    (brms's ``Y``: 0 for the hurdle, ``k`` for the ordinal part's k-th category), notes naming the ordinal categories no fitted
    row takes, and the hurdle category's label."""
    label = f"response {name!r}"
    reject_complex(label, s)
    need = ("the hurdle_cumulative family needs whole numbers 0..K (0 the hurdle category) or an ordered pandas Categorical (its "
            "first declared category the hurdle), brms's non-negative integers or ordered factor")
    if isinstance(s.dtype, pd.CategoricalDtype):
        if not s.cat.ordered:
            raise FormulaError(f"{label} is an unordered pandas Categorical, whose category order means nothing; {need}")
        declared = tuple(_scalar(label, c, where="declared category") for c in s.cat.categories)
        if len(set(declared)) != len(declared):
            raise FormulaError(f"{label} has declared categories that collide after normalisation: {list(declared)}")
        if len({_kind(c) for c in s.cat.categories}) > 1:
            raise FormulaError(f"{label} mixes text labels and numeric codes in its declared categories; recode it explicitly")
        if s.isna().any():
            raise FormulaError(f"{label} has missing values; drop or impute them explicitly before fitting.")
        hurdle, categories = declared[0], declared[1:]
        codes = s.cat.codes.to_numpy().astype(np.int64)
    else:
        if pd.api.types.is_bool_dtype(s):
            raise FormulaError(f"{label} is boolean; {need}")
        if not pd.api.types.is_numeric_dtype(s):
            raise FormulaError(f"{label} has dtype {s.dtype}; {need}. Text labels have no order: declare it with an ordered "
                               "Categorical")
        v = s.to_numpy(dtype=float)
        if np.isnan(v).any():
            raise FormulaError(f"{label} has missing values; drop or impute them explicitly before fitting.")
        bad = v[~np.isfinite(v) | (v != np.floor(v)) | (v < 0)]
        if bad.size:
            raise FormulaError(f"{label} has the value {bad[0]:g}; {need} (brms: 'requires either non-negative integers or "
                               "ordered factors as responses')")
        if v.max() > COUNT_CAP:
            raise FormulaError(f"{label} has the value {v.max():.0f}, which would make {v.max():.0f} categories; an ordinal "
                               f"response above {COUNT_CAP} is refused")
        hurdle, categories = "0", tuple(str(k) for k in range(1, int(v.max()) + 1))
        codes = v.astype(np.int64)
    if len(categories) < 2:
        raise FormulaError(f"{label} has {len(categories)} categor{'y' if len(categories) == 1 else 'ies'} above the hurdle category "
                           f"{hurdle!r}; the ordinal part needs at least two (one threshold; brms: 'Could not extract the number of "
                           "thresholds')")
    notes = []
    unobserved = [c for k, c in enumerate(categories, start=1) if not (codes == k).any()]
    if unobserved:
        notes.append(f"categories {unobserved} of the ordinal response {name!r} have no fitted rows: the thresholds next to them "
                     "are informed by the ordering and the prior alone (brms keeps them too)")
    if (codes == 0).all():
        notes.append(f"every fitted row of {name!r} is the hurdle category {hurdle!r}: the ordinal part has no data, so its "
                     "thresholds and coefficients are informed by their priors alone; check sensitivity to the explicit priors")
    return categories, codes, notes, hurdle


def categorical_categories(name: str, s: pd.Series) -> tuple[tuple[str, ...], np.ndarray, list[str]]:
    """brms's categorical response (the categorical family, B05): labels (text, or integer codes) checked as the library
    checks every categorical value (``categorical_labels``). The categories are the distinct labels in the order brms's
    ``as.factor`` gives them (text in C-locale order, which is Python's ``sorted``; integer codes numerically), the first
    the reference; a pandas Categorical's declared order is not used and its unused categories are not categories
    (brms drops them too). Returns the categories, each row's 1-based category (brms's ``Y``) and a warning naming the
    declared categories no fitted row takes."""
    label = f"response {name!r}"
    labels, unused = categorical_labels(label, s)
    numeric = all(_kind(v) == "number" for v in s.astype(object).tolist())
    categories = tuple(sorted(set(labels.tolist()), key=(lambda l: int(l)) if numeric else None))
    if len(categories) < 2:
        raise FormulaError(f"{label} has one category ({categories[0]!r}); at least two response categories are required")
    position = {c: k for k, c in enumerate(categories, start=1)}
    codes = np.array([position[l] for l in labels], dtype=np.int64)
    notes = [f"declared categories {list(unused)} of the categorical response {name!r} do not occur in the fitted rows: "
             "they are not categories of the model (brms drops them too)"] if unused else []
    return categories, codes, notes


def check_counts(label: str, s: pd.Series, *, cap: int = COUNT_CAP, domain: str = "binomial") -> np.ndarray:
    """A count column: real numeric, finite, integral, in ``[0, cap]``. Checked before any cast;
    returns the values as ``int64``."""
    reject_complex(label, s)
    if pd.api.types.is_bool_dtype(s):
        raise FormulaError(f"{label} is boolean; counts must be integers")
    if not pd.api.types.is_numeric_dtype(s):
        raise FormulaError(f"{label} has dtype {s.dtype}; counts must be numeric integers")
    v = s.to_numpy()
    if not np.all(np.isfinite(v.astype(float))):
        bad = v[~np.isfinite(v.astype(float))][0]
        raise FormulaError(f"{label} has a non-finite value ({bad!r}); counts must be finite integers")
    vf = v.astype(float)
    if not np.all(np.mod(vf, 1.0) == 0.0):
        bad = vf[np.mod(vf, 1.0) != 0.0][0]
        raise FormulaError(f"{label} has a non-integral value ({bad!r}); counts must be whole numbers")
    if np.any(vf < 0):
        raise FormulaError(f"{label} has a negative value ({vf[vf < 0][0]!r}); counts must be non-negative")
    if np.any(vf > cap):
        if domain == "poisson":
            raise FormulaError(f"{label} exceeds the Poisson input-count limit {cap}; see docs/poisson-responses.md")
        raise FormulaError(
            f"{label} has a value above the tested limit {cap} ({vf[vf > cap][0]:.0f}); larger counts per row "
            "are outside the validated domain (the float64 density and gradient are checked up to it; docs/families.md) "
            "and are refused rather than assumed. Note that splitting a row into several rows changes the "
            "unweighted centring and therefore what the centred-intercept prior refers to."
        )
    return vf.astype(np.int64)


def trials_number(spec) -> int | None:
    """F08: the number of brms's ``trials(15)`` (``spec.trials`` is then its text, ``"15"``), or None for a column of trials."""
    t = getattr(spec, "trials", None)
    return int(t) if t is not None and _TRIALS_NUMBER_RE.fullmatch(t) else None


def with_trials(spec, df: pd.DataFrame) -> pd.DataFrame:
    """F08: ``df`` with ``trials(15)``'s number on every row under the name ``"15"`` (``spec.trials``), which every reader of the
    trials column then finds; ``df`` itself for a column of trials."""
    n = trials_number(spec)
    return df if n is None else df.assign(**{spec.trials: np.full(len(df), n, dtype=np.int64)})


def binomial_counts(spec: ModelSpec, data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Validated ``(successes, trials)`` for a binomial formula, without dropping any row.

    Refuses ``successes > trials``, a zero-trial row with successes, and a data set with no
    trials at all. Rows with ``trials = 0`` and ``successes = 0`` pass; the model drops and
    reports them (they carry no likelihood and would otherwise enter the centring means).
    """
    na = data[[spec.response, spec.trials]].isna().any()
    if na.any():
        raise FormulaError(
            f"missing values in columns {list(na[na].index)}; drop or impute them explicitly before fitting."
        )
    k = check_counts(f"response {spec.response!r}", data[spec.response])
    n = check_counts(f"trials {spec.trials!r}", data[spec.trials])
    impossible = np.flatnonzero((n == 0) & (k > 0))
    if impossible.size:
        raise FormulaError(f"row {int(impossible[0])}: successes with zero trials is impossible data")
    over = np.flatnonzero(k > n)
    if over.size:
        i = int(over[0])
        raise FormulaError(
            f"row {i}: successes {spec.response!r} = {k[i]} exceed trials {spec.trials!r} = {n[i]}"
        )
    if not np.any(n > 0):
        raise FormulaError(
            f"no trials in the data ({spec.trials!r} is zero everywhere); a prior-only fit must be requested "
            "explicitly, it is not a binomial fit"
        )
    return k, n


def missing_values(label: str, s: pd.Series, response: bool = False) -> np.ndarray:
    """A column whose missing values are parameters of the model (C06: the response of ``col | mi() ~ ...``, or the column of
    an ``mi(col)`` term): real numeric, NaN (or pandas's NA) marking a missing row, every other value finite, and at least one
    observed value. Returns the values as float64 with NaN at the missing rows."""
    reject_complex(label, s)
    if not _is_numeric(s):
        raise FormulaError(f"{label} has dtype {s.dtype}; a column with missing values modelled by mi() must be numeric, NaN "
                           "marking a missing value")
    v = s.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(v).any():
        raise FormulaError(f"{label} has an infinite value at row {int(np.flatnonzero(np.isinf(v))[0])}; a missing value is NaN")
    if np.isnan(v).all():
        raise FormulaError(f"{label} has no observed value; {'its formula' if response else 'mi()'} needs observed rows")
    return v


def measurement_values(term: str, x: pd.Series, sd: pd.Series, *, where: str = "column") -> tuple[np.ndarray, np.ndarray]:
    """The noisy values and their known standard deviations of ``me(x, sdx)`` (C06, brms's ``Xn`` and ``noise``): real numeric
    and finite (missing noisy values are brms's ``me()`` with ``mi()``, not part of this slice), the standard deviations
    positive (Stan's normal density needs a positive scale)."""
    out = []
    for s, what in ((x, "noisy values"), (sd, "known standard deviations")):
        reject_complex(f"{where} {s.name!r}", s)
        if not _is_numeric(s):
            raise FormulaError(f"{where} {s.name!r} ({what} of {term!r}) has dtype {s.dtype}; it must be numeric")
        v = s.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(v).all():
            raise FormulaError(f"{where} {s.name!r} ({what} of {term!r}) has missing or non-finite values (missing noisy values "
                               "are brms's me() with mi(), not supported; docs/missing-and-measurement-error.md, "
                               "divergence D73)")
        out.append(v)
    if np.any(out[1] <= 0):
        i = int(np.flatnonzero(out[1] <= 0)[0])
        raise FormulaError(f"{where} {sd.name!r}: the known standard deviations of {term!r} must be positive; row {i} has "
                           f"{float(out[1][i])!r}")
    return out[0], out[1]


def validate_data(spec: ModelSpec, data: pd.DataFrame, family: str = "gaussian", *, dpar: bool = False) -> ModelSpec:
    """Check columns exist, are numeric where required, and have no missing values. ``dpar=True`` validates a
    distributional parameter's formula (B01), whose left-hand side names a parameter rather than a column: its terms
    only."""
    from autobayes.families import get_family

    fam = get_family(family)
    if not dpar and (spec.trials is not None) != fam.has_trials:
        raise FormulaError("a trials column is present exactly for the binomial family")
    data = with_trials(spec, data)                               # F08: trials(15)
    operands = [c for t in spec.group_terms for c in t.data_columns]   # the columns the grouping factors are read from (D08: and
    response = list(getattr(spec, "response_columns", ())) or [spec.response]   # F01b: the K columns of cbind(y1, ..., yK)
    needed = (([] if dpar else response) + [*spec.pop_columns] + operands      # mm()'s weights, gr()'s by column)
              + ([spec.trials] if spec.trials else []) + (list(spec.offset.columns) if spec.offset is not None else [])
              + [c for a in spec.additions for c in a.columns])
    needed = list(dict.fromkeys(needed))                         # the offset column may also be a predictor
    needed += [c for c in (spec.car.columns if spec.car is not None else ()) if c not in needed]   # F02a: the locations
    missing = [c for c in needed if c not in data.columns]
    if missing:
        raise FormulaError(f"columns not in data: {missing}")
    spec = fit_expressions(spec, data)                           # G04: scale(), poly(), factor() fitted on these rows, each column a term
    for c in spec.predictors:
        reject_complex(f"column {c!r}", data[c])
        if not _is_numeric(data[c]):
            raise FormulaError(
                f"column {c!r} has dtype {data[c].dtype}; a predictor is numeric unless it is declared "
                f"categorical with its reference level, for example categorical={{{c!r}: <level>}} "
                "(treatment coding, or R's polynomial contrasts for an ordered pandas Categorical declared with its lowest "
                "level, docs/ordered-factors.md; divergence D172)."
            )
    if spec.offset is not None:
        spec.offset.values(data)                                 # numeric, finite and (for log) positive, or refused
    for t in spec.transform_terms:
        t.transform.values(data)                                 # numeric, finite, in the function's domain and finite after it, or refused
    categoricals = []
    for cat in spec.categoricals:
        labels, unused = categorical_labels(f"categorical predictor {cat.name!r}", data[cat.name], logical=True)
        levels = tuple(sorted(set(labels.tolist())))
        if len(levels) < 2:
            raise FormulaError(f"predictor {cat.name!r} is constant (single level {levels[0]!r} in the fitted rows)")
        s = data[cat.name]
        if cat.from_dtype:                                       # D172: the levels and reference the column's dtype declares
            from autobayes.column_types import dtype_coding
            categoricals.append(dtype_coding(cat, s, labels, unused))
            continue
        if cat.is_poly or (isinstance(s.dtype, pd.CategoricalDtype) and s.dtype.ordered and not cat.full_rank):
            categoricals.append(_poly_categorical(cat, s, labels, unused))   # F08: an ordered factor, R's polynomial contrasts
            continue
        if cat.reference not in levels:
            raise FormulaError(
                f"reference level {cat.reference!r} of {cat.name!r} does not occur in the fitted rows; "
                f"observed levels: {list(levels)}"
            )
        categoricals.append(Categorical(name=cat.name, reference=cat.reference, levels=levels, unused=unused, full_rank=cat.full_rank))
    if not dpar:
        for c in response:                                       # F01b: each column of a cbind() response
            reject_complex(f"response {c!r}", data[c])
        fam.validate_response(spec, data)
    for c in spec.missing_columns:                               # C06: the columns whose missing values are parameters
        missing_values(f"column {c!r}", data[c], c == spec.response)
    for t in spec.me_terms:                                       # C06: the noisy column and its known noise
        measurement_values(t.name, data[t.operands[0]], data[t.operands[1]])
    na = data[[c for c in needed if c not in spec.missing_columns]].isna().any()
    if na.any():
        raise FormulaError(
            f"missing values in columns {list(na[na].index)}; rows with missing values are not dropped unless asked (brms drops "
            "them with a warning): pass dropna=True to drop them as brms does (docs/missing-rows.md), drop or impute them "
            "explicitly before fitting, or model a missing predictor with mi() (docs/missing-and-measurement-error.md, divergence D174)."
        )
    if len(data) < 2:
        raise FormulaError("need at least two observations")
    addition_data(spec, data)                                     # positive weights, censoring codes, responses inside the bounds (B02)
    if spec.autocor is not None:                                  # C04: the series and their time order, or refused
        from autobayes.autocor import series_layout

        series_layout(spec.autocor, data)
    if spec.timecor is not None:                                  # F03b: the groups and their time order, or refused
        from autobayes.timecor import time_layout

        time_layout(spec.timecor, data)
    levels_by_group = {}
    for t in spec.group_terms:                                    # a derived factor's levels: the observed combinations
        if t.is_mm:                                               # D08: the union of the member columns' labels, sorted
            levels = tuple(sorted(set().union(*(group_labels(c, data).unique() for c in t.members))))
            mm_weights(t, data)                                   # finite, non-negative, a positive sum on every row, or refused
        else:
            levels = tuple(sorted(group_labels(t.factor, data).unique()))
        if len(levels) < 2:
            raise FormulaError(f"grouping factor {t.factor!r} has a single level; a varying intercept needs at least two.")
        if t.by is not None:                                      # D08: each level of g within one level of by, as brms requires
            by_levels_of(t, data)
        for c in dict.fromkeys(c for coef in t.slopes for c in (mmc_columns(coef) or ())):   # G05b: an mmc() coefficient's columns
            reject_complex(f"column {c!r}", data[c])
            if not _is_numeric(data[c]) or not np.isfinite(data[c].to_numpy(dtype=float)).all():
                raise FormulaError(f"column {c!r} of {t.canonical} must be numeric and finite (an mmc() covariate)")
        levels_by_group[t.factor] = levels
    for c in spec.predictors:
        if np.isclose(np.std(data[c].to_numpy(dtype=float)), 0.0):
            raise FormulaError(f"predictor {c!r} is constant")
    for t in getattr(spec, "cs_terms", ()):                       # D04: a category-specific column is a numeric predictor too
        c = t.operands[0]
        if c in {cat.name for cat in categoricals}:               # G10: cs(z) of a declared factor, coded by its contrasts
            continue
        reject_complex(f"column {c!r}", data[c])
        if not _is_numeric(data[c]):
            raise FormulaError(f"column {c!r} of {t.name!r} has dtype {data[c].dtype}; cs() takes a numeric column "
                               "(divergence D89)")
        values = data[c].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise FormulaError(f"column {c!r} of {t.name!r} has non-finite values")
        if np.isclose(np.std(values), 0.0):
            raise FormulaError(f"predictor {c!r} of {t.name!r} is constant")
    for t in spec.pop_terms:                                      # a numeric-by-numeric product column is a predictor too
        if t.kind == "interaction" and not t.categorical and np.isclose(np.std(pop_term_design(t, data)), 0.0):
            raise FormulaError(f"interaction {t.name!r} is constant ({' * '.join(t.operands)} takes a single value in the fitted rows)")
    for t in spec.transform_terms:                                # and so is a transformed column
        if np.isclose(np.std(pop_term_design(t, data)), 0.0):
            raise FormulaError(f"term {t.name!r} is constant in the fitted rows")
    from autobayes.term_algebra import check_products

    check_products(spec, data, categoricals)                      # G03: the operands and columns of R's interactions
    monotonics = tuple(monotonic_coding(m.column, data[m.column]) for m in spec.monotonics)   # brms's Xmo coding (B03)
    gp_terms = tuple(gaussian_process_coding(g, data[g.column]) if g.ndim == 1 and g.by is None   # the GPs' inputs and scaling
                     else gaussian_process_coding(g, data, categoricals) for g in spec.gp_terms)    # (C03; G09: several, by)
    keys = [k for g in gp_terms for p in g.subprocesses for k in dict.fromkeys((p.key, *p.lscale_keys))]
    clash = next((k for k in keys if keys.count(k) > 1), None)
    if clash is not None:                                         # G09: a level's name may meet another process's
        raise FormulaError(f"two parameters of the Gaussian processes {[g.term for g in gp_terms]} would share the name {clash!r}; "
                           "rename a column or a level")
    pop_terms = _seen_pop_terms(spec, categoricals)
    if spec.sp_terms:                                             # G10: the special products' codings and factor columns
        from autobayes.special_terms import check_data, seen_terms
        pop_terms = seen_terms(pop_terms, categoricals, data)
        check_data(spec, pop_terms, data)
    for t in spec.me_terms:                                       # G10: me(x, sdx, gr = g)'s values, one per level of g
        if measurement_error_group(t.name) is not None:
            from autobayes.special_terms import measurement_levels
            measurement_levels(t.name, data)
    return ModelSpec(
        formula=spec.formula, response=spec.response, intercept=spec.intercept, levels_by_group=levels_by_group,
        trials=spec.trials, rhs=spec.rhs, categoricals=tuple(categoricals),
        pop_terms=pop_terms,                                                                  # levels now known
        group_terms=_seen_group_terms(spec, categoricals, data),                              # G05a: factor slopes by level
        offset=spec.offset, additions=_seen_additions(spec, data), dpars=spec.dpars, monotonics=monotonics,
        gp_terms=gp_terms,
        autocor=spec.autocor, sar=spec.sar, fcor=spec.fcor, car=spec.car, response_columns=getattr(spec, "response_columns", ()),   # F01b
        timecor=spec.timecor,                                                                                                     # F03b
    )


def _poly_categorical(cat: Categorical, s: pd.Series, labels: np.ndarray, unused: tuple[str, ...]) -> Categorical:
    """F08 (docs/ordered-factors.md): an ordered factor coded with R's polynomial contrasts, as brms codes one, once the data are
    seen: its levels are the fitted ones in the factor's order (a pandas Categorical's declared order; for ``ordered(col)`` of
    another column, R's ``ordered()``, numbers in numeric order and text sorted), the lowest is its reference, and the declared
    reference of an ordered pandas Categorical (``categorical=``) must be that lowest level, as polynomial contrasts have none.
    More than ``POLY_LEVELS_MAX`` levels are refused (divergence D168)."""
    observed = set(labels.tolist())
    if isinstance(s.dtype, pd.CategoricalDtype):
        levels = tuple(c for c in (_label(v) for v in s.cat.categories) if c in observed)
    elif {_kind(v) for v in s.astype(object).tolist()} == {"number"}:
        levels = tuple(sorted(observed, key=int))
    else:
        levels = tuple(sorted(observed))
    if not cat.is_poly and cat.reference != levels[0]:
        raise FormulaError(
            f"categorical predictor {cat.name!r} is an ordered pandas Categorical: brms codes an ordered factor with polynomial contrasts "
            f"over its levels {list(levels)} ({cat.name}.L, {cat.name}.Q, ...), which have no reference level; declare its lowest "
            f"level, categorical={{{cat.name!r}: {levels[0]!r}}}, or pass the column unordered (data[{cat.name!r}].cat.as_unordered()) "
            f"for treatment coding against {cat.reference!r} (docs/ordered-factors.md)")
    if len(levels) > POLY_LEVELS_MAX:
        raise FormulaError(
            f"the ordered factor {cat.term_name!r} has {len(levels)} levels; polynomial contrasts are offered for at most "
            f"{POLY_LEVELS_MAX}: beyond that R's contr.poly, which brms uses, departs from the polynomial contrasts by more than "
            "1e-12 (and from 23 levels is no longer polynomial), so no model here could match brms's (docs/ordered-factors.md, "
            "divergence D168); declare it unordered for treatment coding")
    return Categorical(name=cat.name, reference=levels[0], levels=levels, unused=unused, coding="poly", term=cat.term)


def fit_expressions(spec: ModelSpec, data: pd.DataFrame) -> ModelSpec:
    """G04 (docs/expressions.md): ``spec`` with each in-formula expression's placeholder term replaced by its design columns, one
    term each in R's model-matrix order (``I(x > 0)TRUE``, ``poly(w, 2)1``, ``poly(w, 2)2``, ``factor(ord)2``, ...), carrying the
    parameters fitted on ``data`` (the fitted rows): scale()'s centre and scale, poly()'s recurrence coefficients, factor()'s
    levels."""
    def placeholder(t) -> bool:                                  # a term not yet replaced by its fitted columns
        return t.basis is not None and t.name == t.basis and not t.fitted and t.transform.form != "expression"

    if not any(placeholder(t) for t in spec.pop_terms):
        return spec
    out = []
    for t in spec.pop_terms:
        if not placeholder(t):
            out.append(t)
            continue
        ex = t.transform
        fitted = ex.estimate(data)
        out.extend(PopTerm(e.column, "transform", (e.column,), basis=t.basis, fitted=fitted) for e in expressions.expand(t.basis, fitted))
    return replace(spec, pop_terms=tuple(out))   # each column's name holds its term's parentheses: no column or other term has it


def _seen_pop_terms(spec: ModelSpec, categoricals) -> tuple[PopTerm, ...]:
    """The population-level terms once the categorical levels are known: an ordered factor's term (a declared ordered pandas
    Categorical, or ``ordered(col)``'s placeholder) becomes its polynomial contrasts (F08); an interaction with one is refused."""
    from autobayes.term_algebra import check_product_names, product_columns

    out, seen = [], set()
    for t in spec.pop_terms:
        if t.kind == "product":                                  # G03: one term per design column, once the levels are known
            if t.product.term not in seen:
                seen.add(t.product.term)
                out.extend(product_columns(t, categoricals))
            continue
        if t.kind == "special_product":                          # G10: expanded with the data (special_terms.seen_terms)
            out.append(t)
            continue
        cs_factor = next((c for c in categoricals if t.kind == "category_specific" and c.name == category_specific_column(t.name)
                          and category_specific_level(t.name) is None), None)
        if cs_factor is not None:                                # G10: cs(z) of a factor, one term per treatment contrast (zq, zr)
            out.extend(PopTerm(f"{t.name}[{l}]", "category_specific", ()) for l in cs_factor.levels if l != cs_factor.reference)
            continue
        cat = next((c for c in categoricals if c.is_poly and c.name in ((t.factor,) if t.kind == "contrast" else t.categorical)), None)
        if cat is not None and t.kind == "interaction":
            raise FormulaError(
                f"{t.name!r}: an interaction with the ordered factor {cat.name!r} is not supported: brms codes an ordered "
                f"factor with polynomial contrasts and gives each its own interaction column ({t.name}.L, ...), which no frozen case "
                "verifies here (docs/ordered-factors.md, divergence D168)")
        if cat is None:
            out.append(t if t.kind == "transform" else pop_term(t.name, t.kind, categoricals))   # G04: fitted columns kept
        elif cat.name not in seen:
            seen.add(cat.name)
            out.extend(contrast_terms(cat))
    names = [t.name for t in out]
    reads = {spec.response, *spec.pop_columns, *(c for g in spec.group_terms for c in g.data_columns),
             *([spec.trials] if spec.trials else []), *(spec.offset.columns if spec.offset is not None else ()),
             *(c for a in spec.additions for c in a.columns)}
    clash = next((n for t in out if t.kind == "contrast" for n in [t.name] if names.count(n) > 1 or n in reads), None)
    if clash is not None:
        raise FormulaError(f"the polynomial contrast {clash!r} of an ordered factor (docs/ordered-factors.md) has the name of another "
                           "term or column of the formula; rename that column")
    check_product_names(out, reads)
    return tuple(out)


def _seen_group_terms(spec: ModelSpec, categoricals, data: pd.DataFrame) -> tuple[GroupTerm, ...]:
    """G05a: the group-level terms once the data are seen: a slope that is no population-level term must be a numeric,
    non-constant column, and a factor slope ``z`` becomes one coefficient per column of its population-level term, ``z[q]``,
    ``z[r]`` (treatment contrasts against the declared reference, as brms's group design codes ``1 + z``), the term keeping the
    coefficients as written (``GroupTerm.written``). A factor with R's polynomial contrasts (an ordered factor) is refused
    (divergence D184)."""
    cats = {c.name: c for c in categoricals}
    out = []
    for t in spec.group_terms:
        if t.thresholds and t.coefs == ("Intercept",):         # G10: (cs(1) | g), one intercept per threshold of the response
            categories = ordinal_categories(spec.response, data[spec.response])[0]
            out.append(replace(t, coefs=tuple(f"Intercept[{k}]" for k in range(1, len(categories)))))
            continue
        for c in t.slope_columns:
            reject_complex(f"column {c!r}", data[c])
            if not _is_numeric(data[c]):
                raise FormulaError(f"column {c!r} has dtype {data[c].dtype}; the varying slope {c!r} of '{t.canonical}', which is no "
                                   "population-level term, is a numeric column (docs/group-term-syntax.md)")
            if np.isclose(np.std(data[c].to_numpy(dtype=float)), 0.0):
                raise FormulaError(f"the varying slope {c!r} of '{t.canonical}' is constant in the fitted rows")
        if t.written or not any(c in cats for c in t.slopes):
            out.append(t)
            continue
        coefs = []
        for c in t.coefs:
            if c not in cats:
                coefs.append(c)
                continue
            if cats[c].is_poly:
                raise FormulaError(f"'{t.canonical}': the ordered factor {c!r} as a varying slope (one coefficient per polynomial "
                                   "contrast) is not supported (docs/group-term-syntax.md, divergence D184)")
            coefs.extend(pop_term(c, "categorical", categoricals).columns)
        out.append(replace(t, coefs=tuple(coefs), written=t.coefs))
    return tuple(out)


def _seen_additions(spec: ModelSpec, data: pd.DataFrame) -> tuple[AdditionTerm, ...]:
    """The addition terms once the data are seen: ``thres(gr = z)`` with its levels and their numbers of thresholds (F06b)."""
    if spec.addition("thres") is None:
        return spec.additions
    from autobayes.grouped_thresholds import threshold_coding
    return tuple(threshold_coding(a, spec, data) if a.kind == "thres" else a for a in spec.additions)
