"""
    ScoringRules

Proper scoring rules for probabilistic forecasts in Julia.

A port of the R package [`scoringRules`](https://github.com/FK83/scoringRules)
by Alexander I. Jordan, Fabian Krüger, Sebastian Lerch and Sam Allen. See
the package README for attribution and provenance. Distributed under
GPL-2.0-or-later.

Scores follow the *lower-is-better* convention (negative orientation) and are
broadcast-friendly. The three univariate entry points

  * [`crps`](@ref) — continuous ranked probability score
  * [`logs`](@ref) — logarithmic score
  * [`dss`](@ref)  — Dawid–Sebastiani score

dispatch on `Distributions.jl` types for parametric forecasts and on
`AbstractVector`s for simulated (ensemble) forecasts. Multivariate ensemble
forecasts are scored with [`es`](@ref) (energy score), [`vs`](@ref) (variogram
score) and [`mmds`](@ref) (maximum-mean-discrepancy score).

# Examples

```jldoctest
julia> using Distributions, ScoringRules

julia> crps(Normal(0, 1), 0.5)
0.3314035312548559
```
"""
module ScoringRules

using Distributions: Distributions, Beta, Binomial, Censored, Continuous,
    ContinuousUnivariateDistribution,
    Exponential, Gamma, GeneralizedExtremeValue, GeneralizedPareto,
    DiscreteUnivariateDistribution, Hypergeometric, Laplace, LogLogistic, LogNormal,
    Logistic, MixtureModel, NegativeBinomial, Normal, Poisson, TDist,
    Truncated, Uniform, Univariate, UnivariateDistribution,
    cdf, components, dof, location, logpdf, params, pdf, probs,
    scale, shape, truncated
using SpecialFunctions: erfc, erfcinv, gamma, digamma, logbeta, zeta,
    besselix, expinti
using EpiAwareADTools: cdf_ad_safe, ccdf_ad_safe, primal
using LogExpFunctions: log1pexp, logistic
using HypergeometricFunctions: _₂F₁
using Statistics: mean, var, std, quantile
using LinearAlgebra: norm, eigen, SymTridiagonal
using Random: Random, AbstractRNG
using DocStringExtensions: TYPEDSIGNATURES, TYPEDEF, TYPEDFIELDS, DOCSTRING, @template

# Generic scoring-rule interface (parametric + ensemble via dispatch)
export crps, logs, dss, dss_moments, ess_moments
# Multivariate ensemble scores
export es, vs, mmds
# Weighted (threshold- and outcome-weighted) ensemble scores
export twcrps, owcrps, twes, owes, twvs, owvs, twmmds, owmmds
# Smooth weight and chaining functions for the weighted scores
export weight_function, chaining_function
# Censored and conditional likelihood scores for ensembles
export clogs
# Quantile / interval scores and the ranked probability score
export quantile_score, interval_score, rps
export wis, decompose
# Distribution types provided here (not in Distributions.jl)
export LogLaplace, TwoPieceNormal, TwoPieceExponential, BoundaryMass

include("docstrings.jl")
include("utils.jl")

# Extra distribution types, so they flow through crps/logs/dss dispatch
# (log-logistic is Distributions.LogLogistic; only these are missing upstream)
include("distributions/loglaplace.jl")
include("distributions/twopiece.jl")
include("distributions/boundarymass.jl")

# The three univariate scores, restricted to the families R scoringRules scores
include("generics.jl")

# Closed-form CRPS per distribution family
include("crps/normal.jl")
include("crps/logistic.jl")
include("crps/student.jl")
include("crps/laplace.jl")
include("crps/exponential.jl")
include("crps/gamma.jl")
include("crps/beta.jl")
include("crps/uniform.jl")
include("crps/lognormal.jl")
include("crps/extremes.jl")
include("crps/mixture.jl")
include("crps/discrete.jl")
include("crps/loglogistic.jl")
include("crps/loglaplace.jl")
include("crps/twopiece.jl")
include("crps/boundarymass.jl")

# Simulated / ensemble forecasts and sample-based scores
include("sample/univariate.jl")
include("sample/multivariate.jl")
include("sample/weighted.jl")
include("sample/weightfunctions.jl")
include("sample/quantiles.jl")
include("sample/rps.jl")

include("pit.jl")

end # module ScoringRules
