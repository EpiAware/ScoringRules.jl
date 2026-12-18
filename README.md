# ScoringRules <img src="docs/src/assets/logo.svg" width="150" alt="ScoringRules logo" align="right">

<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://epiaware.org/ScoringRules.jl/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://epiaware.org/ScoringRules.jl/dev/) | [![Test](https://github.com/EpiAware/ScoringRules.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ScoringRules.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/ScoringRules.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/ScoringRules.jl) [![AD](https://github.com/EpiAware/ScoringRules.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ScoringRules.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: GPL-2.0-or-later](https://img.shields.io/badge/License-GPL--2.0--or--later-green.svg)](https://spdx.org/licenses/GPL-2.0-or-later.html) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FScoringRules&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/ScoringRules) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FScoringRules&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/ScoringRules) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/ScoringRules.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/ScoringRules.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/ScoringRules.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/ScoringRules.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/ScoringRules.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/ScoringRules.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/ScoringRules.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/ScoringRules.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/ScoringRules.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/ScoringRules.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/ScoringRules.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/ScoringRules.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/ScoringRules.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/ScoringRules.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

Proper scoring rules for evaluating probabilistic forecasts in Julia.

## Overview

ScoringRules.jl scores a probabilistic forecast against the value that was observed. The forecast can be a distribution from Distributions.jl, an ensemble of samples, or a set of quantiles. All scores are negatively oriented: a lower score means a better forecast.

- `crps`, `logs` and `dss` give the continuous ranked probability score, the logarithmic score and the Dawid–Sebastiani score of a univariate forecast.
- `es`, `vs` and `mmds` give the energy score, the variogram score and the maximum mean discrepancy score of a multivariate ensemble.
- `quantile_score`, `interval_score`, `wis` and `rps` score quantile, interval and categorical forecasts.
- `twcrps`, `owcrps` and their relatives weight the scores towards outcomes of particular interest.

The scores broadcast with the usual dot syntax. Most can be differentiated with ForwardDiff, ReverseDiff, Enzyme and Mooncake, and [Validation against R](https://epiaware.org/ScoringRules.jl/dev/explanation/validation-against-r) shows which.

## Getting started

```julia
using ScoringRules, Distributions

crps(Normal(0, 1), 0.4)          # parametric forecast
logs(Poisson(3), 2)              # log score of a count forecast
crps(randn(1000), 0.4)           # ensemble (sample) forecast
```

The [documentation](https://epiaware.org/ScoringRules.jl/dev/) lists every supported distribution and score.

## Relation to the R package `scoringRules`

ScoringRules.jl began as a port of the R package [`scoringRules`](https://github.com/FK83/scoringRules) (version 1.1.3) by Alexander I. Jordan, Fabian Krüger, Sebastian Lerch and Sam Allen. A large language model (Claude Opus 4.8) generated the initial port under human guidance, translating the R and C++ source into Julia. ScoringRules.jl is distributed under the same licence as the original, GPL-2.0-or-later.

Scores that both packages have use the formulae and algorithms of the R package. The test suite checks their values against R. The page [Validation against R](https://epiaware.org/ScoringRules.jl/dev/explanation/validation-against-r) compares values and gradients, and [Differences from R](https://epiaware.org/ScoringRules.jl/dev/explanation/differences-from-r) lists where the methods or the results differ, mostly at inputs where R loses accuracy. ScoringRules.jl also has scores the R package does not.

The interface follows Julia conventions:

- A parametric forecast is a Distributions.jl object whose type selects the method: `crps(Normal(0, 1), 0.4)` does what `crps_norm` does in R.
- Gradients come from automatic differentiation. There are no counterparts to the hand-written `gradcrps_*` and `hesscrps_*` functions of the R package.
- `LogLaplace`, `TwoPieceNormal` and `TwoPieceExponential` are defined here because Distributions.jl does not have them.

## Related packages

- [scoringRules](https://github.com/FK83/scoringRules) (R) is the package this one was ported from.
- [scoringutils](https://github.com/epiforecasts/scoringutils) (R) builds forecast evaluation on top of `scoringRules`.
- [Distributions.jl](https://github.com/JuliaStats/Distributions.jl) provides the distribution types the parametric scores dispatch on.
- [CensoredDistributions.jl](https://github.com/EpiAware/CensoredDistributions.jl) is the EpiAware package whose structure, testing and CI this one follows.
- [PostForecasts.jl](https://github.com/lipiecki/PostForecasts.jl) and [ForecastBaselines.jl](https://github.com/ManuelStapper/ForecastBaselines.jl) are other Julia packages that score probabilistic forecasts.

## Learn more

- [GitHub Discussions](https://github.com/EpiAware/ScoringRules.jl/discussions)
- [GitHub Repository](https://github.com/EpiAware/ScoringRules.jl)

## Attribution and provenance

The R package `scoringRules` was written by:

- Alexander I. Jordan ([0000-0001-7423-1352](https://orcid.org/0000-0001-7423-1352))
- Fabian Krüger ([0000-0002-5112-9037](https://orcid.org/0000-0002-5112-9037))
- Sebastian Lerch ([0000-0002-3467-4375](https://orcid.org/0000-0002-3467-4375))
- Sam Allen ([0000-0003-1971-8277](https://orcid.org/0000-0003-1971-8277))
- Maximiliane Graeter (contributor)

If you use ScoringRules.jl, please cite their work:

> Jordan, A., Krüger, F., & Lerch, S. (2019). Evaluating Probabilistic Forecasts with scoringRules. *Journal of Statistical Software*, 90(12), 1–37. <https://doi.org/10.18637/jss.v090.i12>

For the weighted scores (`twcrps`, `owcrps` and their relatives):

> Allen, S. (2024). Weighted scoringRules: Emphasizing Particular Outcomes When Evaluating Probabilistic Forecasts. *Journal of Statistical Software*, 110(8), 1–26. <https://doi.org/10.18637/jss.v110.i08>

The initial port added no statistical methods of its own. The maintainers of ScoringRules.jl are responsible for errors in the translation and in later development. Please report a result that differs from R as a bug here, unless [Differences from R](https://epiaware.org/ScoringRules.jl/dev/explanation/differences-from-r) lists it.

<!-- standard-sections:start -->
<!-- MANAGED by EpiAwarePackageTools.scaffold — do not edit between the
     markers. These standard sections are re-rendered on every update;
     edit the package-owned sections outside them, or CITATION.cff. -->

## Part of the EpiAware ecosystem

ScoringRules is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling. See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ScoringRules.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ScoringRules in your work, please cite it. Citation metadata lives in [`CITATION.cff`](https://github.com/EpiAware/ScoringRules.jl/blob/main/CITATION.cff), which GitHub renders as a "Cite this repository" button on the repository page.

## Code of conduct

Please note that the ScoringRules project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.
<!-- standard-sections:end -->
