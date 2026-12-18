# ScoringRules

Proper scoring rules for evaluating probabilistic forecasts in Julia.

## Overview

ScoringRules.jl scores a probabilistic forecast against the value that was observed. The forecast can be a distribution from Distributions.jl, an ensemble of samples, or a set of quantiles. All scores are negatively oriented: a lower score means a better forecast.
- `crps`, `logs` and `dss` give the continuous ranked probability score, the logarithmic score and the Dawid–Sebastiani score of a univariate forecast.

- `es`, `vs` and `mmds` give the energy score, the variogram score and the maximum mean discrepancy score of a multivariate ensemble.

- `quantile_score`, `interval_score`, `wis` and `rps` score quantile, interval and categorical forecasts.

- `twcrps`, `owcrps` and their relatives weight the scores towards outcomes of particular interest.

The scores broadcast with the usual dot syntax. Most can be differentiated with ForwardDiff, ReverseDiff, Enzyme and Mooncake.

## Getting started

```julia
using ScoringRules, Distributions

crps(Normal(0, 1), 0.4)          # parametric forecast
logs(Poisson(3), 2)              # log score of a count forecast
crps(randn(1000), 0.4)           # ensemble (sample) forecast
```

```ansi
0.31585363178890963
```

The [documentation](https://epiaware.org/ScoringRules.jl/dev/) lists every supported distribution and score.

## Relation to the R package `scoringRules`

ScoringRules.jl began as a port of the R package [`scoringRules`](https://github.com/FK83/scoringRules) (version 1.1.3) by Alexander I. Jordan, Fabian Krüger, Sebastian Lerch and Sam Allen. A large language model (Claude Opus 4.8) generated the initial port under human guidance, translating the R and C++ source into Julia. ScoringRules.jl is distributed under the same licence as the original, GPL-2.0-or-later.

Scores that both packages have use the formulae and algorithms of the R package. The test suite checks their values against R. The page [Validation against R](/explanation/validation-against-r#validation-against-r) compares values and gradients, and [Differences from R](/explanation/differences-from-r#differences-from-r) lists where the methods or the results differ, mostly at inputs where R loses accuracy. ScoringRules.jl also has scores the R package does not.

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

If you use a score that comes from `scoringRules`, please cite their work:
>
> Jordan, A., Krüger, F., & Lerch, S. (2019). Evaluating Probabilistic Forecasts with scoringRules. _Journal of Statistical Software_, 90(12), 1–37. [https://doi.org/10.18637/jss.v090.i12](https://doi.org/10.18637/jss.v090.i12)
>

For the weighted scores (`twcrps`, `owcrps` and their relatives):
>
> Allen, S. (2024). Weighted scoringRules: Emphasizing Particular Outcomes When Evaluating Probabilistic Forecasts. _Journal of Statistical Software_, 110(8), 1–26. [https://doi.org/10.18637/jss.v110.i08](https://doi.org/10.18637/jss.v110.i08)
>

The initial port of `scoringRules` to Julia added no statistical methods of its own. The maintainers of ScoringRules.jl are responsible for errors in the translation and in later development. Please report a result that differs from R as a bug here, unless [Differences from R](/explanation/differences-from-r#differences-from-r) lists it.

## Part of the EpiAware ecosystem

ScoringRules is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling. See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ScoringRules.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ScoringRules in your work, please cite it. Citation metadata lives in [`CITATION.cff`](https://github.com/EpiAware/ScoringRules.jl/blob/main/CITATION.cff), which GitHub renders as a "Cite this repository" button on the repository page.

## Code of conduct

Please note that the ScoringRules project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.
