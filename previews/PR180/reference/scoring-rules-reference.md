# Scoring rules reference

This page covers the multivariate ensemble scores, the weighted (threshold- and outcome-weighted) extensions, the censored and conditional likelihood scores, the quantile and interval scores, and the ranked probability score. All functions follow the **lower-is-better** convention.

For the three main univariate scores (`crps`, `logs`, `dss`) see [Getting started](/tutorials/index#getting-started) and [Forecast input modes](/how-to/input-modes#input-modes).

## Multivariate ensemble scores

These scores operate on a `d × m` matrix `X` where each column is one ensemble member, and a length-`d` observation vector `y`.

### Energy score

$$\mathrm{ES}(F, y) = \mathbb{E}\|X - y\| - \tfrac{1}{2}\mathbb{E}\|X - X'\|$$

where $X, X'$ are independent draws from the forecast $F$ and $\|\cdot\|$ is the Euclidean norm. The sample approximation is

$$\widehat{\mathrm{ES}} =
  \sum_i w_i \|X_i - y\| - \tfrac{1}{2}\sum_{i,j} w_i w_j \|X_i - X_j\|$$

```julia
using ScoringRules, Distributions

d, m = 4, 500
X = randn(d, m)
y = randn(d)

es(X, y)
```

```ansi
1.282678972857308
```

```julia
# Per-member weights (normalised internally)
w = rand(m) .+ 0.1
es(X, y; w = w)
```

```ansi
1.2650331779988482
```

For unweighted ensembles with at least two exchangeable members ($m \ge 2$), pass `method = :fair` to compute the finite-ensemble unbiased energy score of Ferro (2014):

$$\mathrm{ES}_{\mathrm{fair}} =
  \frac{1}{m}\sum_{i=1}^{m} \|X_i - y\|
  - \frac{1}{2 m (m - 1)}\sum_{i \neq j} \|X_i - X_j\|$$

```julia
es(X, y; method = :fair)
```

```ansi
1.2800655749124548
```

### Variogram score

The variogram score of order $p$ penalises differences in the variogram structure between the forecast ensemble and the observation:

$$\mathrm{VS}_p(F, y) = \sum_{k,l} w_{kl}
  \bigl(|y_k - y_l|^p - \overline{|X_{k,\cdot} - X_{l,\cdot}|^p}\bigr)^2$$

The default order is $p = 0.5$. A $d \times d$ non-negative symmetric pairwise weight matrix $w_{kl}$ can be supplied as `w_vs`, and per-member weights as `w` (as for `es`).

```julia
vs(X, y)            # default order p = 0.5
```

```ansi
1.0213353375265208
```

```julia
vs(X, y; p = 1.0)   # order p = 1
```

```ansi
3.2128078765442414
```

```julia
w_vs = [1 / (1 + abs(k - l)) for k in 1:d, l in 1:d]
vs(X, y; w = w, w_vs = w_vs)
```

```ansi
0.5217305230919631
```

### MMD score

The maximum-mean-discrepancy score uses a Gaussian kernel $k(x, z) = \exp(-\tfrac{1}{2}\|x-z\|^2)$:

$$\mathrm{MMDS}(F, y) = \tfrac{1}{2}\sum_{i,j} w_i w_j k(X_i, X_j) - \sum_i w_i k(X_i, y)$$

```julia
mmds(X, y)
```

```ansi
-0.0502193915043497
```

```julia
mmds(X, y; w = w)   # per-member weights
```

```ansi
-0.05328091865937315
```

## Weighted scores

Weighted scoring rules let you emphasise a particular region of the outcome space. Two weighting mechanisms are available for each score.

**Threshold-weighted** (`tw*`) scores apply a _chaining function_ $v$ to the observations and ensemble members before computing the standard score. The default chaining function is $v(z) = \mathrm{clamp}(z, a, b)$, which focuses attention on outcomes in the interval $(a, b)$.

**Outcome-weighted** (`ow*`) scores instead assign each ensemble member a _weight function_ value $w(x_i)$. The default weight function is the indicator $w(z) = \mathbf{1}\{a < z < b\}$.

### Threshold- and outcome-weighted CRPS

```julia
dat = randn(500)
y1d = 0.5

# Score outcomes above 1.0 more heavily
twcrps(dat, y1d; a = 1.0)
```

```ansi
0.010906796927539809
```

```julia
owcrps(dat, y1d; a = 1.0)
```

```ansi
0.0
```

```julia
# Custom chaining function
twcrps(dat, y1d; chain_func = z -> max(z, 0.0))
```

```ansi
0.23198900831235747
```

### Censored and conditional likelihood scores

`clogs` computes the censored (`cens = true`, the default) and conditional (`cens = false`) likelihood scores of Diks, Panchenko & van Dijk (2011), based on a Gaussian kernel density estimate $\hat{f}$ of the ensemble and the window $(a, b)$, with $P = \hat{F}(b) - \hat{F}(a)$ the estimated probability of the window.

The **censored** score treats all outcomes outside the window as a single event: it is $-\log \hat{f}(y)$ inside the window and $-\log(1 - P)$ outside. The **conditional** score is $-\log(\hat{f}(y)/P)$ inside the window and $0$ outside.

```julia
clogs(dat, y1d; a = 1.0)                 # censored likelihood score
```

```ansi
0.20246008277227134
```

```julia
clogs(dat, y1d; a = 1.0, cens = false)   # conditional likelihood score
```

```ansi
0.0
```

With the default unbounded window, `clogs` reduces to the KDE-based `logs`; the bandwidth can be set via `bw` (Silverman's rule-of-thumb by default).

### Threshold- and outcome-weighted energy score

```julia
# Focus on outcomes above 0 in all dimensions
twes(X, y; a = 0.0)
```

```ansi
0.9966509072308025
```

```julia
owes(X, y; a = 0.0)
```

```ansi
0.7079352645257749
```

### Threshold- and outcome-weighted variogram score

```julia
twvs(X, y; a = 0.0)
```

```ansi
1.794311603405226
```

```julia
owvs(X, y; a = 0.0)
```

```ansi
0.9331897625832934
```

Both take the pairwise weight matrix `w_vs` of `vs`:

```julia
twvs(X, y; a = 0.0, w_vs = w_vs)
```

```ansi
0.6127620054948717
```

### Threshold- and outcome-weighted MMD score

```julia
twmmds(X, y; a = 0.0)
```

```ansi
-0.05423036978691517
```

```julia
owmmds(X, y; a = 0.0)
```

```ansi
-0.18959496228505207
```

For multivariate weighted scores, `a` and `b` can be scalars (broadcast to all dimensions) or length-`d` vectors. A custom `chain_func` or `weight_func` can be supplied when the default interval-based functions do not suit. All weighted scores also take per-member weights `w`: the `tw*` scores weight the chained ensemble, and the `ow*` scores multiply the outcome weights by the member weights, as in R.

### Smooth weights

The interval indicator is an abrupt weight. Allen (2024) also uses smooth ones: a normal or logistic CDF to emphasise larger outcomes, a survival function for smaller ones, a density for a region around a point. Each needs its matching chaining function, the antiderivative of the weight, and the pairing keeps the threshold-weighted score proper. [`weight_function`](/lib/public#ScoringRules.weight_function) and [`chaining_function`](/lib/public#ScoringRules.chaining_function) build the pair, as R's `get_weight_func` does:

```julia
w = weight_function(:norm_cdf; mu = 1.0, sigma = 0.5)
owcrps(dat, y1d; weight_func = w)
```

```ansi
0.09344123633765568
```

```julia
v = chaining_function(:norm_cdf; mu = 1.0, sigma = 0.5)
twcrps(dat, y1d; chain_func = v)
```

```ansi
0.03214126107606128
```

The six shapes are `:norm_cdf`, `:norm_surv`, `:norm_pdf`, `:logis_cdf`, `:logis_surv` and `:logis_pdf`. Pass length-`d` `mu` and `sigma` for a multivariate forecast, where the weight becomes the product over dimensions and the chaining function applies element-wise. As in R, a weight built with scalar parameters is univariate only:

```julia
wm = weight_function(:norm_surv; mu = zeros(d), sigma = ones(d))
owes(X, y; weight_func = wm)
```

```ansi
0.002784627484568195
```

As in R, the logistic shapes are univariate only.

## Quantile and interval scores

### Quantile score (pinball loss)

The quantile score at level $\alpha$ with forecast $q$ and observation $y$ is

$$\mathrm{QS}_\alpha(q, y) = \bigl(\mathbf{1}\{y < q\} - \alpha\bigr)(q - y)$$

which equals $(1-\alpha)(q-y)$ when $y < q$ and $\alpha(y-q)$ when $y \ge q$.

```julia
levels = [0.1, 0.5, 0.9]
qs     = [-1.28, 0.0, 1.28]  # standard-normal quantiles
quantile_score(levels, qs, 1.0)   # mean pinball loss across the levels
```

```ansi
0.252
```

```julia
quantile_score(levels, qs, 1.0; reduce = identity)   # one score per level
```

```ansi
3-element Vector{Float64}:
 0.22800000000000004
 0.5
 0.027999999999999997
```

### Interval score

The interval score for a $(1-\alpha)$ central prediction interval $[\ell, u]$ is

$$\mathrm{IS}_\alpha(\ell, u, y) = (u - \ell)
  + \frac{2}{\alpha}(\ell - y)\,\mathbf{1}\{y < \ell\}
  + \frac{2}{\alpha}(y - u)\,\mathbf{1}\{y > u\}$$

In this package the `level` argument is the nominal _coverage_ $1 - \alpha$ (e.g. `level = 0.9` for a 90% interval):

```julia
# 90% prediction interval for N(0,1): roughly (−1.645, 1.645)
interval_score(-1.645, 1.645, 0.5, 0.9)
```

```ansi
3.2900000000000014
```

`decompose(interval_score, ...)` splits the score into the width of the interval (`dispersion`) and the penalties for an observation below it (`overprediction`) or above it (`underprediction`). The three parts sum to the score:

```julia
decompose(interval_score, -1.645, 1.645, 2.5, 0.9)
```

```ansi
(dispersion = 3.29, overprediction = 0.0, underprediction = 17.1)
```

### Weighted interval score

The weighted interval score (Bracher et al. 2021) combines a median forecast $m$ and $K$ central prediction intervals with coverage levels $1 - \alpha_1, \ldots, 1 - \alpha_K$:

$$\mathrm{WIS}(y) = \frac{1}{K + 1/2}\Bigl(\tfrac{1}{2}|y - m| + \sum_{k=1}^{K} \frac{\alpha_k}{2}\,\mathrm{IS}_{\alpha_k}(\ell_k, u_k, y)\Bigr)$$

With these weights it equals twice the mean quantile score over the $2K + 1$ quantile levels. `wis` takes either the interval bounds, median and coverages, or quantile levels and forecasts, where every level other than 0.5 needs its partner at one minus that level:

```julia
wis([-0.674, -1.282], [0.674, 1.282], 0.0, 1.5, [0.5, 0.8])
```

```ansi
0.95496
```

```julia
wis([0.1, 0.25, 0.5, 0.75, 0.9], [-1.282, -0.674, 0.0, 0.674, 1.282], 1.5)
```

```ansi
0.95496
```

`decompose(wis, ...)` returns the same split as `decompose(interval_score, ...)`, with each part weighted and divided by $K + 1/2$ as in the sum above:

```julia
decompose(wis, [0.1, 0.25, 0.5, 0.75, 0.9], [-1.282, -0.674, 0.0, 0.674, 1.282], 1.5)
```

```ansi
(dispersion = 0.23735999999999996, overprediction = 0.0, underprediction = 0.7176)
```

## Ranked probability score

The ranked probability score (Epstein 1969) is for categorical / ordinal forecasts over $K \ge 2$ ordered categories. Given a vector of forecast probabilities $p = (p_1, \ldots, p_K)$ and an observed category $y \in \{1, \ldots, K\}$:

$$\mathrm{RPS}(p, y) = \sum_{k=1}^{K} (P_k - \mathbf{1}\{y \le k\})^2,
\quad P_k = \sum_{j=1}^{k} p_j$$

```julia
p = [0.2, 0.5, 0.3]   # probabilities over 3 ordered categories
rps(p, 2)              # category 2 was observed
```

```ansi
0.13000000000000003
```

```julia
rps(p, 1)
```

```ansi
0.7300000000000002
```

## References
- Jordan, A., Krüger, F., & Lerch, S. (2019). Evaluating Probabilistic Forecasts with scoringRules. _Journal of Statistical Software_, 90(12), 1–37. [doi:10.18637/jss.v090.i12](https://doi.org/10.18637/jss.v090.i12)

- Allen, S. (2024). Weighted scoringRules: Emphasizing Particular Outcomes When Evaluating Probabilistic Forecasts. _Journal of Statistical Software_, 110(8), 1–26. [doi:10.18637/jss.v110.i08](https://doi.org/10.18637/jss.v110.i08)

- Diks, C., Panchenko, V., & van Dijk, D. (2011). Likelihood-based scoring rules for comparing density forecasts in tails. _Journal of Econometrics_, 163, 215–230. [doi:10.1016/j.jeconom.2011.04.001](https://doi.org/10.1016/j.jeconom.2011.04.001)

- Gneiting, T. & Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. _JASA_, 102, 359–378.

- Scheuerer, M. & Hamill, T. M. (2015). Variogram-based proper scoring rules for probabilistic forecasts of multivariate quantities. _Monthly Weather Review_, 143, 1321–1334.

- Bracher, J., Ray, E. L., Gneiting, T., & Reich, N. G. (2021). Evaluating epidemic forecasts in an interval format. _PLOS Computational Biology_, 17(2), e1008618. [doi:10.1371/journal.pcbi.1008618](https://doi.org/10.1371/journal.pcbi.1008618)

- Epstein, E. S. (1969). A scoring system for probability forecasts of ranked categories. _Journal of Applied Meteorology and Climatology_, 8, 985–987.

- Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. _Quarterly Journal of the Royal Meteorological Society_, 140, 1917–1923. [doi:10.1002/qj.2270](https://doi.org/10.1002/qj.2270)

- Krüger, F., Lerch, S., Thorarinsdottir, T. L., & Gneiting, T. (2021). Predictive inference based on Markov chain Monte Carlo output. _International Statistical Review_, 89, 274–301. [doi:10.1111/insr.12405](https://doi.org/10.1111/insr.12405)
