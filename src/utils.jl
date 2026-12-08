# Small numerical helpers shared across scoring-rule implementations.

# Standard normal pdf, cdf and quantile, written out to avoid constructing a `Normal`
# object in hot inner loops.
@inline _norm_pdf(x::Real) = exp(-x^2 / 2) / sqrt(2 * oftype(float(x), pi))
@inline _norm_cdf(x::Real) = erfc(-x / sqrt(oftype(float(x), 2))) / 2
@inline _norm_invcdf(p::Real) = -sqrt(oftype(float(p), 2)) * erfcinv(2 * p)
@inline _norm_logpdf(x::Real) = -(x^2 + log(2 * oftype(float(x), pi))) / 2

# Below this |shape| the general GEV closed form is less accurate than its
# Gumbel limit. The two error sources cross near √eps: the general CRPS cancels
# two terms of size 1/ξ, losing a relative `eps/ξ`, while the Gumbel limit is
# wrong by O(ξ). The worst relative error either side of the threshold is then
# around 3·10⁻⁸, against the 7·10⁻⁵ that a threshold of 10⁻¹² leaves.
const _SHAPE_ATOL = sqrt(eps(Float64))

# The floating-point type to compute in. `float` needs a numeric type, and an
# array declared `Any` (as one read from a table often is) has none, and there
# its elements decide.
_float_type(A::AbstractArray{<:Number}) = float(eltype(A))
_float_type(A::AbstractArray) = float(mapreduce(typeof, promote_type, A; init = Bool))
