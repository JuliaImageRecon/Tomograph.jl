# Terms of a problem: penalties and constraints, shared by linear and nonlinear problems

"""
    AbstractPenalty

A penalty function of the unknown, such as [`L2`](@ref) or [`TV`](@ref). Penalties are given in the
`penalties` of a problem, on their own, of a transform of the unknown ([`Transformed`](@ref)), or
restricted to parts ([`OnPart`](@ref)).
"""
abstract type AbstractPenalty end

"""
    L2(lambda)

The term `lambda * ||x||_2^2`.
"""
struct L2{T<:Real} <: AbstractPenalty
  lambda::T
end

"""
    L1(lambda)

The term `lambda * ||x||_1`: sparsity, usually of a transform of the image (see [`Transformed`](@ref)).
"""
struct L1{T<:Real} <: AbstractPenalty
  lambda::T
end

# Penalty functions that act along dimensions of the unknown name them; the solver backend receives
# the shape of the values they act on (a subproblem's unknown, a part of it, or the domain of a
# transform) and finds the dimensions in it. `nothing` means all dimensions.
const DimNames = Union{Nothing,Symbol,Tuple{Vararg{Symbol}}}
dimnames(d::Symbol) = (d,)
dimnames(d) = d

"""
    TV(lambda; dims=nothing, iterationsTV=10)

Total variation `lambda * sum |grad x|`: images with few edges. `dims` names the dimensions of the
unknown to take differences along (a name or a tuple of names, default all dimensions of a subproblem's
unknown). `iterationsTV` is the number of iterations of its proximal map; along a single dimension
an exact direct algorithm is used and `iterationsTV` has no effect. Like the other penalties that
act along dimensions, it needs the shape of the values it acts on: on a [`JointDomain`](@ref) it is
restricted to one part with [`OnPart`](@ref), and of a transform it needs the transform's
`domain` ([`Transformed`](@ref)).
"""
struct TV{T<:Real,D<:DimNames} <: AbstractPenalty
  lambda::T
  dims::D
  iterationsTV::Int
end
TV(lambda::Real; dims::DimNames=nothing, iterationsTV::Integer=10) = TV(lambda, dimnames(dims), Int(iterationsTV))

"""
    L21(lambda; dims)

Group sparsity `lambda * sum_g ||x_g||_2`: the groups are the values that differ only along `dims`
(for example the coils, `dims = :coil`), so a group is either kept or removed as a whole. `dims` must
be the last dimensions of a subproblem's unknown in memory order. Needs a shape; see [`TV`](@ref).
"""
struct L21{T<:Real,D<:Tuple{Vararg{Symbol}}} <: AbstractPenalty
  lambda::T
  dims::D
end
L21(lambda::Real; dims::Union{Symbol,Tuple{Vararg{Symbol}}}) = L21(lambda, dimnames(dims))

"""
    Nuclear(lambda; dims)

The nuclear norm `lambda * ||X||_*` of the unknown as a matrix `X` whose columns run along `dims`
(for example `dims = :time`) and whose rows run along the other dimensions: a low-rank image series.
`dims` must be the last dimensions of a subproblem's unknown in memory order. Needs a shape; see
[`TV`](@ref).
"""
struct Nuclear{T<:Real,D<:Tuple{Vararg{Symbol}}} <: AbstractPenalty
  lambda::T
  dims::D
end
Nuclear(lambda::Real; dims::Union{Symbol,Tuple{Vararg{Symbol}}}) = Nuclear(lambda, dimnames(dims))

"""
    LLR(lambda; block, randshift=true, fullyOverlapping=false, L=1)

Locally low rank: the nuclear norm of patches. `block` gives the patch size along the first
dimensions of a subproblem's unknown, by name (`block = (x = 4, y = 4)`); the remaining dimensions, at
least one, such as time, form the columns of each patch matrix. `randshift` shifts the patches
randomly in every iteration, `fullyOverlapping` uses all overlapping patches instead of a tiling,
and `L` splits the columns into `L` groups that are thresholded separately (RegularizedLeastSquares'
`LLRRegularization`). Needs a shape; see [`TV`](@ref).
"""
struct LLR{T<:Real,B<:NamedTuple} <: AbstractPenalty
  lambda::T
  block::B
  randshift::Bool
  fullyOverlapping::Bool
  L::Int
end
LLR(lambda::Real; block::NamedTuple, randshift::Bool=true, fullyOverlapping::Bool=false, L::Integer=1) =
  LLR(lambda, block, randshift, fullyOverlapping, Int(L))

"""
    PlugAndPlay(lambda, model; input_transform=nothing, ignoreIm=false)

A learned denoiser `model` used as a proximal map (plug and play), applied to the unknown of a
subproblem in its shape. `lambda` in [0, 1] is the step from the unknown towards the denoised image.
`input_transform` scales the input of the model (`nothing`: the backend's default, a min-max
scaling); `ignoreIm` denoises the real part only. Needs a shape; see [`TV`](@ref).
"""
struct PlugAndPlay{T<:Real,M,I} <: AbstractPenalty
  lambda::T
  model::M
  input_transform::I
  ignoreIm::Bool
end
PlugAndPlay(lambda::Real, model; input_transform=nothing, ignoreIm::Bool=false) =
  PlugAndPlay(lambda, model, input_transform, ignoreIm)

"""
    Transformed(W, penalty; domain=nothing)

The penalty of `W x` instead of the unknown `x`, such as `Transformed(W, L1(lambda))` for sparse
wavelet coefficients. `W` is an operator that maps the unknown of a subproblem (or, under
[`OnPart`](@ref), the values of the part) and that Tomograph does not look into. `domain` is a
domain (`Tomograms.AbstractDomain`) with the dimensions and sizes of `W x`; penalties that act along
named dimensions ([`TV`](@ref), [`L21`](@ref), [`Nuclear`](@ref), [`LLR`](@ref),
[`PlugAndPlay`](@ref)) need it to find them.
"""
struct Transformed{W,P,D}
  transform::W
  term::P
  domain::D
  function Transformed(W::TW, term::P; domain::D=nothing) where {TW,P,D}
    term isa AbstractPenalty || isbackendterm(term) ||
      throw(ArgumentError("Transformed takes a penalty or a term of the backend, got $(typeof(term))"))
    domain === nothing || domain isa AbstractDomain ||
      throw(ArgumentError("the domain of a transform is a Tomograms.AbstractDomain, got $(typeof(domain))"))
    domain === nothing || prod(size(domain)) == size(W, 1) ||
      throw(DimensionMismatch("the domain of the transform has $(prod(size(domain))) values, W has $(size(W, 1)) rows"))
    new{TW,P,D}(W, term, domain)
  end
end

abstract type AbstractConstraint end

"""
    RealProjection()

Constrains the unknown to real values. Solvers apply it as a projection: proximal and row-action
solvers (FISTA, Kaczmarz) in every iteration, CGNR once after its last iteration.
"""
struct RealProjection <: AbstractConstraint end

"""
    PositiveProjection()

Constrains the unknown to nonnegative real values (the projection also takes the real part).
Applied as for [`RealProjection`](@ref): in every iteration of FISTA and Kaczmarz, once after the
last iteration of CGNR.
"""
struct PositiveProjection <: AbstractConstraint end

"""
    Projection(f)

Constrains the unknown to the set that `f` projects onto: `f(x)` returns the projection of the flat
unknown of a subproblem `x`. Applied like [`RealProjection`](@ref), but not accepted by CGNR.
"""
struct Projection{F} <: AbstractConstraint
  f::F
end

"""
    isbackendterm(term)

Whether `term` is a term of a solver backend, passed through untranslated: only that backend
accepts it. A backend adds a method for its terms.
"""
isbackendterm(term) = false

"""
    OnPart(part, term)
    OnPart((part1, part2, ...), term)

Restricts a penalty (also a [`Transformed`](@ref) one), a constraint ([`PositiveProjection`](@ref))
or a term of the backend to parts of a [`JointDomain`](@ref): `OnPart(:particles,
PositiveProjection())`. Without it, a term acts on the whole unknown.
"""
struct OnPart{P<:Tuple{Vararg{Symbol}},T}
  part::P
  term::T
  function OnPart(part::Tuple{Vararg{Symbol}}, term::T) where {T}
    term isa OnPart && throw(ArgumentError("OnPart of OnPart: give the parts as a tuple"))
    term isa Union{AbstractPenalty,Transformed,AbstractConstraint} || isbackendterm(term) ||
      throw(ArgumentError("OnPart takes a penalty, a constraint or a term of the backend, got $(typeof(term))"))
    isempty(part) && throw(ArgumentError("OnPart needs at least one part"))
    new{typeof(part),T}(part, term)
  end
end
OnPart(part::Symbol, term) = OnPart((part,), term)

Base.show(io::IO, q::Transformed) = print(io, "Transformed(", nameof(typeof(q.transform)), ", ", q.term, ")")
Base.show(io::IO, t::L2) = print(io, "L2(", t.lambda, ")")
Base.show(io::IO, t::L1) = print(io, "L1(", t.lambda, ")")
Base.show(io::IO, t::TV) = print(io, "TV(", t.lambda, t.dims === nothing ? "" : "; dims=$(t.dims)", ")")
Base.show(io::IO, t::L21) = print(io, "L21(", t.lambda, "; dims=", t.dims, ")")
Base.show(io::IO, t::Nuclear) = print(io, "Nuclear(", t.lambda, "; dims=", t.dims, ")")
Base.show(io::IO, t::LLR) = print(io, "LLR(", t.lambda, "; block=", t.block, ")")
Base.show(io::IO, t::PlugAndPlay) = print(io, "PlugAndPlay(", t.lambda, ")")

# the kind of a term: its type without the parameters, with the kind of the term it wraps
termkind(q) = string(nameof(typeof(q)))
termkind(q::Transformed) = "Transformed(" * termkind(q.term) * ")"
termkind(q::OnPart) = "OnPart(" * termkind(q.term) * ", " * join(q.part, ", ") * ")"
