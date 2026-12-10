# Terms of a problem: penalties and constraints, shared by linear and nonlinear problems

abstract type AbstractPenaltyTerm end

"""
    L2(lambda)

The term `lambda * ||x||_2^2`.
"""
struct L2{T<:Real} <: AbstractPenaltyTerm
  lambda::T
end

"""
    L1(lambda)

The term `lambda * ||x||_1`: sparsity, usually of a transform of the image (see [`Penalty`](@ref)).
"""
struct L1{T<:Real} <: AbstractPenaltyTerm
  lambda::T
end

"""
    Penalty(term; transform=nothing)

A penalty of the problem, the same for every block: `term` of the image, or with `transform = W` of
`W x`, such as the wavelet coefficients of the image. `W` is an operator Tomograph does not look into.
"""
struct Penalty{R<:AbstractPenaltyTerm,W}
  term::R
  transform::W
end
Penalty(term::AbstractPenaltyTerm; transform=nothing) = Penalty(term, transform)

abstract type AbstractConstraint end

"""
    RealProjection()

Projects the unknown onto real values in every iteration.
"""
struct RealProjection <: AbstractConstraint end

"""
    PositiveProjection()

Projects the unknown onto nonnegative real values in every iteration (also takes the real part).
"""
struct PositiveProjection <: AbstractConstraint end

"""
    isbackendterm(term)

Whether `term` is a term of a solver backend, passed through untranslated: only that backend
accepts it. A backend adds a method for its terms.
"""
isbackendterm(term) = false

"""
    OnPart(part, term)
    OnPart((part1, part2, ...), term)

Restricts a [`Penalty`](@ref), a constraint ([`PositiveProjection`](@ref)) or a term of the backend
to parts of a [`JointDomain`](@ref): `OnPart(:particles, PositiveProjection())`. Without it, a term
acts on the whole unknown.
"""
struct OnPart{P<:Tuple{Vararg{Symbol}},T}
  part::P
  term::T
  function OnPart(part::Tuple{Vararg{Symbol}}, term::T) where {T}
    term isa OnPart && throw(ArgumentError("OnPart of OnPart: give the parts as a tuple"))
    term isa Union{Penalty,AbstractConstraint} || isbackendterm(term) ||
      throw(ArgumentError("OnPart takes a penalty, a constraint or a term of the backend, got $(typeof(term))"))
    isempty(part) && throw(ArgumentError("OnPart needs at least one part"))
    new{typeof(part),T}(part, term)
  end
end
OnPart(part::Symbol, term) = OnPart((part,), term)

Base.show(io::IO, q::Penalty) =
  print(io, "Penalty(", q.term, q.transform === nothing ? "" : "; transform=$(nameof(typeof(q.transform)))", ")")
Base.show(io::IO, t::L2) = print(io, "L2(", t.lambda, ")")
Base.show(io::IO, t::L1) = print(io, "L1(", t.lambda, ")")
