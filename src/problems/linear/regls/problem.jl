# Penalties and constraints of a block as terms of RegularizedLeastSquares

lambda(q::Penalty) = q.term.lambda
lambda(q::OnPart) = lambda(q.term)
# a plain L2 penalty of the image, which solvers like CGNR fold into their iteration
isl2(q) = q isa Union{Penalty{<:L2,Nothing},OnPart{<:Any,<:Penalty{<:L2,Nothing}}}
termranges(q, ranges) = Tuple(ranges)
termranges(q::OnPart, ranges) = map(n -> ranges[n], q.part)

function rlsterms(bp::BlockProblem, spec::RegLSSpec)
  n, ranges, basis = unknowns(bp), bp.ranges, bp.term.basis
  name = nameof(typeof(spec))
  terms = Any[]
  if foldsL2(spec)
    l2 = filter(isl2, bp.penalties)
    if !isempty(l2)
      # the L2 weight of every value of the unknown
      w = zeros(n)
      for q in l2, r in termranges(q, ranges)
        w[r] .+= lambda(q)
      end
      if allequal(w)
        push!(terms, inbasis(RegularizedLeastSquares.L2Regularization(w[1]), basis))
      else
        perentryL2(spec) ||
          throw(ArgumentError("$name takes one L2 weight for the whole unknown; for weights per part use KaczmarzSpec"))
        basis === nothing || throw(ArgumentError("L2 weights per part together with a basis are not supported yet"))
        all(>(0), w) || throw(ArgumentError("with L2 weights per part, every part needs a positive weight"))
        push!(terms, RegularizedLeastSquares.L2Regularization(w))
      end
    end
    others = filter(!isl2, bp.penalties)
  else
    others = bp.penalties
  end
  # the other penalties and the constraints, as terms of the backend
  for q in (others..., bp.constraints...)
    push!(terms, inbasis(rlsterm(q, n, ranges), basis))
  end
  identity.(terms)
end

rlsterm(q::Penalty, n, ranges) = transformed(rlspenalty(q.term), q.transform)
rlspenalty(r::L2) = RegularizedLeastSquares.L2Regularization(r.lambda)
rlspenalty(r::L1) = RegularizedLeastSquares.L1Regularization(r.lambda)
transformed(reg, ::Nothing) = reg
transformed(reg, W) = RegularizedLeastSquares.TransformedRegularization(reg, W)
rlsterm(::RealProjection, n, ranges) = RegularizedLeastSquares.RealRegularization()
rlsterm(::PositiveProjection, n, ranges) = RegularizedLeastSquares.PositiveRegularization()
rlsterm(r::RegularizedLeastSquares.AbstractRegularization, n, ranges) = r
function rlsterm(q::OnPart, n, ranges)
  mask = zeros(Bool, n)
  for r in termranges(q, ranges)
    mask[r] .= true
  end
  RegularizedLeastSquares.MaskedRegularization(rlsterm(q.term, n, ranges), mask)
end

# a term on the image x = B c as a term on the coefficients c
inbasis(reg, ::Nothing) = reg
inbasis(reg, B) = RegularizedLeastSquares.TransformedRegularization(reg, B)
