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
    push!(terms, inbasis(rlsterm(q, bp), basis))
  end
  identity.(terms)
end

# A term as a term of the backend. `shape` is the shape of the values the term acts on (a NamedTuple of
# dimension sizes), `nothing` if it acts on several parts of a joint domain at once.
rlsterm(q, bp::BlockProblem) = rlsterm(q, bp, length(bp.shapes) == 1 ? only(bp.shapes) : nothing)
function rlsterm(q::Penalty, bp, shape)
  q.transform === nothing || !needsshape(q.term) ||
    throw(ArgumentError("$(nameof(typeof(q.term))) acts along dimensions of the unknown and takes no transform"))
  transformed(rlspenalty(q.term, shape), q.transform)
end
rlsterm(::RealProjection, bp, shape) = RegularizedLeastSquares.RealRegularization()
rlsterm(::PositiveProjection, bp, shape) = RegularizedLeastSquares.PositiveRegularization()
rlsterm(c::Projection, bp, shape) = RegularizedLeastSquares.ProjectionRegularization(; projFunc=c.f)
rlsterm(r::RegularizedLeastSquares.AbstractRegularization, bp, shape) = r
function rlsterm(q::OnPart, bp, shape)
  n = unknowns(bp)
  mask = zeros(Bool, n)
  for r in termranges(q, bp.ranges)
    mask[r] .= true
  end
  partshape = length(q.part) == 1 ? bp.shapes[only(q.part)] : nothing
  RegularizedLeastSquares.MaskedRegularization(rlsterm(q.term, bp, partshape), mask)
end
transformed(reg, ::Nothing) = reg
transformed(reg, W) = RegularizedLeastSquares.TransformedRegularization(reg, W)

# the penalty terms; those that act along dimensions get them as positions in the shape
needsshape(::AbstractPenaltyTerm) = false
needsshape(::Union{TV,L21,Nuclear,LLR,PlugAndPlay}) = true
rlspenalty(r::L2, shape) = RegularizedLeastSquares.L2Regularization(r.lambda)
rlspenalty(r::L1, shape) = RegularizedLeastSquares.L1Regularization(r.lambda)
function rlspenalty(r::TV, shape)
  names = keys(checkshape(r, shape))
  dims = r.dims === nothing ? collect(1:length(names)) : positions(r, names, r.dims)
  # one dimension: Condat's direct algorithm; several: fast gradient projection
  RegularizedLeastSquares.TVRegularization(r.lambda; shape=Tuple(shape), dims=length(dims) == 1 ? only(dims) : dims,
                                           iterationsTV=r.iterationsTV)
end
rlspenalty(r::L21, shape) =
  RegularizedLeastSquares.L21Regularization(r.lambda; slices=prod(trailing(r, checkshape(r, shape), r.dims)))
function rlspenalty(r::Nuclear, shape)
  sz = Tuple(checkshape(r, shape))
  cols = prod(trailing(r, shape, r.dims))
  RegularizedLeastSquares.NuclearRegularization(r.lambda; svtShape=(div(prod(sz), cols), cols))
end
function rlspenalty(r::LLR, shape)
  names = keys(checkshape(r, shape))
  k = length(r.block)
  names[1:min(k, end)] == keys(r.block) && k < length(names) ||
    throw(ArgumentError("LLR: the patch dimensions $(keys(r.block)) must be the first dimensions of the block's " *
                        "unknown $names, followed by at least one more"))
  RegularizedLeastSquares.LLRRegularization(r.lambda; shape=Tuple(shape)[1:k], blockSize=Tuple(r.block),
                                            randshift=r.randshift, fullyOverlapping=r.fullyOverlapping, L=r.L)
end
function rlspenalty(r::PlugAndPlay, shape)
  sz = collect(Tuple(checkshape(r, shape)))
  r.input_transform === nothing ?
    RegularizedLeastSquares.PlugAndPlayRegularization(r.lambda; model=r.model, shape=sz, ignoreIm=r.ignoreIm) :
    RegularizedLeastSquares.PlugAndPlayRegularization(r.lambda; model=r.model, shape=sz, ignoreIm=r.ignoreIm,
                                                      input_transform=r.input_transform)
end
checkshape(r, shape) = shape === nothing ?
  throw(ArgumentError("$(nameof(typeof(r))) acts along dimensions of one part; restrict it with OnPart")) : shape
function positions(r, names, dims)
  map(dims) do d
    k = findfirst(==(d), names)
    k === nothing && throw(ArgumentError("$(nameof(typeof(r))): $d is not a dimension of the block's unknown $names"))
    k
  end |> collect
end
# the sizes of dims, which must be the last dimensions of the shape
function trailing(r, shape, dims)
  names = keys(shape)
  length(dims) <= length(names) && names[end-length(dims)+1:end] == dims ||
    throw(ArgumentError("$(nameof(typeof(r))): $dims must be the last dimensions of the block's unknown $names"))
  Tuple(shape)[end-length(dims)+1:end]
end

# a term on the image x = B c as a term on the coefficients c
inbasis(reg, ::Nothing) = reg
inbasis(reg, B) = RegularizedLeastSquares.TransformedRegularization(reg, B)

# The terms of a solver that splits off every penalty with its own transform (ADMM, SplitBregman):
# the penalties with their transforms `regTrafo`, and the projections. A penalty of a transform W is
# the plain term with W; with a basis B (image x = B c) the transform is W B, or B alone. Restricted
# penalties (OnPart) keep their mask and act on the image.
function rlssplitterms(bp::BlockProblem, ctx::Context)
  n, ranges, B = unknowns(bp), bp.ranges, bp.term.basis
  S = storage(ctx)
  reg, trafo = Any[], Any[]
  for q in bp.penalties
    if role(q) == :projection
      push!(reg, inbasis(rlsterm(q, bp), B))
    elseif q isa Penalty && q.transform !== nothing
      needsshape(q.term) &&
        throw(ArgumentError("$(nameof(typeof(q.term))) acts along dimensions of the unknown and takes no transform"))
      push!(reg, rlsterm(Penalty(q.term), bp))
      push!(trafo, B === nothing ? q.transform : q.transform * B)
    else
      push!(reg, rlsterm(q, bp))
      push!(trafo, B === nothing ? RegularizedLeastSquares.opEye(eltype(S), n; S) : B)
    end
  end
  for q in bp.constraints
    push!(reg, inbasis(rlsterm(q, bp), B))
  end
  identity.(reg), identity.(trafo)
end
