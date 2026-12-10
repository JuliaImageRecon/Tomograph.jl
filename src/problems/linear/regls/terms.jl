# Penalties and constraints of a block as terms of RegularizedLeastSquares

# The role of a penalty or constraint, as the constructors of the solvers sort their terms: a plain L2
# penalty, which some solvers fold into their iteration (:fold); a projection; another term whose
# innermost term is L2 (:l2, which those solvers would take for their L2 term); or any other term,
# applied by its proximal map (:prox)
role(q::OnPart) = role(q.term)
role(q::AbstractPenalty) = q isa L2 ? :fold : :prox
role(q::Transformed) = role(q.term) in (:fold, :l2) ? :l2 : :prox
role(::Union{RealProjection,PositiveProjection,Projection}) = :projection
function role(r::RLS.AbstractRegularization)
  T = RLS.sinktype(r)
  T <: RLS.AbstractProjectionRegularization ? :projection : T <: RLS.L2Regularization ? :l2 : :prox
end

# all penalties and constraints, each its own term
allterms(bp::BlockProblem) = rlsterms((bp.penalties..., bp.constraints...), bp)

# For the solvers that fold L2 penalties into their iteration (CGNR, Kaczmarz, DirectSolver,
# PseudoInverse): their constructors take one L2 term, so the plain L2 penalties are summed into it,
# per value of the unknown. Different weights per value only with `perentry`.
function foldingterms(bp::BlockProblem, spec; perentry=false)
  n, basis = sum(length, bp.ranges), bp.term.basis
  others = rlsterms((filter(q -> role(q) != :fold, bp.penalties)..., bp.constraints...), bp)
  l2 = filter(q -> role(q) == :fold, bp.penalties)
  isempty(l2) && return others
  w = zeros(n)
  for q in l2, r in (q isa OnPart ? map(p -> bp.ranges[p], q.part) : Tuple(bp.ranges))
    w[r] .+= (q isa OnPart ? q.term : q).lambda
  end
  allequal(w) && return [inbasis(RLS.L2Regularization(w[1]), basis); others]
  name = nameof(typeof(spec))
  perentry ||
    throw(ArgumentError("$name takes one L2 weight for the whole unknown; for weights per part use KaczmarzSpec"))
  basis === nothing || throw(ArgumentError("L2 weights per part together with a basis are not supported yet"))
  all(>(0), w) || throw(ArgumentError("with L2 weights per part, every part needs a positive weight"))
  [RLS.L2Regularization(w); others]
end

# For the solvers that split off every penalty with its own transform (ADMM, SplitBregman): the
# penalties and their transforms `regTrafo`, and the projections. A penalty of a transform W is the
# plain term with W; with a basis B (image x = B c) the transform is W B, or B alone. Penalties
# restricted with OnPart keep their mask and act on the image.
function splitterms(bp::BlockProblem, ctx::Context)
  n, B = sum(length, bp.ranges), bp.term.basis
  reg, trafo = Any[], Any[]
  for q in bp.penalties
    if role(q) == :projection
      push!(reg, inbasis(rlsterm(q, bp), B))
    elseif q isa Transformed
      push!(reg, rlsterm(q.term, bp, domainshape(q.domain)))
      push!(trafo, B === nothing ? q.transform : q.transform * B)
    else
      push!(reg, rlsterm(q, bp))
      push!(trafo, B === nothing ? RLS.opEye(eltype(storage(ctx)), n; S=storage(ctx)) : B)
    end
  end
  append!(reg, rlsterms(bp.constraints, bp))
  identity.(reg), identity.(trafo)
end

# terms of the image, on the coefficients with a basis
rlsterms(qs, bp) = Any[inbasis(rlsterm(q, bp), bp.term.basis) for q in qs]
# a term on the image x = B c as a term on the coefficients c
inbasis(reg, ::Nothing) = reg
inbasis(reg, B) = RLS.TransformedRegularization(reg, B)

# One term as a term of the backend. `shape` is the shape of the values the term acts on (a
# NamedTuple of dimension sizes), `nothing` if it acts on several parts of a joint domain at once.
rlsterm(q, bp::BlockProblem) = rlsterm(q, bp, length(bp.shapes) == 1 ? only(bp.shapes) : nothing)
rlsterm(r::RLS.AbstractRegularization, bp, shape) = r
rlsterm(::RealProjection, bp, shape) = RLS.RealRegularization()
rlsterm(::PositiveProjection, bp, shape) = RLS.PositiveRegularization()
rlsterm(c::Projection, bp, shape) = RLS.ProjectionRegularization(; projFunc=c.f)
rlsterm(q::Transformed, bp, shape) =
  RLS.TransformedRegularization(rlsterm(q.term, bp, domainshape(q.domain)), q.transform)
function rlsterm(q::OnPart, bp, shape)
  mask = zeros(Bool, sum(length, bp.ranges))
  foreach(p -> mask[bp.ranges[p]] .= true, q.part)
  partshape = length(q.part) == 1 ? bp.shapes[only(q.part)] : nothing
  RLS.MaskedRegularization(rlsterm(q.term, bp, partshape), mask)
end
rlsterm(r::L2, bp, shape) = RLS.L2Regularization(r.lambda)
rlsterm(r::L1, bp, shape) = RLS.L1Regularization(r.lambda)
function rlsterm(r::TV, bp, shape)
  names = keys(checkshape(r, shape))
  dims = r.dims === nothing ? collect(1:length(names)) : positions(r, names, r.dims)
  # one dimension: Condat's direct algorithm; several: fast gradient projection
  RLS.TVRegularization(r.lambda; shape=Tuple(shape), dims=length(dims) == 1 ? only(dims) : dims,
                       iterationsTV=r.iterationsTV)
end
rlsterm(r::L21, bp, shape) = RLS.L21Regularization(r.lambda; slices=prod(trailing(r, checkshape(r, shape), r.dims)))
function rlsterm(r::Nuclear, bp, shape)
  sz = Tuple(checkshape(r, shape))
  cols = prod(trailing(r, shape, r.dims))
  RLS.NuclearRegularization(r.lambda; svtShape=(div(prod(sz), cols), cols))
end
function rlsterm(r::LLR, bp, shape)
  names = keys(checkshape(r, shape))
  k = length(r.block)
  names[1:min(k, end)] == keys(r.block) && k < length(names) ||
    throw(ArgumentError("LLR: the patch dimensions $(keys(r.block)) must be the first dimensions of the block's " *
                        "unknown $names, followed by at least one more"))
  RLS.LLRRegularization(r.lambda; shape=Tuple(shape)[1:k], blockSize=Tuple(r.block), randshift=r.randshift,
                        fullyOverlapping=r.fullyOverlapping, L=r.L)
end
function rlsterm(r::PlugAndPlay, bp, shape)
  scaling = r.input_transform === nothing ? (;) : (; r.input_transform)
  RLS.PlugAndPlayRegularization(r.lambda; model=r.model, shape=collect(Tuple(checkshape(r, shape))),
                                ignoreIm=r.ignoreIm, scaling...)
end

# the shape of the values of a transform, from its domain
domainshape(::Nothing) = nothing
domainshape(d) = NamedTuple{Tuple(Tomograms.dims(d))}(Tuple(size(d)))
checkshape(r, shape) = shape === nothing ?
  throw(ArgumentError("$(nameof(typeof(r))) acts along named dimensions and needs their sizes: restrict it to one " *
                      "part with OnPart, or give the domain of its transform, Transformed(W, term; domain)")) : shape
function positions(r, names, dims)
  map(collect(dims)) do d
    k = findfirst(==(d), names)
    k === nothing && throw(ArgumentError("$(nameof(typeof(r))): $d is not a dimension of the block's unknown $names"))
    k
  end
end
# the sizes of dims, which must be the last dimensions of the shape
function trailing(r, shape, dims)
  names = keys(shape)
  length(dims) <= length(names) && names[end-length(dims)+1:end] == dims ||
    throw(ArgumentError("$(nameof(typeof(r))): $dims must be the last dimensions of the block's unknown $names"))
  Tuple(shape)[end-length(dims)+1:end]
end
