# What each solver of RegularizedLeastSquares takes (check, before any block is built) and how it is
# built for one block (init), one method per solver or group of solvers that take the same; and
# solve! for all of them

# --- check -------------------------------------------------------------------------------------

function check(p::LinearInverseProblem, spec::CGNRSpec)
  checkconstraints(p)
  # CGNR applies only the real and the positive projection
  for q in (p.constraints..., p.penalties...)
    role(q) == :projection && !realorpositive(q) &&
      throw(ArgumentError("CGNRSpec takes only RealProjection and PositiveProjection, got $(typeof(q))"))
  end
  checkfolding(p, spec, 0; hint="; for L1 or a penalty with a transform use FISTASpec")
end
check(p::LinearInverseProblem, spec::Union{KaczmarzSpec,DirectSolverSpec,PseudoInverseSpec}) =
  (checkconstraints(p); checkfolding(p, spec, 1))
check(p::LinearInverseProblem, spec::Union{FISTASpec,OptISTASpec,POGMSpec,OSSARTSpec}) =
  (checkconstraints(p); checkpenalties(p, spec, 1))
check(p::LinearInverseProblem, ::Union{ADMMSpec,SplitBregmanSpec}) = checkconstraints(p)

function checkconstraints(p)
  for q in p.constraints
    role(q) == :projection || throw(ArgumentError("$(typeof(q)) is not a projection; it belongs to the penalties"))
  end
end
realorpositive(q::OnPart) = realorpositive(q.term)
realorpositive(q) = q isa Union{RealProjection,PositiveProjection} ||
  q isa RLS.AbstractRegularization && RLS.sinktype(q) <: Union{RLS.RealRegularization,RLS.PositiveRegularization}
# solvers that fold L2 penalties into their iteration take them only plain, and n other penalties
function checkfolding(p, spec, n; hint="")
  name, roles = nameof(typeof(spec)), map(role, p.penalties)
  :l2 in roles && throw(ArgumentError("$name takes L2 penalties only without a transform; " *
                                      "for an L2 penalty of a transform use FISTASpec"))
  k = count(==(:prox), roles)
  k <= n || throw(ArgumentError("$name allows $n penalties besides plain L2 penalties, got $k" * hint))
end
# the other solvers apply n penalties by their proximal maps
function checkpenalties(p, spec, n)
  k = count(q -> role(q) != :projection, p.penalties)
  k <= n || throw(ArgumentError("$(nameof(typeof(spec))) allows $n penalties, got $k"))
end

# --- init --------------------------------------------------------------------------------------

"""
    RegLSState

The solver of RegularizedLeastSquares for one block and the data it runs on.
"""
struct RegLSState{S,D,X}
  solver::S
  data::D
  x0::X
end

init(bp::BlockProblem, spec::CGNRSpec; ctx::Context) = normalstate(RLS.CGNR, bp, spec, foldingterms(bp, spec))

function init(bp::BlockProblem, spec::KaczmarzSpec; ctx::Context)
  t = bp.term
  # Kaczmarz works on the rows of A and the entries of b
  (t.A === nothing || t.b === nothing) &&
    throw(ArgumentError("KaczmarzSpec needs the forward operator A and the data b: it works on the rows of A"))
  reg = foldingterms(bp, spec; perentry=true)
  RegLSState(RLS.Kaczmarz(t.A; regoption(reg)..., options(spec)...), t.b, t.x0)
end

init(bp::BlockProblem, spec::DirectSolverSpec; ctx::Context) = factorized(RLS.DirectSolver, bp, spec)
init(bp::BlockProblem, spec::PseudoInverseSpec; ctx::Context) = factorized(RLS.PseudoInverse, bp, spec)
function factorized(solver, bp, spec)
  t, name = bp.term, nameof(typeof(spec))
  # the solver factorizes A'A or decomposes A
  t.A isa AbstractMatrix && t.b !== nothing ||
    throw(ArgumentError("$name needs A as a matrix and the data b, got A of type $(typeof(t.A))"))
  reg = foldingterms(bp, spec)
  # it needs an L2 term among its terms: weight zero when the problem has none
  isempty(reg) || any(r -> RLS.sinktype(r) <: RLS.L2Regularization, reg) || pushfirst!(reg, RLS.L2Regularization(0.0))
  RegLSState(solver(t.A; regoption(reg)..., options(spec)...), t.b, t.x0)
end

init(bp::BlockProblem, spec::FISTASpec; ctx::Context) = proxgradient(RLS.FISTA, bp, spec)
init(bp::BlockProblem, spec::OptISTASpec; ctx::Context) = proxgradient(RLS.OptISTA, bp, spec)
init(bp::BlockProblem, spec::POGMSpec; ctx::Context) = proxgradient(RLS.POGM, bp, spec)
function proxgradient(solver, bp, spec)
  reg = allterms(bp)
  # the solver needs a term with a proximal map besides the projections: L1 with weight zero
  isempty(reg) || any(r -> role(r) != :projection, reg) || pushfirst!(reg, RLS.L1Regularization(0.0))
  normalstate(solver, bp, spec, reg)
end

init(bp::BlockProblem, spec::ADMMSpec; ctx::Context) = splitting(RLS.ADMM, bp, spec, ctx)
init(bp::BlockProblem, spec::SplitBregmanSpec; ctx::Context) = splitting(RLS.SplitBregman, bp, spec, ctx)
function splitting(solver, bp, spec, ctx)
  reg, regTrafo = splitterms(bp, ctx)
  normalstate(solver, bp, spec, isempty(reg) ? (;) : (; reg, regTrafo))
end

function init(bp::BlockProblem, spec::OSSARTSpec; ctx::Context)
  t = bp.term
  # OSSART works on blocks of rows of A
  (t.A === nothing || t.b === nothing) &&
    throw(ArgumentError("OSSARTSpec needs the forward operator A and the data b: it works on blocks of rows of A"))
  blocks = t.A isa RLS.LinearOperatorCollection.RowBlockOp ? (; blocks=t.A) : (;)
  RegLSState(RLS.OSSART(t.A; blocks..., regoption(allterms(bp))..., options(spec)...), t.b, t.x0)
end

# A solver on the normal equations: from AHA and AHb when AHb is given, otherwise from A and b (and
# AHA if given). `reg` are its terms, or the keywords of its terms.
function normalstate(solver, bp, spec, reg)
  t = bp.term
  opts = (; (reg isa NamedTuple ? reg : regoption(reg))..., options(spec)...)
  if t.AHb !== nothing
    RegLSState(solver(nothing; AHA=t.AHA === nothing ? t.A' * t.A : t.AHA, opts...), t.AHb, t.x0)
  else
    RegLSState(solver(t.A; (t.AHA === nothing ? (;) : (; t.AHA))..., opts...), t.b, t.x0)
  end
end
# the terms as the keyword of a solver; without terms the solver's default
regoption(reg) = isempty(reg) ? (;) : (; reg=identity.(reg))
# the fields of the spec that are set, as keywords of the solver
options(s::RegLSSpec) = (; (n => getfield(s, n) for n in fieldnames(typeof(s)) if getfield(s, n) !== nothing)...)

# --- solve! ------------------------------------------------------------------------------------

function solve!(s::RegLSState; callbacks=nothing)
  opts = (; (s.x0 === nothing ? (;) : (; s.x0))..., (callbacks === nothing ? (;) : (; callbacks))...)
  RLS.solve!(s.solver, s.data; opts...)
end
