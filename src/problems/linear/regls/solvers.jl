# What each solver of RegularizedLeastSquares takes (check, before any subproblem is built) and how it is
# built for one subproblem (init), one method per solver or group of solvers that take the same; and
# solve! for all of them

# --- check -------------------------------------------------------------------------------------

function check(p::TomographicProblem, spec::CGNRSpec)
  checkconstraints(p)
  # CGNR applies only the real and the positive projection
  for q in (p.constraints..., p.penalties...)
    role(q) == :projection && !realorpositive(q) &&
      throw(ArgumentError("CGNRSpec takes only RealProjection and PositiveProjection, got $(typeof(q))"))
  end
  checkfolding(p, spec, 0; hint="; for L1 or a penalty with a transform use FISTASpec")
end
check(p::TomographicProblem, spec::Union{KaczmarzSpec,DirectSolverSpec,PseudoInverseSpec}) =
  (checkconstraints(p); checkfolding(p, spec, 1))
check(p::TomographicProblem, spec::Union{FISTASpec,OptISTASpec,POGMSpec,OSSARTSpec}) =
  (checkconstraints(p); checkpenalties(p, spec, 1))
check(p::TomographicProblem, ::Union{ADMMSpec,SplitBregmanSpec}) = checkconstraints(p)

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

The solver of RegularizedLeastSquares for a subproblem and the data it runs on.
"""
struct RegLSState{S,D,X}
  solver::S
  data::D
  x0::X
end
RegLSState(solver, t::DataTerm, spec::RegLSSpec) = RegLSState(solver, solverdata(t, spec), t.x0)

# the data a solver runs on: those that work on A take b, those on the normal equations AHb if it is given
solverdata(t::DataTerm, ::Union{KaczmarzSpec,DirectSolverSpec,PseudoInverseSpec,OSSARTSpec}) = t.b
solverdata(t::DataTerm, ::RegLSSpec) = t.AHb === nothing ? t.b : t.AHb

init(sp::Subproblem, spec::CGNRSpec; ctx::Context) = normalstate(RLS.CGNR, sp, spec, foldingterms(sp, spec))

function init(sp::Subproblem, spec::KaczmarzSpec; ctx::Context)
  t = sp.term
  # Kaczmarz works on the rows of A and the entries of b
  (t.A === nothing || t.b === nothing) &&
    throw(ArgumentError("KaczmarzSpec needs the forward operator A and the data b: it works on the rows of A"))
  reg = foldingterms(sp, spec; perentry=true)
  RegLSState(RLS.Kaczmarz(t.A; regoption(reg)..., options(spec)...), t, spec)
end

init(sp::Subproblem, spec::DirectSolverSpec; ctx::Context) = factorized(RLS.DirectSolver, sp, spec)
init(sp::Subproblem, spec::PseudoInverseSpec; ctx::Context) = factorized(RLS.PseudoInverse, sp, spec)
function factorized(solver, sp, spec)
  t, name = sp.term, nameof(typeof(spec))
  # the solver factorizes A'A or decomposes A
  t.A isa AbstractMatrix && t.b !== nothing ||
    throw(ArgumentError("$name needs A as a matrix and the data b, got A of type $(typeof(t.A))"))
  reg = foldingterms(sp, spec)
  # it needs an L2 term among its terms: weight zero when the problem has none
  isempty(reg) || any(r -> RLS.sinktype(r) <: RLS.L2Regularization, reg) || pushfirst!(reg, RLS.L2Regularization(0.0))
  RegLSState(solver(t.A; regoption(reg)..., options(spec)...), t, spec)
end

init(sp::Subproblem, spec::FISTASpec; ctx::Context) = proxgradient(RLS.FISTA, sp, spec)
init(sp::Subproblem, spec::OptISTASpec; ctx::Context) = proxgradient(RLS.OptISTA, sp, spec)
init(sp::Subproblem, spec::POGMSpec; ctx::Context) = proxgradient(RLS.POGM, sp, spec)
function proxgradient(solver, sp, spec)
  reg = allterms(sp)
  # the solver needs a term with a proximal map besides the projections: L1 with weight zero
  isempty(reg) || any(r -> role(r) != :projection, reg) || pushfirst!(reg, RLS.L1Regularization(0.0))
  normalstate(solver, sp, spec, reg)
end

init(sp::Subproblem, spec::ADMMSpec; ctx::Context) = splitting(RLS.ADMM, sp, spec)
init(sp::Subproblem, spec::SplitBregmanSpec; ctx::Context) = splitting(RLS.SplitBregman, sp, spec)
function splitting(solver, sp, spec)
  reg, regTrafo = splitterms(sp)
  normalstate(solver, sp, spec, isempty(reg) ? (;) : (; reg, regTrafo))
end

function init(sp::Subproblem, spec::OSSARTSpec; ctx::Context)
  t = sp.term
  # OSSART works on blocks of rows of A
  (t.A === nothing || t.b === nothing) &&
    throw(ArgumentError("OSSARTSpec needs the forward operator A and the data b: it works on blocks of rows of A"))
  blocks = t.A isa RLS.LinearOperatorCollection.RowBlockOp ? (; blocks=t.A) : (;)
  RegLSState(RLS.OSSART(t.A; blocks..., regoption(allterms(sp))..., options(spec)...), t, spec)
end

# A solver on the normal equations: from AHA and AHb when AHb is given, otherwise from A and b (and
# AHA if given). `reg` are its terms, or the keywords of its terms.
function normalstate(solver, sp, spec, reg)
  t = sp.term
  opts = (; (reg isa NamedTuple ? reg : regoption(reg))..., options(spec)...)
  if t.AHb !== nothing
    RegLSState(solver(nothing; AHA=t.AHA === nothing ? t.A' * t.A : t.AHA, opts...), t, spec)
  else
    RegLSState(solver(t.A; (t.AHA === nothing ? (;) : (; t.AHA))..., opts...), t, spec)
  end
end
# the terms as the keyword of a solver; without terms the solver's default
regoption(reg) = isempty(reg) ? (;) : (; reg=identity.(reg))
# the fields of the spec that are set, as keywords of the solver
options(s::RegLSSpec) = (; (n => getfield(s, n) for n in fieldnames(typeof(s)) if getfield(s, n) !== nothing)...)

# --- reinit! -----------------------------------------------------------------------------------

# the solvers reset themselves for new data in solve!, except for what restart! does
reinit!(s::RegLSState, sp::Subproblem, spec::RegLSSpec; ctx::Context) =
  RegLSState(restart!(s.solver), sp.term, spec)

restart!(solver) = solver
# Kaczmarz shuffles its row order in place: start again from the order of a new solver
restart!(solver::RLS.Kaczmarz) = (solver.shuffleRows && sort!(solver.rowIndexCycle); solver)

# --- solve! ------------------------------------------------------------------------------------

function solve!(s::RegLSState; callbacks=nothing)
  opts = (; (s.x0 === nothing ? (;) : (; s.x0))..., (callbacks === nothing ? (;) : (; callbacks))...)
  RLS.solve!(s.solver, s.data; opts...)
end
