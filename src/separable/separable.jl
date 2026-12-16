# Separable: a problem that separates along a dimension into subproblems that do not affect each
# other. The content of a subproblem is a data term (for linear problems), or Separable along the next
# dimension.

# --- The subproblems along one dimension --------------------------------------------------------

abstract type AbstractSubproblems end

# the same content for every subproblem
struct FilledSubproblems{C} <: AbstractSubproblems
  content::C
  n::Int
end

# one content per subproblem, given
struct StoredSubproblems{V<:AbstractVector} <: AbstractSubproblems
  contents::V
end

# one content per subproblem, generated on demand by f(k, ctx)
struct GeneratedSubproblems{F} <: AbstractSubproblems
  f::F
  n::Int
end

content(s::FilledSubproblems, k::Integer, ctx::Context) = s.content
content(s::StoredSubproblems, k::Integer, ctx::Context) = s.contents[k]
content(s::GeneratedSubproblems, k::Integer, ctx::Context) = s.f(k, ctx)

nsubproblems(s::Union{FilledSubproblems,GeneratedSubproblems}) = s.n
nsubproblems(s::StoredSubproblems) = length(s.contents)

checkcount(n::Integer) = n >= 1 ? Int(n) : throw(ArgumentError("the number of subproblems must be positive, got $n"))
tosubproblems(f::Function, n::Integer) = GeneratedSubproblems(f, checkcount(n))
tosubproblems(contents::AbstractVector, n::Integer) =
  n == length(contents) ? StoredSubproblems(contents) :
  throw(ArgumentError("$(length(contents)) subproblems for a dimension of length $n"))
tosubproblems(content, n::Integer) = FilledSubproblems(content, checkcount(n))

"""
    Separable(dim, n) do k, ctx ... end
    Separable(dim => dataname, n) do k, ctx ... end
    Separable(dim, content, n)
    Separable(dim, contents::AbstractVector)
    Separable(...; reuse=true)

A problem that separates along the dimension `dim` of the unknown into `n` subproblems that do not
affect each other. The function gives the content of subproblem `k`, built for the context `ctx`: a
[`DataTerm`](@ref), or `Separable` along the next dimension. What the function computes before an
inner `Separable` is shared by all subproblems of that inner dimension. A content that is the same
for every subproblem is given directly; a vector gives one per subproblem. `dataname` is the name of
the dimension in the data (`:z => :slice`), only shown when printing.

Subproblems solved one after another share one solver, with its work arrays and what it computed from the
operator, if their operators (`A`, `AHA`), `basis`, penalties and constraints are identical (`===`); only
their data and initial guess may differ. `===` does not compare the values of an array: give `reuse=false` if an
operator or a penalty is changed in place between the subproblems of `dim`, otherwise the solver keeps what it
computed from the old values, and the result is wrong without an error. With `reuse=false` the solver is dropped
after each subproblem of `dim`, which also frees its memory before the next operator is built.
"""
struct Separable{D,N,S<:AbstractSubproblems}
  subproblems::S
  reuse::Bool
end
Separable{D,N}(s::AbstractSubproblems; reuse::Bool=true) where {D,N} = Separable{D,N,typeof(s)}(s, reuse)

Separable(p::Pair{Symbol,Symbol}, content, n::Integer; reuse::Bool=true) =
  Separable{p.first,p.second}(tosubproblems(content, n); reuse)
Separable(dim::Symbol, content, n::Integer; reuse::Bool=true) = Separable(dim => dim, content, n; reuse)
Separable(p::Union{Symbol,Pair{Symbol,Symbol}}, contents::AbstractVector; reuse::Bool=true) =
  Separable(p, contents, length(contents); reuse)
Separable(f::Function, p::Union{Symbol,Pair{Symbol,Symbol}}, n::Integer; reuse::Bool=true) = Separable(p, f, n; reuse)

dimname(::Separable{D}) where {D} = D
dataname(::Separable{D,N}) where {D,N} = N
nsubproblems(s::Separable) = nsubproblems(s.subproblems)
content(s::Separable, k::Integer, ctx::Context) = content(s.subproblems, k, ctx)

# the dimensions (name, name in the data, number of subproblems) and the first data term known without
# calling a function: filled and stored subproblems are looked into, generated ones are not
knownlevels(t) = []
function knownlevels(s::Separable)
  inner = s.subproblems isa GeneratedSubproblems ? [] : knownlevels(firstcontent(s.subproblems))
  [(dimname(s), dataname(s), nsubproblems(s)); inner]
end
knowndims(s) = (; (d => n for (d, _, n) in knownlevels(s))...)
knownterm(t) = t
knownterm(s::Separable) = s.subproblems isa GeneratedSubproblems ? nothing : knownterm(firstcontent(s.subproblems))
firstcontent(s::FilledSubproblems) = s.content
firstcontent(s::StoredSubproblems) = first(s.contents)

"""
    separabledims(separable, ctx)

The dimensions a problem separates along as a `NamedTuple` from the name in the unknown to the
number of subproblems, from the outside in. A function is called once for the first subproblem.
Meant for inspecting a problem; [`solve`](@ref) does not call it.
"""
separabledims(t, ctx::Context) = NamedTuple()
separabledims(s::Separable, ctx::Context) =
  merge(NamedTuple{(dimname(s),)}((nsubproblems(s),)), separabledims(content(s, 1, ctx), ctx))

# the known dimensions from the outside in, such as "z (3, slice in the data) -> repetition (2)"
dimsline(s) = join(("$d ($n$(d == m ? "" : ", $m in the data"))" for (d, m, n) in knownlevels(s)), " → ")

Base.show(io::IO, s::Separable) = print(io, "Separable: ", dimsline(s))
