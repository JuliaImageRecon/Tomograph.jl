@testsnippet Slices begin
  using Tomograms
  using Tomograph: Context, Separable, DataTerm, TomographicProblem, L2, CGNRSpec, @separable, @problem,
                   @storage, @context, separabledims
  g = GridGeometry((4, 3, 2))
  xdom = ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), repetition=1:3))
  ctx = Context(Vector{Float64})
  A(z) = rand(30, 12) .+ z                 # one operator per slice
  data = rand(30, 2, 3)                    # (sample, slice, repetition)
  # the error of expanding a macro call
  expanderror(ex) = try
    macroexpand(@__MODULE__, ex)
    nothing
  catch e
    e isa LoadError ? e.error : e
  end
end

@testitem "@separable: expansion" tags = [:macros] setup = [Slices] begin
  calls = Ref(0)
  b = @separable begin
    @separate z in 1:2
    calls[] += 1
    Az = A(z)
    @separate repetition in 1:3
    DataTerm(A=Az, b=data[:, z, repetition])
  end
  @test b isa Separable && separabledims(b, ctx) == (z=2, repetition=3)
  calls[] = 0
  prob = TomographicProblem(xdom, b; storage=Vector{Float64})
  @test calls[] == 0                       # building the problem calls none of its functions
  img = Tomograph.solve(prob, CGNRSpec())
  @test calls[] == 2                       # once per slice, not per (slice, repetition)
  # the name in the data
  b2 = @separable begin
    @separate z in 1:2 => :slice
    DataTerm(A=A(z), b=data[:, z, 1])
  end
  @test sprint(show, b2) == "Separable: z (2, slice in the data)"
  # no dimension: the data term itself
  @test (@separable DataTerm(A=A(1), b=data[:, 1, 1])) isa DataTerm
end

@testitem "@separable: context" tags = [:macros] setup = [Slices] begin
  # a helper function that receives the hidden context
  operator(z, @context) = (@storage) === Vector{Float64} ? A(z) : error("wrong storage")
  b = @separable begin
    @separate z in 1:2
    S = @storage
    @separate repetition in 1:3
    DataTerm(A=operator(z, @context), b=S(data[:, z, repetition]))
  end
  @test Tomograph.solve(TomographicProblem(xdom, b; storage=Vector{Float64}), CGNRSpec()) isa Tomogram
  @test expanderror(:(@separable begin
    S = @storage
    @separate z in 1:2
    DataTerm(A=A(z), b=data[:, z, 1])
  end)) isa ArgumentError
end

@testitem "@separable: function form and @problem" tags = [:macros] setup = [Slices] begin
  @separable function sliceblocks(data)
    @separate z in 1:size(data, 2)
    Az = A(z)
    @separate repetition in 1:size(data, 3)
    DataTerm(A=Az, b=data[:, z, repetition])
  end
  @test separabledims(sliceblocks(data), ctx) == (z=2, repetition=3)
  prob = @problem xdom storage = Vector{Float64} penalties = [L2(1e-3)] begin
    @separate z in 1:2
    Az = A(z)
    @separate repetition in 1:3
    DataTerm(A=Az, b=data[:, z, repetition])
  end
  @test prob isa TomographicProblem && length(prob.penalties) == 1
end

@testitem "@separable: errors" tags = [:macros] setup = [Slices] begin
  @test expanderror(:(@separable begin
    @separate z
    DataTerm(A=A(1), b=data[:, 1, 1])
  end)) isa ArgumentError
  @test expanderror(:(@separable begin
    if true
      @separate z in 1:2
    end
    DataTerm(A=A(1), b=data[:, 1, 1])
  end)) isa ArgumentError
  @test expanderror(:(Tomograph.@separate z in 1:2)) isa ArgumentError
  # without @separate there is no subproblem whose context @storage could use
  err = expanderror(:(@separable begin
    DataTerm(A=A(1), b=convert(@storage, data[:, 1, 1]))
  end))
  @test err isa ArgumentError && occursin("after the first @separate", err.msg)
  # subproblem indices start at 1
  @test_throws ArgumentError @separable begin
    @separate z in 0:1
    DataTerm(A=A(1), b=data[:, 1, 1])
  end
end
