@testsnippet Slices begin
  using Tomograms
  using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, L2, CGNRSpec, @blocks, @problem,
                   @storage, @context, independentaxes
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

@testitem "@blocks: expansion" tags = [:macros] setup = [Slices] begin
  built = Ref(0)
  b = @blocks begin
    @independent z in 1:2
    built[] += 1
    Az = A(z)
    @independent repetition in 1:3
    DataTerm(A=Az, b=data[:, z, repetition])
  end
  @test b isa Blocks && independentaxes(b, ctx) == (z=2, repetition=3)
  built[] = 0
  prob = LinearInverseProblem(xdom, b)
  @test built[] == 0                       # building the problem calls no block function
  img = Tomograph.solve(prob, CGNRSpec(); ctx, eltype=Float64)
  @test built[] == 2                       # once per slice, not per (slice, repetition)
  # the name in the data
  b2 = @blocks begin
    @independent z in 1:2 => :slice
    DataTerm(A=A(z), b=data[:, z, 1])
  end
  @test sprint(show, b2) == "Blocks: z (2, slice in the data)"
  # no axis: the data term itself
  @test (@blocks DataTerm(A=A(1), b=data[:, 1, 1])) isa DataTerm
end

@testitem "@blocks: context" tags = [:macros] setup = [Slices] begin
  # a helper function that receives the hidden context
  operator(z, @context) = (@storage) === Vector{Float64} ? A(z) : error("wrong storage")
  b = @blocks begin
    @independent z in 1:2
    S = @storage
    @independent repetition in 1:3
    DataTerm(A=operator(z, @context), b=S(data[:, z, repetition]))
  end
  @test Tomograph.solve(LinearInverseProblem(xdom, b), CGNRSpec(); ctx, eltype=Float64) isa Tomogram
  @test expanderror(:(@blocks begin
    S = @storage
    @independent z in 1:2
    DataTerm(A=A(z), b=data[:, z, 1])
  end)) isa ArgumentError
end

@testitem "@blocks: function form and @problem" tags = [:macros] setup = [Slices] begin
  @blocks function sliceblocks(data)
    @independent z in 1:size(data, 2)
    Az = A(z)
    @independent repetition in 1:size(data, 3)
    DataTerm(A=Az, b=data[:, z, repetition])
  end
  @test independentaxes(sliceblocks(data), ctx) == (z=2, repetition=3)
  prob = @problem xdom penalties = [L2(1e-3)] begin
    @independent z in 1:2
    Az = A(z)
    @independent repetition in 1:3
    DataTerm(A=Az, b=data[:, z, repetition])
  end
  @test prob isa LinearInverseProblem && length(prob.penalties) == 1
end

@testitem "@blocks: errors" tags = [:macros] setup = [Slices] begin
  @test expanderror(:(@blocks begin
    @independent z
    DataTerm(A=A(1), b=data[:, 1, 1])
  end)) isa ArgumentError
  @test expanderror(:(@blocks begin
    if true
      @independent z in 1:2
    end
    DataTerm(A=A(1), b=data[:, 1, 1])
  end)) isa ArgumentError
  @test expanderror(:(Tomograph.@independent z in 1:2)) isa ArgumentError
  # without @independent there is no block whose context @storage could use
  err = expanderror(:(@blocks begin
    DataTerm(A=A(1), b=convert(@storage, data[:, 1, 1]))
  end))
  @test err isa ArgumentError && occursin("after the first @independent", err.msg)
  # block indices start at 1
  @test_throws ArgumentError @blocks begin
    @independent z in 0:1
    DataTerm(A=A(1), b=data[:, 1, 1])
  end
end
