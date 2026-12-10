# Problems solved on a device: the functions of a Separable build their operators and data with the storage
# type of the context, and the result must equal the one computed on the CPU. On the CPU these run
# on Array; with test/gpu/run.jl also on the GPU (or JLArrays).

@testsnippet Devices begin
  using Tomograms, Random
  using Tomograph: Context, Separable, DataTerm, LinearInverseProblem, JointDomain, OnPart, Transformed, L1, L2,
                   PositiveProjection, CGNRSpec, FISTASpec, ADMMSpec, Serial, Threaded, storage

  # the vector types under test: Vector and, with test/gpu/run.jl, the device chosen by
  # TOMOGRAPH_TEST_DEVICE
  arrayTypes = Any[Array]
  let device = get(ENV, "TOMOGRAPH_TEST_DEVICE", "")
    if !isempty(device)
      pkg, name = Dict("jlarrays" => ("JLArrays", :JLArray), "cuda" => ("CUDA", :CuArray),
                       "rocm" => ("AMDGPU", :ROCArray), "metal" => ("Metal", :MtlArray))[device]
      push!(arrayTypes, getproperty(Base.require(Base.identify_package(pkg)), name))
    end
  end

  # three slices of 6 x 5 pixels, each measured by its own random operator
  Random.seed!(3)
  nx, ny, nz, m = 6, 5, 3, 40
  n = nx * ny
  ops = [randn(Float32, m, n) for z in 1:nz]
  truth = rand(Float32, nx, ny, nz)
  data = [ops[z] * vec(truth[:, :, z]) for z in 1:nz]
  perm, signs = randperm(n), rand((-1, 1), n)
  W = Float32[perm[i] == j ? signs[i] : 0 for i in 1:n, j in 1:n]   # an orthogonal transform
  xdomain = ImageDomain(GridGeometry((nx, ny, nz)); axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))

  # the problem with its operators and data on the device of the context; the transform is built
  # for the device as well
  function deviceproblem(arrayType; penalties=(), constraints=())
    subproblems = Separable(:z, nz) do z, ctx
      S = storage(ctx)
      DataTerm(A=arrayType(ops[z]), b=convert(S, data[z]))
    end
    LinearInverseProblem(xdomain, subproblems; penalties=map(p -> p(arrayType), penalties), constraints)
  end
  function reco(arrayType, spec; executor=Serial(), kwargs...)
    p = deviceproblem(arrayType; kwargs...)
    parent(Tomograph.solve(p, spec; ctx=Context(arrayType{Float32,1}), eltype=Float32, executor))
  end
  same(arrayType, spec; kwargs...) = isapprox(reco(arrayType, spec; kwargs...), reco(Array, spec; kwargs...);
                                              rtol=1e-4)
end

@testitem "device: CGNR with an L2 penalty" tags = [:gpu] setup = [Devices] begin
  for arrayType in arrayTypes
    @test same(arrayType, CGNRSpec(; iterations=10); penalties=(S -> L2(1.0f-2),))
  end
end

@testitem "device: FISTA with a transform and a constraint" tags = [:gpu] setup = [Devices] begin
  # a fixed step size: FISTA would estimate it with a random power iteration
  for arrayType in arrayTypes
    @test same(arrayType, FISTASpec(; iterations=20, rho=1.0f-3); penalties=(S -> Transformed(S(W), L1(1.0f-3)),),
               constraints=(PositiveProjection(),))
  end
end

@testitem "device: ADMM with a transform" tags = [:gpu] setup = [Devices] begin
  for arrayType in arrayTypes
    @test same(arrayType, ADMMSpec(; iterations=5); penalties=(S -> Transformed(S(W), L1(1.0f-3)),))
  end
end

@testitem "device: threaded subproblems" tags = [:gpu] setup = [Devices] begin
  for arrayType in arrayTypes
    @test isapprox(reco(arrayType, CGNRSpec(; iterations=10); executor=Threaded(dims=:z)),
                   reco(Array, CGNRSpec(; iterations=10)); rtol=1e-4)
  end
end

@testitem "device: a penalty on one part" tags = [:gpu] setup = [Devices] begin
  joint = JointDomain(a=ImageDomain(GridGeometry((nx, ny, nz)); axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3))),
                      b=ImageDomain(GridGeometry((2, 1, nz)); axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3))))
  extra = [randn(Float32, m, 2) for z in 1:nz]
  function jointreco(arrayType)
    subproblems = Separable(:z, nz) do z, ctx
      DataTerm(A=arrayType(hcat(ops[z], extra[z])), b=convert(storage(ctx), data[z]))
    end
    p = LinearInverseProblem(joint, subproblems; penalties=[OnPart(:b, L1(1.0f-2))])
    r = Tomograph.solve(p, FISTASpec(; iterations=10, rho=1.0f-3); ctx=Context(arrayType{Float32,1}), eltype=Float32)
    parent(r.a)
  end
  for arrayType in arrayTypes
    @test isapprox(jointreco(arrayType), jointreco(Array); rtol=1e-4)
  end
end
