@testsnippet Frames begin
  using Tomograms, RegularizedLeastSquares
  using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
  # an MPI-shaped problem: one system matrix for all frames, two contrasts side by side; the domain
  # is in the operator's order (voxels, then contrast)
  g = GridGeometry((4, 3, 2))
  S = rand(60, 48)
  L = 5
  u = rand(60, L)
  xdom = ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), contrast=CategoricalAxis(["A", "B"]),
                              frame=1:L))
  ctx = Context(Vector{Float64})
end

@testitem "Blocks: construction" tags = [:blocks] setup = [Frames] begin
  shared = Blocks(:frame, DataTerm(A=S, b=u[:, 1]), L)
  built = Blocks(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end
  indexed = Blocks(:frame, [DataTerm(A=S, b=u[:, f]) for f in 1:L])
  for b in (shared, built, indexed)
    @test Tomograph.independentaxes(b, ctx) == (frame=L,)
  end
  nested = Blocks(:z => :slice, 2) do z, ctx
    Blocks(:repetition, 3) do r, ctx
      DataTerm(A=S, b=u[:, 1])
    end
  end
  @test Tomograph.independentaxes(nested, ctx) == (z=2, repetition=3)
  @test sprint(show, nested) == "Blocks(:z => :slice, 2, built)"
  @test_throws ArgumentError Blocks(:frame, [DataTerm(A=S, b=u[:, 1])], 2)
  @test_throws ArgumentError Blocks(:frame, DataTerm(A=S, b=u[:, 1]), 0)
  @test_throws ArgumentError DataTerm(b=u[:, 1])
  @test_throws ArgumentError DataTerm(A=S)
  @test_throws ArgumentError DataTerm(AHA=S' * S, b=u[:, 1])
end

@testitem "Problem: checks against the domain" tags = [:blocks] setup = [Frames] begin
  blocks(A, n) = Blocks(:frame, n) do f, ctx
    DataTerm(A=A, b=u[:, 1])
  end
  @test LinearInverseProblem(xdom, blocks(S, L); ctx) isa LinearInverseProblem
  @test_throws DimensionMismatch LinearInverseProblem(xdom, blocks(S[:, 1:24], L); ctx)
  @test_throws DimensionMismatch LinearInverseProblem(xdom, blocks(S, L - 1); ctx)
  @test_throws ArgumentError LinearInverseProblem(xdom, Blocks(:time, DataTerm(A=S, b=u[:, 1]), L); ctx)
end

@testitem "Solve: block by block" tags = [:blocks] setup = [Frames] begin
  blocks = Blocks(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end
  prob = LinearInverseProblem(xdom, blocks; penalties=[Penalty(L2(1e-3))], ctx)
  img = Tomograph.solve(prob, CGNRSpec(; iterations=50); ctx, eltype=Float64)
  @test img isa Tomogram && Tomograms.domain(img) == xdom
  for f in 1:L
    x = solve!(CGNR(S; reg=L2Regularization(1e-3), iterations=50), u[:, f])
    @test vec(parent(img)[:, :, :, :, f]) ≈ x
  end
  # from the normal equations alone
  normal = Blocks(:frame, L) do f, ctx
    DataTerm(AHA=S' * S, AHb=S' * u[:, f])
  end
  img2 = Tomograph.solve(LinearInverseProblem(xdom, normal; penalties=[Penalty(L2(1e-3))], ctx),
                         CGNRSpec(; iterations=50); ctx, eltype=Float64)
  @test parent(img2) ≈ parent(img)
  # the presented order is a permutation of the result
  @test Tomograms.dims(permutedims(img, (4, 1, 2, 3, 5))) == (:contrast, :x, :y, :z, :frame)
end
