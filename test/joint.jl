@testsnippet Background begin
  using Tomograms, RegularizedLeastSquares
  using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, JointDomain, OnPart, Penalty, L2, Positive,
                   CGNRSpec, KaczmarzSpec
  # a domain the modality defines: background coefficients, no grid
  struct BackgroundDomain{A<:NamedTuple} <: Tomograms.AbstractDomain
    axes::A
  end
  Tomograms.dims(d::BackgroundDomain) = keys(d.axes)
  Base.size(d::BackgroundDomain) = map(length, Tuple(d.axes))
  g = GridGeometry((4, 3, 2))
  N, K, L, M = 24, 3, 4, 40
  S, D = rand(M, N), rand(M, K)            # system matrix and background dictionary
  G = hcat(S, D)                           # the modality's operator: particles, then background
  u = rand(M, L)
  particles = ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), frame=1:L))
  background = BackgroundDomain((coefficient=1:K, frame=1:L))
  xdom = JointDomain(particles=particles, background=background)
  ctx = Context(Vector{Float64})
  perframe = Blocks(:frame, L) do f, ctx
    DataTerm(A=G, b=u[:, f])
  end
end

@testitem "JointDomain: construction and checks" tags = [:joint] setup = [Background] begin
  @test sprint(show, xdom) == "JointDomain(particles: x, y, z, frame; background: coefficient, frame)"
  @test_throws ArgumentError JointDomain()
  @test_throws ArgumentError JointDomain(particles=particles, background=rand(3))
  @test LinearInverseProblem(xdom, perframe; ctx) isa LinearInverseProblem
  # the independent axis must be in every part
  nobg = JointDomain(particles=particles, background=BackgroundDomain((coefficient=1:K,)))
  @test_throws ArgumentError LinearInverseProblem(nobg, perframe; ctx)
  # sizes: the block's unknown is both parts
  @test_throws DimensionMismatch LinearInverseProblem(xdom, Blocks(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end; ctx)
  # OnPart
  @test_throws ArgumentError OnPart(:particles, OnPart(:background, Positive()))
  @test_throws ArgumentError LinearInverseProblem(xdom, perframe; constraints=[OnPart(:foreground, Positive())], ctx)
  @test_throws ArgumentError LinearInverseProblem(xdom, perframe; penalties=[OnPart(:particles, Positive())], ctx)
  @test_throws ArgumentError LinearInverseProblem(particles, Blocks(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end; constraints=[OnPart(:particles, Positive())], ctx)
end

@testitem "JointDomain: background estimation" tags = [:joint] setup = [Background] begin
  λ, β = 0.1, 2.0
  prob = LinearInverseProblem(xdom, perframe; ctx,
                              penalties=[OnPart(:particles, Penalty(L2(λ))), OnPart(:background, Penalty(L2(β)))],
                              constraints=[OnPart(:particles, Positive())])
  res = Tomograph.solve(prob, KaczmarzSpec(; iterations=20); ctx, eltype=Float64)
  @test keys(res) == (:particles, :background)
  @test res.particles isa Tomogram && Tomograms.domain(res.particles) == particles
  @test size(res.background) == (K, L)
  # what RegularizedLeastSquares gives with a weight per value and a masked constraint
  w = vcat(fill(λ, N), fill(β, K))
  mask = vcat(trues(N), falses(K))
  for f in 1:L
    x = solve!(Kaczmarz(G; reg=[L2Regularization(w), MaskedRegularization(PositiveRegularization(), mask)],
                        iterations=20), u[:, f])
    @test vec(parent(res.particles)[:, :, :, f]) ≈ x[1:N]
    @test res.background[:, f] ≈ x[N+1:end]
  end
  @test all(>=(0), parent(res.particles))
  # CGNR takes one weight only
  @test_throws ArgumentError Tomograph.solve(prob, CGNRSpec(); ctx, eltype=Float64)
  # with one weight for both parts, CGNR solves it
  same = LinearInverseProblem(xdom, perframe; penalties=[Penalty(L2(λ))], ctx)
  @test Tomograph.solve(same, CGNRSpec(); ctx, eltype=Float64) isa NamedTuple
end

@testitem "JointDomain: temporal regularization" tags = [:joint] setup = [Background] begin
  # no independent axis: particles at J keyframes, background at Γ background keyframes, coupled
  # by the modality's operator
  J, Γ = 3, 2
  keyframes = ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), keyframe=1:J))
  bg = BackgroundDomain((coefficient=1:K, bgframe=1:Γ))
  T = rand(M * L, N * J + K * Γ)
  y = rand(M * L)
  prob = LinearInverseProblem(JointDomain(particles=keyframes, background=bg), DataTerm(A=T, b=y); ctx,
                              penalties=[OnPart(:particles, Penalty(L2(0.1))), OnPart(:background, Penalty(L2(1.0)))],
                              constraints=[OnPart(:particles, Positive())])
  res = Tomograph.solve(prob, KaczmarzSpec(; iterations=10); ctx, eltype=Float64)
  w = vcat(fill(0.1, N * J), fill(1.0, K * Γ))
  mask = vcat(trues(N * J), falses(K * Γ))
  x = solve!(Kaczmarz(T; reg=[L2Regularization(w), MaskedRegularization(PositiveRegularization(), mask)],
                      iterations=10), y)
  @test vec(parent(res.particles)) ≈ x[1:N*J]
  @test vec(res.background) ≈ x[N*J+1:end]
  @test size(res.background) == (K, Γ)
end
