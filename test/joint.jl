@testsnippet Background begin
  using Tomograms, RegularizedLeastSquares
  using Tomograph: Context, Separable, DataTerm, TomographicProblem, JointDomain, OnPart, L2, PositiveProjection,
                   RealProjection, CGNRSpec, KaczmarzSpec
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
  perframe = Separable(:frame, L) do f, ctx
    DataTerm(A=G, b=u[:, f])
  end
end

@testitem "JointDomain: construction and checks" tags = [:joint] setup = [Background] begin
  @test sprint(show, xdom) == "JointDomain(particles: x, y, z, frame; background: coefficient, frame)"
  @test_throws ArgumentError JointDomain()
  @test_throws ArgumentError JointDomain(particles=particles, background=rand(3))
  @test TomographicProblem(xdom, perframe; storage=Vector{Float64}) isa TomographicProblem
  # built data give the storage of both parts
  builtframes = Separable(:frame, [DataTerm(A=Float32.(G), b=Float32.(u[:, f])) for f in 1:L])
  res = Tomograph.solve(TomographicProblem(xdom, builtframes), KaczmarzSpec(; iterations=2))
  @test eltype(res.particles) == Float32 && eltype(res.background) == Float32
  # also with different L2 weights per part, which scale the solution
  perpart(prob, T) = Tomograph.solve(TomographicProblem(xdom, prob; penalties=[OnPart(:particles, L2(T(0.1))), OnPart(:background, L2(T(1)))]),
                                     KaczmarzSpec(; iterations=5))
  single, double = perpart(builtframes, Float32), perpart(Separable(:frame, [DataTerm(A=G, b=u[:, f]) for f in 1:L]), Float64)
  @test eltype(single.particles) == Float32 && eltype(single.background) == Float32
  @test isapprox(single.particles, double.particles; rtol=1e-4) && isapprox(single.background, double.background; rtol=1e-4)
  # the separable dimension must be in every part
  nobg = JointDomain(particles=particles, background=BackgroundDomain((coefficient=1:K,)))
  @test_throws ArgumentError TomographicProblem(nobg, perframe; storage=Vector{Float64})
  # sizes: the subproblem's unknown is both parts; checked when the subproblem is built
  onlyS = TomographicProblem(xdom, Separable(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end; storage=Vector{Float64})
  @test_throws DimensionMismatch Tomograph.solve(onlyS, KaczmarzSpec())
  @test_throws DimensionMismatch TomographicProblem(xdom, Separable(:frame, DataTerm(A=S, b=u[:, 1]), L))
  # OnPart
  @test_throws ArgumentError OnPart(:particles, OnPart(:background, PositiveProjection()))
  @test_throws ArgumentError TomographicProblem(xdom, perframe; storage=Vector{Float64},
                                                 constraints=[OnPart(:foreground, PositiveProjection())])
  @test_throws ArgumentError TomographicProblem(xdom, perframe; storage=Vector{Float64},
                                                 penalties=[OnPart(:particles, PositiveProjection())])
  @test_throws ArgumentError TomographicProblem(particles, Separable(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end; storage=Vector{Float64}, constraints=[OnPart(:particles, PositiveProjection())])
end

@testitem "JointDomain: background estimation" tags = [:joint] setup = [Background] begin
  λ, β = 0.1, 2.0
  prob = TomographicProblem(xdom, perframe; storage=Vector{Float64},
                              penalties=[OnPart(:particles, L2(λ)), OnPart(:background, L2(β))],
                              constraints=[OnPart(:particles, PositiveProjection())])
  res = Tomograph.solve(prob, KaczmarzSpec(; iterations=20))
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
  @test_throws ArgumentError Tomograph.solve(prob, CGNRSpec())
  # with one weight for both parts, CGNR solves it
  same = TomographicProblem(xdom, perframe; storage=Vector{Float64}, penalties=[L2(λ)])
  @test Tomograph.solve(same, CGNRSpec()) isa NamedTuple
end

@testitem "JointDomain: temporal regularization" tags = [:joint] setup = [Background] begin
  # no separable dimension: particles at J keyframes, background at Γ background keyframes, coupled
  # by the modality's operator
  J, Γ = 3, 2
  keyframes = ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), keyframe=1:J))
  bg = BackgroundDomain((coefficient=1:K, bgframe=1:Γ))
  T = rand(M * L, N * J + K * Γ)
  y = rand(M * L)
  prob = TomographicProblem(JointDomain(particles=keyframes, background=bg), DataTerm(A=T, b=y);
                              penalties=[OnPart(:particles, L2(0.1)), OnPart(:background, L2(1.0))],
                              constraints=[OnPart(:particles, PositiveProjection())])
  res = Tomograph.solve(prob, KaczmarzSpec(; iterations=10))
  w = vcat(fill(0.1, N * J), fill(1.0, K * Γ))
  mask = vcat(trues(N * J), falses(K * Γ))
  x = solve!(Kaczmarz(T; reg=[L2Regularization(w), MaskedRegularization(PositiveRegularization(), mask)],
                      iterations=10), y)
  @test vec(parent(res.particles)) ≈ x[1:N*J]
  @test vec(res.background) ≈ x[N*J+1:end]
  @test size(res.background) == (K, Γ)
end

@testitem "Terms of the backend" tags = [:joint] setup = [Background] begin
  # a backend term passes through, also restricted to a part; RealProjection
  λ = 0.1
  prob = TomographicProblem(xdom, perframe; storage=Vector{Float64}, penalties=[L2(λ)],
                              constraints=[OnPart(:particles, PositiveRegularization()), RealProjection()])
  res = Tomograph.solve(prob, KaczmarzSpec(; iterations=20))
  mask = vcat(trues(N), falses(K))
  x = solve!(Kaczmarz(G; reg=[L2Regularization(λ), MaskedRegularization(PositiveRegularization(), mask),
                              RealRegularization()], iterations=20), u[:, 1])
  @test vec(parent(res.particles)[:, :, :, 1]) ≈ x[1:N]
  @test_throws ArgumentError TomographicProblem(xdom, perframe; storage=Vector{Float64}, penalties=[rand(3)])
  # the normalization of the spec is passed on
  spec = KaczmarzSpec(; iterations=20, normalizeReg=SystemMatrixBasedNormalization())
  res2 = Tomograph.solve(TomographicProblem(xdom, perframe; storage=Vector{Float64}, penalties=[L2(λ)]), spec)
  y = solve!(Kaczmarz(G; reg=[L2Regularization(λ)], normalizeReg=SystemMatrixBasedNormalization(), iterations=20), u[:, 1])
  @test vec(parent(res2.particles)[:, :, :, 1]) ≈ y[1:N]
end
