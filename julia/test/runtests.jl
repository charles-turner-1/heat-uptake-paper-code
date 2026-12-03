using DataFrames
using HeatUptakeGridding
using NCDatasets
using Test

"Synthetic cell: `n_cruises` occupations, each sampling a smooth profile at different depths."
function synthetic_cell(; n_cruises=3, max_depth=3000.0, lat=24.0, lon=-30.0)
    rows = NamedTuple[]
    for c in 1:n_cruises
        depths = collect(5.0 + 37c:97.0:max_depth)
        for z in depths
            push!(rows, (G2expocode="CRUISE$(c)", G2latitude=lat, G2longitude=lon, G2year=1990 + 5c,
                         G2month=6, G2day=1, G2pressure=z,
                         G2theta=20 * exp(-z / 800) + 2 + 0.01c,
                         G2salinity=35 + 0.5 * exp(-z / 1000),
                         G2tco2=2000 + 250 * (1 - exp(-z / 600)) + 0.5c))
        end
    end
    return DataFrame(rows)
end

@testset "HeatUptakeGridding" begin
    @testset "constants" begin
        @test first(DEPTH_GRID) == 0.0 && last(DEPTH_GRID) == 6000.0 && length(DEPTH_GRID) == 601
        @test EPSILON_0 == [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
        @test length(LATITUDES) == 63 && length(LONGITUDES) == 145
        @test search_distance(100) == 100 && search_distance(1000) == 300 && search_distance(3000) == 750
    end

    @testset "valid_observations" begin
        df = synthetic_cell()
        df[1, :G2tco2] = -9999
        df[2, :G2year] = 1989
        @test nrow(valid_observations(df)) == nrow(df) - 2
    end

    @testset "filter_cell bounds are inclusive" begin
        df = DataFrame(G2latitude=[23.75, 22.5, 25.25, 24.0], G2longitude=[-30.0, -30.0, -30.0, -31.25])
        @test nrow(filter_cell(df, 24.0, -30.0)) == 3   # 22.5 is outside 24 ± 1.25
    end

    @testset "grid_cell" begin
        obs = synthetic_cell(max_depth=3000.0)
        cell = grid_cell(obs, 24.0, -30.0)
        @test cell.expocodes == ["CRUISE1", "CRUISE2", "CRUISE3"]
        @test size(cell.profiles[:TMP]) == (601, 3, 6)
        deepest = maximum(obs.G2pressure)
        below = DEPTH_GRID .> deepest
        # Bottom mask: nothing below the deepest observation.
        @test all(isnan, cell.profiles[:TMP][below, :, :])
        @test all(isnan, cell.means[:DIC][below, :])
        # Above it, profiles are finite and close to the synthetic truth near the surface.
        above = .!below
        @test all(isfinite, cell.profiles[:SAL][above, :, :])
        # DIVAnd smooths (and pmn = 1 makes the smoothing scale grid-index based, as in the
        # published method), so only require the fit to track the profile.
        @test isapprox(cell.means[:TMP][findfirst(==(500.0), DEPTH_GRID), 1], 20 * exp(-500 / 800) + 2.02; atol=1.0)
        @test issorted(cell.means[:TMP][1:findfirst(==(2500.0), DEPTH_GRID), 1]; rev=true)
        # Correlation lengths are limited to 10-500 m.
        @test all(10 .<= cell.lenz[:TMP] .<= 500)
    end

    @testset "write_cell round trip" begin
        obs = synthetic_cell()
        cell = grid_cell(obs, 24.0, -30.0)
        path = joinpath(mktempdir(), cell_filename(24.0, -30.0))
        @test basename(path) == "lat24.0_lon-30.0.nc"
        write_cell(path, cell)
        NCDataset(path) do ds
            @test ds["expocode"][:] == cell.expocodes
            @test size(ds["TMP"]) == (601, 3, 6)
            @test ds["latitude"][1] == 24.0f0
        end
    end
end
