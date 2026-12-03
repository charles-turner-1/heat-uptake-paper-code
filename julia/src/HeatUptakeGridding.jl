"""
    HeatUptakeGridding

Grid GLODAP bottle data into vertical profiles, one NetCDF file per horizontal grid cell.

For each cell, every repeat occupation (one cruise, identified by its expocode) is fitted onto a
common 10 m depth grid with DIVAnd, in two steps: a pooled mean profile from all occupations, then
each occupation's departure from that mean. The fit is repeated for six values of the DIVAnd
noise-to-signal parameter `epsilon_0` ("profile smoothing" in the paper). Grid levels below the
deepest observation in the cell are masked, so nothing is extrapolated below the sea floor.

Ported from `global_heat_cathy_style/src/grid_all_data_no_processing_2.5deg_only_goship.jl`
without changes to the method.
"""
module HeatUptakeGridding

using CSV
using DataFrames
using DIVAnd
using NCDatasets
using Random
using Statistics

export EPSILON_0, DEPTH_GRID, CELL_STEP, LATITUDES, LONGITUDES
export load_glodap, valid_observations, filter_cell, grid_cell, write_cell, cell_filename
export search_distance, grid_variable, GriddedCell

"Values of the DIVAnd noise-to-signal parameter (profile smoothing) used in the paper."
const EPSILON_0 = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]

"Common vertical grid: 0-6000 m at 10 m spacing (pressure in dbar is used as depth)."
const DEPTH_GRID = collect(0.0:10.0:6000.0)

"Horizontal grid spacing in degrees."
const CELL_STEP = 2.5

"Cell centres. Longitude includes both -180 and 180, as in the published product."
const LATITUDES = collect(-75.0:CELL_STEP:80.0)
const LONGITUDES = collect(-180.0:CELL_STEP:180.0)

"First year of data used."
const FIRST_YEAR = 1990

"GLODAP missing-value flag."
const MISSING_VALUE = -9999.0

const GLODAP_COLUMNS = [
    :G2expocode, :G2latitude, :G2longitude, :G2year, :G2month, :G2day,
    :G2pressure, :G2theta, :G2salinity, :G2tco2,
]

"""
    load_glodap(path; expocodes=nothing) -> DataFrame

Read the columns of the GLODAP merged master file used here. If `expocodes` is given, keep only
those cruises (the GO-SHIP subset).
"""
function load_glodap(path::AbstractString; expocodes::Union{Nothing,AbstractSet{<:AbstractString}}=nothing)::DataFrame
    df = CSV.read(path, DataFrame; select=GLODAP_COLUMNS)
    df.G2expocode = String.(df.G2expocode)
    if expocodes !== nothing
        df = filter(row -> row.G2expocode in expocodes, df)
    end
    return df
end

"""
    valid_observations(df) -> DataFrame

Keep rows with valid potential temperature, salinity and DIC, from `FIRST_YEAR` onwards.
"""
function valid_observations(df::DataFrame)::DataFrame
    return filter(
        row -> row.G2tco2 != MISSING_VALUE && row.G2theta != MISSING_VALUE &&
               row.G2salinity != MISSING_VALUE && row.G2year >= FIRST_YEAR,
        df,
    )
end

"""
    filter_cell(df, lat, lon; step=CELL_STEP) -> DataFrame

Observations inside the cell centred on (`lat`, `lon`). Bounds are inclusive, so an observation
exactly on a cell edge belongs to both neighbouring cells (as in the published product).
"""
function filter_cell(df::DataFrame, lat::Real, lon::Real; step::Real=CELL_STEP)::DataFrame
    half = step / 2
    return filter(
        row -> lon - half <= row.G2longitude <= lon + half && lat - half <= row.G2latitude <= lat + half,
        df,
    )
end

"Search distance (m) used when fitting the vertical correlation length at depth `z`."
search_distance(z::Real)::Float64 = z > 2000 ? 750.0 : (z > 750 ? 300.0 : 100.0)

"""
    fit_correlation_length(values, lat, lon, depth) -> Vector{Float64}

Vertical correlation length on `DEPTH_GRID`, fitted with `DIVAnd.fitvertlen` and limited to
10-500 m. The random number generator is seeded so the fit is reproducible.
"""
function fit_correlation_length(values::Vector{Float64}, lat::Vector{Float64}, lon::Vector{Float64},
                                depth::Vector{Float64})::Vector{Float64}
    Random.seed!(0)
    anomaly = values .- mean(values)
    lenz, _ = DIVAnd.fitvertlen(
        (lon, lat, depth), anomaly, DEPTH_GRID;
        searchz=search_distance, limitfun=(z, len) -> max(min(len, 500), 10),
    )
    return lenz
end

"""
    grid_variable(values, depth, expocodes, lenz, epsilon_0) -> (profiles, pooled)

Fit one variable for one value of `epsilon_0`. Returns a profile per occupation (keyed by
expocode) and the pooled mean profile. Levels below the deepest observation are `NaN`.
"""
function grid_variable(values::Vector{Float64}, depth::Vector{Float64}, expocodes::Vector{String},
                       lenz::Vector{Float64}, epsilon_0::Float64)::Tuple{Dict{String,Vector{Float64}},Vector{Float64}}
    mean_value = mean(values)
    anomaly = values .- mean_value
    mask = DEPTH_GRID .<= maximum(depth)
    pmn = (ones(size(mask)),)

    pooled_anomaly, s = DIVAndrun(mask, pmn, (DEPTH_GRID,), (depth,), anomaly, (lenz,), epsilon_0)
    residuals = DIVAnd_residual(s, pooled_anomaly)

    profiles = Dict{String,Vector{Float64}}()
    for code in unique(expocodes)
        idx = expocodes .== code
        occupation_anomaly, _ = DIVAndrun(mask, pmn, (DEPTH_GRID,), (depth[idx],), residuals[idx], (lenz,), epsilon_0)
        profiles[code] = mean_value .+ pooled_anomaly .+ occupation_anomaly
    end
    return profiles, mean_value .+ pooled_anomaly
end

"Gridded profiles for one cell (all arrays are depth × occupation × epsilon_0 or depth × epsilon_0)."
struct GriddedCell
    lat::Float64
    lon::Float64
    expocodes::Vector{String}
    profiles::Dict{Symbol,Array{Float64,3}}
    means::Dict{Symbol,Matrix{Float64}}
    lenz::Dict{Symbol,Vector{Float64}}
end

const VARIABLES = (TMP=:G2theta, SAL=:G2salinity, DIC=:G2tco2)

"""
    grid_cell(obs, lat, lon) -> GriddedCell

Grid temperature, salinity and DIC for one cell's valid observations.
"""
function grid_cell(obs::DataFrame, lat::Real, lon::Real)::GriddedCell
    depth = Float64.(obs.G2pressure)
    expocodes = String.(obs.G2expocode)
    codes = sort(unique(expocodes))
    nz, np, ne = length(DEPTH_GRID), length(codes), length(EPSILON_0)

    profiles = Dict{Symbol,Array{Float64,3}}()
    means = Dict{Symbol,Matrix{Float64}}()
    lenz = Dict{Symbol,Vector{Float64}}()
    for (name, column) in pairs(VARIABLES)
        values = Float64.(obs[!, column])
        lenz[name] = fit_correlation_length(values, Float64.(obs.G2latitude), Float64.(obs.G2longitude), depth)
        prof = fill(NaN, nz, np, ne)
        mn = fill(NaN, nz, ne)
        for (k, eps) in enumerate(EPSILON_0)
            by_code, pooled = grid_variable(values, depth, expocodes, lenz[name], eps)
            for (i, code) in enumerate(codes)
                prof[:, i, k] = by_code[code]
            end
            mn[:, k] = pooled
        end
        profiles[name] = prof
        means[name] = mn
    end
    return GriddedCell(Float64(lat), Float64(lon), codes, profiles, means, lenz)
end

"File name for a cell, as in the published product (e.g. `lat-10.0_lon-102.5.nc`)."
cell_filename(lat::Real, lon::Real)::String = "lat$(Float64(lat))_lon$(Float64(lon)).nc"

"""
    write_cell(path, cell)

Write a gridded cell to NetCDF, in the layout read by the Python trend code.
"""
function write_cell(path::AbstractString, cell::GriddedCell)::Nothing
    isdir(dirname(path)) || mkpath(dirname(path))
    half = CELL_STEP / 2
    NCDataset(path, "c") do ds
        defDim(ds, "latitude", 1)
        defDim(ds, "longitude", 1)
        defDim(ds, "depth", length(DEPTH_GRID))
        defDim(ds, "profile", length(cell.expocodes))
        defDim(ds, "epsilon_0", length(EPSILON_0))
        defDim(ds, "nv", 2)
        lat = defVar(ds, "latitude", Float32, ("latitude",); attrib=["bounds" => "lat_bounds", "units" => "degrees_north"])
        lon = defVar(ds, "longitude", Float32, ("longitude",); attrib=["bounds" => "lon_bounds", "units" => "degrees_east"])
        lat[:] = cell.lat
        lon[:] = cell.lon
        defVar(ds, "lat_bounds", Float32.([cell.lat - half cell.lat + half]), ("latitude", "nv"))
        defVar(ds, "lon_bounds", Float32.([cell.lon - half cell.lon + half]), ("longitude", "nv"))
        defVar(ds, "depth", Float32.(DEPTH_GRID), ("depth",); attrib=["units" => "m"])
        defVar(ds, "expocode", cell.expocodes, ("profile",))
        defVar(ds, "epsilon_0", Float32.(EPSILON_0), ("epsilon_0",))
        for name in keys(VARIABLES)
            defVar(ds, String(name), Float32.(cell.profiles[name]), ("depth", "profile", "epsilon_0");
                   attrib=["coordinates" => "expocode epsilon_0"])
            defVar(ds, "$(name)_mean", Float32.(cell.means[name]), ("depth", "epsilon_0"))
            defVar(ds, "lenz_$(name)", Float32.(cell.lenz[name]), ("depth",))
        end
    end
    return nothing
end

end # module
