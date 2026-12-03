# Grid GLODAP into one NetCDF file per cell.
#
#   julia --project=julia julia/scripts/grid.jl --product goship|glodap
#         [--lat MIN MAX] [--lon MIN MAX] [--glodap PATH] [--out DIR] [--overwrite]
#
# Existing cell files are skipped unless --overwrite is given, so an interrupted run can resume.
# Cells whose fit fails are listed in <out>/failed_cells_<window>.txt. Runs over disjoint --lat
# bands can go in parallel (see README).

using CSV
using DataFrames
using HeatUptakeGridding

function parse_args(args::Vector{String})
    opts = Dict{String,Any}(
        "product" => "goship",
        "glodap" => joinpath("data", "raw", "GLODAPv2.2023_Merged_Master_File.csv"),
        "expocodes" => joinpath("data", "goship_expocodes.csv"),
        "lat" => (first(LATITUDES), last(LATITUDES)),
        "lon" => (first(LONGITUDES), last(LONGITUDES)),
        "out" => nothing,
        "overwrite" => false,
    )
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--product", "--glodap", "--expocodes", "--out")
            opts[a[3:end]] = args[i+1]
            i += 2
        elseif a in ("--lat", "--lon")
            opts[a[3:end]] = (parse(Float64, args[i+1]), parse(Float64, args[i+2]))
            i += 3
        elseif a == "--overwrite"
            opts["overwrite"] = true
            i += 1
        else
            error("unknown argument $a")
        end
    end
    opts["product"] in ("goship", "glodap") || error("--product must be goship or glodap")
    opts["out"] === nothing && (opts["out"] = joinpath("output", "cells", opts["product"]))
    return opts
end

function main(args::Vector{String})
    opts = parse_args(args)
    expocodes = opts["product"] == "goship" ?
        Set(String.(CSV.read(opts["expocodes"], DataFrame)[:, 1])) : nothing
    @info "Reading GLODAP" opts["glodap"] opts["product"]
    obs = valid_observations(load_glodap(opts["glodap"]; expocodes=expocodes))

    (lat0, lat1), (lon0, lon1) = opts["lat"], opts["lon"]
    cells = [(lat, lon) for lat in LATITUDES for lon in LONGITUDES if lat0 <= lat <= lat1 && lon0 <= lon <= lon1]
    out = opts["out"]
    mkpath(out)
    failed = String[]
    written = 0
    for (n, (lat, lon)) in enumerate(cells)
        path = joinpath(out, cell_filename(lat, lon))
        isfile(path) && !opts["overwrite"] && continue
        cell_obs = filter_cell(obs, lat, lon)
        nrow(cell_obs) == 0 && continue
        try
            write_cell(path, grid_cell(cell_obs, lat, lon))
            written += 1
        catch err
            isfile(path) && rm(path)
            push!(failed, "$(lat) $(lon) $(sprint(showerror, err))")
        end
        n % 50 == 0 && @info "progress" n length(cells) written
    end
    # One failure log per lat/lon window, so parallel runs over different bands do not clash.
    log = joinpath(out, "failed_cells_lat$(lat0)_$(lat1)_lon$(lon0)_$(lon1).txt")
    open(log, "w") do io
        foreach(line -> println(io, line), failed)
    end
    @info "done" written failed = length(failed)
end

main(ARGS)
