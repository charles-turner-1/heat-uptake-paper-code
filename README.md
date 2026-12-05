# heat-uptake-paper-code

Code for the paper *Excess heat and salinity from repeat hydrography* (Turner et al.).
The paper itself (LaTeX source, rendered PDF, review history) is in
**[charles-turner-1/heat-uptake-paper](https://github.com/charles-turner-1/heat-uptake-paper)**. It separates observed changes in temperature, salinity and dissolved
inorganic carbon (DIC) into **excess** parts (from perturbed air-sea fluxes) and **redistributed**
parts (from changes in circulation), using GO-SHIP repeat hydrography from GLODAPv2.2023.

Every figure, table and number in the paper is one [pixi](https://pixi.sh) task.

## Quick start

```bash
pixi run setup-julia     # installs Julia 1.11.7 via juliaup and the Julia dependencies
pixi run download        # GLODAPv2.2023 merged master file (~110 MB zip), checksum-verified
pixi run grid            # Julia/DIVAnd gridding into per-cell profiles   (slow: hours)
pixi run build-store     # decomposition + trends -> output/heat_uptake.zarr (minutes)
pixi run figures         # Figs. 1-7 -> output/figures/
pixi run numbers         # Table 1 and every quoted number -> output/numbers.md, output/table1.tex
pixi run compare         # excess vs total heating and published estimates -> output/compare.md
```

Single figures: `pixi run fig1`, `fig2` (Figs. 2-3), `fig4`, `fig5` (Figs. 5-6), `fig7`. Fig. 1
(the A05 theta-DIC curve and the decomposition schematic) reads the GLODAP CSV directly; the
others read the store. `figures/Fig01.eps` is the earlier, schematic-only Fig. 1.

Gridding is the expensive step. To try it on a few cells:

```bash
pixi run julia +1.11.7 --project=julia julia/scripts/grid.jl --product goship --lat 25 25 --lon -35 -25
```

Existing cell files are skipped, so an interrupted `grid` resumes where it stopped. The gridding runs one cell at a time;
to use more cores, run disjoint latitude bands in parallel, e.g.
`... grid.jl --product glodap --lat -75 -57.5 &` and `... --lat -55 -37.5 &` (each band writes its own
`failed_cells_*.txt`).

## Pipeline

```
GLODAPv2.2023 CSV ──► grid (Julia, DIVAnd) ──► output/cells/{goship,glodap}/lat*_lon*.nc
                        one file per 2.5° cell: a profile per occupation on a 10 m grid,
                        for six profile-smoothing values ε₀, masked below the deepest obs
                  ──► build-store (Python) ──► output/heat_uptake.zarr
                        per cell: excess/redistributed split for five α_T values,
                        linear trends through the occupations at every depth
                  ──► fig*, numbers
```

| Step | Code |
|---|---|
| Gridding | `julia/src/HeatUptakeGridding.jl`, `julia/scripts/grid.jl` |
| Decomposition (paper Eq. 15, with the ∂DIC/∂z → 0 limit) | `src/heat_uptake/decomposition.py` |
| Trends (OLS, t-based 95% CI, ≥ 3 occupations) | `src/heat_uptake/trends.py` |
| Store assembly and checks | `src/heat_uptake/store.py` |
| Combining estimates (inverse-variance weights, Eq. 18) | `src/heat_uptake/combine.py` |
| Regions | `src/heat_uptake/regions.py` |
| Figures / numbers | `src/heat_uptake/figures/`, `src/heat_uptake/numbers.py` |
| Comparison with Zika et al. (2021), Zanna et al. (2019), Bronselaer and Zanna (2020) | `src/heat_uptake/compare.py` |
| Constants (α_T, ε₀, grid, inputs) | `src/heat_uptake/config.py` |

### Store layout (`output/heat_uptake.zarr`)

* `goship/`, `glodap/`: `excess_{temp,salt}_{trend,trend_se,ci_lower,ci_upper,r_squared,intercept}`
  (per year; dims latitude × longitude × depth × epsilon_0 × alpha), `background_{temp,salt,dic}`
  (mean over occupations; dims latitude × longitude × depth × epsilon_0), `n_occupations`.
* `example_cell/`: per-occupation excess temperature and per-ε₀ trends for Figs. 2-3.

`HEAT_UPTAKE_OUTPUT` moves `output/`. `HEAT_UPTAKE_STORE` points the figures and numbers at another
store: a local path, or the published copy on Arraylake.

### Published store (Arraylake)

The store is published as the Icechunk repository
[`charles-turner/heat-uptake`](https://app.earthmover.io/charles-turner/heat-uptake); the tag
`paper-v2` is the version used in the paper (α_T = 0.007–0.011). `paper-v1` is the earlier
version with α_T = 0.015–0.019. To make the figures from it without gridding or
building anything (needs `pixi run arraylake auth login`):

```bash
HEAT_UPTAKE_STORE=arraylake://charles-turner/heat-uptake@paper-v2 pixi run figures
```

`pixi run publish-store [--tag NAME]` copies the local store there as a new commit on `main`.
`heat_uptake.store.open_store` is the single place that reads the store, local or remote; reading
`paper-v2` reproduces `numbers.md` byte for byte.

## Development

```bash
pixi run check        # ruff, mypy --strict, pytest, Julia tests
pixi run format
```

## Provenance

This repository holds the production code only. It was migrated from
`global_heat_cathy_style` (analysis notebooks, earlier figure versions). The migration was checked
cell by cell: the Julia gridding reproduces the earlier gridded profiles bit for bit, and the
trend store matches the earlier bottom-masked store to float32 precision, except where the earlier
code produced NaN at exactly-zero DIC gradients (three whole cells and scattered depths), which are
now handled by the analytic limit.

Known simplification kept from the published product: the longitude grid includes both −180° and
180°, so observations on the dateline are counted in two cells (`LONGITUDES` in the Julia package
and `heat_uptake.store`).

## License and citation

Apache License 2.0; see [LICENSE](LICENSE). To cite the code, use the metadata in [CITATION.cff](CITATION.cff).
