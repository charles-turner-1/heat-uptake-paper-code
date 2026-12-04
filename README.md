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
pixi run figures         # Figs. 2-7 -> output/figures/
pixi run numbers         # Table 1 and every quoted number -> output/numbers.md, output/table1.tex
```

Single figures: `pixi run fig2` (Figs. 2-3), `fig4`, `fig5` (Figs. 5-6), `fig7`. Fig. 1 is a
schematic, kept as `figures/Fig01.eps`.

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
| Constants (α_T, ε₀, grid, inputs) | `src/heat_uptake/config.py` |

### Store layout (`output/heat_uptake.zarr`)

* `goship/`, `glodap/`: `excess_{temp,salt}_{trend,trend_se,ci_lower,ci_upper,r_squared,intercept}`
  (per year; dims latitude × longitude × depth × epsilon_0 × alpha), `background_{temp,salt,dic}`
  (mean over occupations; dims latitude × longitude × depth × epsilon_0), `n_occupations`.
* `example_cell/`: per-occupation excess temperature and per-ε₀ trends for Figs. 2-3.

`HEAT_UPTAKE_OUTPUT` moves `output/`. `HEAT_UPTAKE_STORE` points the figures and numbers at another
store: a local path, or the published copy on Arraylake.

### Temperature-dependent alpha_T (sensitivity test)

`HEAT_UPTAKE_ALPHA=temperature` uses alpha_T = a - 0.0005 θ̄ (Sanders et al., 2026), with θ̄ the
background potential temperature of each cell and depth and a in 0.023-0.027 (central 0.025), in
place of the constant alpha_T. Everything then goes to `output/alpha_temperature/` (store, figures,
numbers), e.g. `HEAT_UPTAKE_ALPHA=temperature pixi run build-store figures numbers`. A store
built with one scheme refuses to be read with the other. These results are the paper's Appendix B
and are published on the `temperature-dependent-alpha` branch of the Arraylake repository
(`arraylake://charles-turner/heat-uptake@temperature-dependent-alpha`).

### Published store (Arraylake)

The store is published as the Icechunk repository
[`charles-turner/heat-uptake`](https://app.earthmover.io/charles-turner/heat-uptake); the tag
`paper-v1` is the version used in the paper. To make the figures from it without gridding or
building anything (needs `pixi run arraylake auth login`):

```bash
HEAT_UPTAKE_STORE=arraylake://charles-turner/heat-uptake@paper-v1 pixi run figures
```

`pixi run publish-store [--tag NAME]` copies the local store there as a new commit on `main`.
`heat_uptake.store.open_store` is the single place that reads the store, local or remote; reading
`paper-v1` reproduces every figure and `numbers.md` byte for byte.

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
