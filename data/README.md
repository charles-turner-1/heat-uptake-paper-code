# Input data

| File | What | Source |
|---|---|---|
| `raw/GLODAPv2.2023_Merged_Master_File.csv` | GLODAPv2.2023 bottle data (not committed) | `pixi run download`, from <https://glodap.info/glodap_files/v2.2023/GLODAPv2.2023_Merged_Master_File.csv.zip> (Lauvset et al., 2024). sha256 `cfae0bc5…1a820`. |
| `goship_expocodes.csv` | The 192 GLODAP expocodes of GO-SHIP cruises: the paper's dataset | Built from the CCHDO GO-SHIP section list with <https://github.com/charles-turner-1/WOCE_GLODAP_Conversions> (WOCE section names → GO-SHIP/GLODAP expocodes). Committed as used for the paper. sha256 `79688132…f2604a`. |

Checksums are verified on every use (`heat_uptake.inputs`). Each occupation's date for the trends
is its cruise's mean bottle date in GLODAP: year + (month − 1)/12 + (day − 1)/365.25.
