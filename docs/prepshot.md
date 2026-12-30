# From monthly sediment-hydropower optimization results to PREP-SHOT inputs

The converter reads one optimization workbook plus files 1, 2, 4 and 5 from [the same input set](../examples/input). To convert a single case, run the following from the repository root.

```sh
python main_coupled_optimization.py --weight 10
python build_constraints_for_power_model.py outputs/Network_OPT_wsed_10.00.xlsx
```

Use `--input-dir` and `--output-dir` on the converter to change folders. Add `--years 2025` to select a complete simulated year. The default includes both years. The converter takes the numeric station code from each node ID, e.g. `N_Res_R1_Pine` maps to station 1.

The converter accepts the final forward simulation when each inner loop and the outer loop have either converged or reached their respective limits. Use the same `MAX_INNER_ITER` and `MAX_SED_ITER` as in the optimization. The converter checks the inner sweep counts in `Iterations` and reports any stops at the limits without convergence.

## Six files per scenario

Use the six workbooks in one [scenario directory](../examples/output/prepshot/wsed=10) together. All storage values are in 10⁸ m³.

| Workbook | Key | Description |
|---|---|---|
| `initial_reservoir_storage_level.xlsx` | year, month | Starting storage of the representative period |
| `final_reservoir_storage_level.xlsx` | year, month | Required ending storage |
| `reservoir_storage_lower_bound.xlsx` | year, month, hour | Minimum feasible storage (Eq. 17) |
| `reservoir_storage_upper_bound.xlsx` | year, month, hour | Maximum feasible storage (Eq. 17) |
| `reservoir_forebay_level_volume_function.xlsx` | name, year, month, Z | Station code, month and elevation Z (m) mapped to storage V (Eq. 18) |
| `sediment_operation_mode.xlsx` | stcd, year, month | Operating mode for dispatch and turbine shutdown (Eq. 19) |

For regulating reservoirs, the design storage-elevation relationship is adjusted by subtracting the cumulative deposited sediment volume at the beginning of each month from the storage at each elevation, with a lower bound of zero. The monthly water-level bounds are converted into storage bounds using the sediment-adjusted curve. During sluicing and flushing months, the corresponding water-level threshold is used to set the upper bound. The resulting storage bounds are applied to all 48 hourly dispatch intervals. For run-of-river hydropower plants, the design storage-elevation relationship is retained, with the intake elevation (or dead water level) and fixed operating water level defining the lower and upper water-level bounds, respectively.
