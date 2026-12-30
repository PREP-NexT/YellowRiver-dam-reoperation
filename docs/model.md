# Model formulation

`main_coupled_optimization.py` orders the river-reservoir network, initializes each regulating reservoir by single-reservoir dynamic programming (DP), then alternates cascade optimization and forward sediment routing. Each inner sweep optimizes one reservoir at a time with the other reservoir trajectories fixed,  using dynamic programming with successive approximations (DPSA). Between outer iterations, relaxation updates the sediment deposition trajectories.

| Equations in the paper | Code implementation| Description|
|---|---|---|
| Eqs. 1–2 | [cascade_obj_cal.py](../cascade_reservoirs_dp/cascade_obj_cal.py), [electricity_cal.py](../cascade_reservoirs_dp/electricity_cal.py), [sediment_cal.py](../cascade_reservoirs_dp/sediment_cal.py) | Cumulative hydropower generation and sediment delivery to the river outlet |
| Eqs. 3–5, S39–S40 | [two_curves.py](../utils/two_curves.py), [network_simulation.py](../sediment_module/network_simulation.py) | Reservoir sediment mass balance, sediment-adjusted storage-elevation relationships, and water-level bounds |
| Eqs. 6–14 | [reservoir_sediment_simulator.py](../sediment_module/reservoir_sediment_simulator.py) | Brune trapping efficiency, Churchill trapping efficiency during sluicing, and sediment release during flushing|
| Eqs. S1–S14 | [electricity_cal.py](../cascade_reservoirs_dp/electricity_cal.py), [cascade_obj_cal.py](../cascade_reservoirs_dp/cascade_obj_cal.py) | Reservoir water balance, operational constraints, hydraulic head, hydropower generation, and turbine shutdown |
| Eqs. S15–S35 | [channel_routing_simulator.py](../sediment_module/channel_routing_simulator.py), [sediment_cal.py](../cascade_reservoirs_dp/sediment_cal.py) | Non-equilibrium sediment transport, river-channel sediment routing, and vectorized sediment calculations |
| Eqs. 15, S41–S44 | [single_dp_optimizer.py](../single_reservoir_dp/single_dp_optimizer.py), [cascade_dp_optimizer.py](../cascade_reservoirs_dp/cascade_dp_optimizer.py), [cascade_obj_cal.py](../cascade_reservoirs_dp/cascade_obj_cal.py) | Water-level discretization, feasible state transitions, stage reward with auxiliary sediment-passage incentives, and dynamic programming recursion |
| Eqs. S45–S47 | [main_coupled_optimization.py](../main_coupled_optimization.py), [config.py](../config.py) | Inner and outer convergence criteria, iteration limits, and sediment-state relaxation|
| Eqs. 17–19 | [build_constraints_for_power_model.py](../build_constraints_for_power_model.py) | Translation of monthly reservoir operation trajectories into sediment-informed hourly hydropower dispatch constraints (prepshot.md) |

## Settings

| Setting | Case study in the paper | Illustrative example |
|---|---:|---:|
| Years | 26 | 2 |
| Levels per intermediate step | 100 | 21 |
| Outer tolerance (10⁸ m³) | 0.2 | 0.002 |

The illustrative case uses a smaller absolute convergence tolerance for sediment deposition to demonstrate the sediment-feedback mechanism.

Each inner sweep optimizes all regulating reservoirs sequentially. Starting from the third sweep, convergence is assessed based on the absolute relative change in the cumulative optimization reward, with a tolerance of 0.05% (Eq. S45). The inner loop terminates when the convergence criterion is satisfied or a maximum of 10 sweeps is reached. The resulting water-level trajectories are then passed to the full-network forward simulation.

The outer loop terminates when the maximum absolute difference between the prescribed and updated sediment deposition trajectories across all reservoirs and months falls within the specified tolerance (Eq. S46), or when a maximum of 20 outer iterations is reached. If another iteration is required, the sediment deposition trajectories are updated using a relaxation factor of 0.3 (Eq. S47). The results of the final forward simulation are retained as the model outputs.

[Input workbooks](../examples/input) are organized by node ID. File 1 defines river network topology. File 2 contains reservoir operating limits, water level (m), annual inflow (10⁸ m³/year) and initial deposited sediment volumes (10⁸ m³). File 3 contains sediment-related parameters. File 4 contains monthly flows (m³/s), sediment concentrations (kg/m³), withdrawals and operating bounds. File 5 contains reservoir storage-elevation and release–tailwater curves.
