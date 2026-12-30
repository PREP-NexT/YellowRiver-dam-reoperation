"""Export model outcome."""
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_reservoirs_dp.electricity_cal import electricity_cal
from config import ECO_FLOW_BASE_DEFAULT, SINK_SED_REWARD_MULTIPLIER, START_YEAR


def export_network_results(output_dir, topology, res_params, sed_params, bounds,
                           sys_params, network_dfs, iterations):
    days = sys_params["days"]
    dt = days * 86400
    step = np.arange(1, sys_params["T"] + 1)
    w = sys_params["w_sed"]
    path = Path(output_dir) / f"Network_OPT_wsed_{w:.2f}.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    tables = {}
    energy = passage = 0.0
    violations = 0
    max_mass_error = 0.0
    for node, df in network_dfs.items():
        kind = topology[node]["Type"]
        if kind == "SINK":
            outlet = df.In_Sed_Mass.sum()
            tables["Outlet"] = pd.DataFrame({
                "Time_Step": step, "Flow_m3s": df.Inflow, "Sediment_t": df.In_Sed_Mass,
            })
            continue
        if kind == "REACH":
            reach = df.rename(columns={
                "Inflow": "Inflow_m3s", "Outflow": "Outflow_m3s",
                "In_Sed_Conc": "In_Sed_Conc_kg_m3", "Out_Sed_Conc": "Out_Sed_Conc_kg_m3",
                "Out_Sed_Mass": "Out_Sed_Mass_t", "S_opt": "Capacity_kg_m3",
                "Erosion_Deposition": "Net_Deposition_t",
            })
            reach.insert(0, "Time_Step", step)
            tables[node] = reach
            continue

        qin = df.Inflow.to_numpy()[:-1]
        qout = df.Outflow.to_numpy()[:-1]
        levels = df.Level.to_numpy()
        storage = df.Effective_Storage.to_numpy()
        sed = df.Sediment_Vol.to_numpy()
        modes = df.Mode.to_numpy()[:-1]
        cin = df.In_Sed_Conc.to_numpy()[:-1]
        cout = df.Out_Sed_Conc.to_numpy()[:-1]
        E, q_energy, turbine = electricity_cal(
            levels[:-1], levels[1:], qin, node, days, res_params[node],
            sed[:-1], sed[1:], cout, modes, kind, return_turbine=True,
        )
        mass_in = qin * cin * dt / 1000
        mass_out = qout * cout * dt / 1000
        mass_error = mass_in - mass_out - np.diff(sed) * sed_params[node]["dry_density"]
        violation = np.zeros(len(step), dtype=bool)
        if kind == "OPT_RES":
            low = np.maximum(ECO_FLOW_BASE_DEFAULT, bounds[node]["Outflow_Lower_m3s"])
            high = bounds[node]["Outflow_Upper_m3s"]
            violation = (qout < low - 1e-8) | (qout > high + 1e-8)
        violations += violation.sum()
        max_mass_error = max(max_mass_error, np.abs(mass_error).max())
        energy += E.sum()
        passage += mass_out.sum()
        tables[node + "_Summary"] = pd.DataFrame({
            "Time_Step": step, "Inflow_m3s": qin, "Outflow_m3s": qout,
            "Start_Level_m": levels[:-1], "End_Level_m": levels[1:],
            "Start_Water_Storage_108m3": storage[:-1], "End_Water_Storage_108m3": storage[1:],
            "Start_Sed_Vol_108m3": sed[:-1], "End_Sed_Vol_108m3": sed[1:],
            "Inflow_Sed_Conc_kg_m3": cin, "Out_Sed_Conc_kg_m3": cout,
            "Inflow_Sed_t": mass_in, "Out_Sed_t": mass_out, "Net_Deposition_t": mass_in - mass_out,
            "Energy_Balance_Release_m3s": q_energy, "Turbine_Discharge_m3s": turbine,
            "Non_Turbine_m3s": q_energy - turbine, "Energy_kWh": E, "Power_kW": E / (24 * days),
            "Operation_Mode": modes,
            "Sediment_Residual_t": mass_error, "Release_Violation": violation,
        })

    final = iterations[-1]
    summary = {
        "Start_Year": START_YEAR, "Months": len(step), "Weight_kWh_t": w,
        "Energy_kWh": energy, "Outlet_t": outlet, "Reservoir_Passage_t": passage,
        "Forward_Proxy_kWh": energy + w * (passage + SINK_SED_REWARD_MULTIPLIER * outlet),
        "Final_DP_Proxy_kWh": final["DP_Proxy_kWh"], "Outer_Iterations": len(iterations),
        "Inner_Converged": final["Inner_Converged"], "Outer_Converged": final["Outer_Converged"],
        "Release_Violations": violations,
        "Max_Sediment_Residual_t": max_mass_error,
    }
    tables = {"Summary": pd.DataFrame([summary]), "Iterations": pd.DataFrame(iterations), **tables}
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes(1, 1)
            for col, label in enumerate(table.columns):
                sheet.set_column(col, col, max(len(label) + 3, 18))
    return path
