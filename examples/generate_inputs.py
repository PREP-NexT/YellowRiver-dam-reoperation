"""Generate the five fictional input workbooks. No external data are read."""
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path(__file__).resolve().parent / "input"
R1, R2, R3 = "N_Res_R1_Pine", "N_Res_R2_Ford", "N_Res_R3_Lake"


def save(name, **sheets):
    with pd.ExcelWriter(INPUT / name, engine="xlsxwriter") as writer:
        for label, df in sheets.items():
            df.to_excel(writer, sheet_name=label, index=False)
            ws = writer.sheets[label]
            ws.freeze_panes(1, 1)
            for col, key in enumerate(df.columns):
                ws.set_column(col, col, max(len(key) + 3, 19))


def generate():
    INPUT.mkdir(parents=True, exist_ok=True)
    nodes = [
        ("Head", "SOURCE", R1, 0),
        (R1, "OPT_RES", "Reach_A", 0),
        ("Reach_A", "REACH", "Join", 38),
        ("Creek", "SOURCE", "Join", 0),
        ("Join", "JUNCTION", R2, 0),
        (R2, "ROR_RES", R3, 0),
        (R3, "OPT_RES", "Reach_B", 0),
        ("Reach_B", "REACH", "Outlet", 51),
        ("Outlet", "SINK", None, 0),
    ]
    save("1_Topology_Network.xlsx", Nodes=pd.DataFrame(
        nodes, columns=["Node_ID", "Node_Type", "Downstream_Node", "Distance_km"]))

    # Synthetic monthly hydrographs, repeated with a wetter second year.
    flow = np.array([241, 226, 248, 281, 325, 427, 645, 740, 570, 391, 307, 261])
    creek = np.array([35, 32, 37, 41, 48, 65, 86, 121, 99, 73, 58, 40])
    conc = np.array([0.22, 0.25, 0.34, 0.40, 0.63, 1.60, 4.8, 6.4, 4.2, 1.8, 0.58, 0.36])
    t = np.arange(1, 25)
    wet = np.isin((t - 1) % 12, [6, 7, 8, 9])
    series = pd.DataFrame({
        "Time_Step": t, "Head_Flow_m3s": np.r_[flow, 1.08 * flow],
        "Head_Sed_kg_m3": np.r_[conc, 1.1 * conc],
        "Creek_Flow_m3s": np.r_[creek, 1.06 * creek],
        "Creek_Sed_kg_m3": np.r_[1.45 * conc, 1.7 * conc],
        "Join_Withdraw_m3s": np.where(wet, 14, 9),
        "Reach_B_Withdraw_m3s": np.where(wet, 12, 7),
    })
    upstream = series.Head_Flow_m3s
    downstream = upstream + series.Creek_Flow_m3s - series.Join_Withdraw_m3s
    annual = 360 * 86400 / 1e8
    params = [
        (R1, 8.1, 490, 155000, 176, 176, 167, 173.5, 161, 530, 5.2, 1.15, 180, 164, 34,
         upstream.mean() * annual, 27500, 0.16),
        (R2, 8.0, 540, 48000, 132, 132, None, None, 128, None, 0.48, 0.21, 132, 128, 11,
         downstream.mean() * annual, 4600, 0),
        (R3, 8.2, 570, 138000, 108, 108, 100, 106, 94, 605, 4.6, 0.88, 112, 97, 28,
         downstream.mean() * annual, 21400, 0.19),
    ]
    columns = ("Node_ID A q_e_max P_max Z_initial Z_end Z_flush_limit Z_sluice_limit "
               "Z_intake Q_flush_threshold V_total V_dead Z_normal Z_dead Head "
               "Annual_inflow_mean reservoir_length Initial_Sediment_Vol").split()
    save("2_Reservoir_Params.xlsx", Parameters=pd.DataFrame(params, columns=columns))
    sed = [
        dict(Node_ID=R1, dry_density=1.2e8, psi_flush=650, energy_slope=0.00042, b_flush=12.8),
        dict(Node_ID=R2, dry_density=1.2e8, reservoir_te=0.01),
        dict(Node_ID=R3, dry_density=1.2e8, psi_flush=650, energy_slope=0.00031, b_flush=12.8),
    ]
    for name, slope, cap in [("Reach_A", 0.00032, 180000), ("Reach_B", 0.00023, 220000)]:
        sed.append(dict(Node_ID=name, J=slope, max_erosion_capacity=cap,
                        w0=0.003, d50=0.018, D50=0.00008, q_threshold=800,
                        K_cap_f=0.62, K_cap_nf=0.36, K_b_f=6.5, K_b_nf=5.5,
                        K_rec_dep_f=0.8, K_rec_dep_nf=0.6,
                        K_rec_scour_f=0.02, K_rec_scour_nf=0.01))
    save("3_Sediment_Model_Params.xlsx", Parameters=pd.DataFrame(sed))

    bounds = pd.DataFrame({"Time_Step": t})
    for node, low, high, maximum in [(R1, 164, 180, 1200), (R3, 97, 112, 1500)]:
        bounds[node + "_Level_Lower_m"] = low
        bounds[node + "_Level_Upper_m"] = np.where(wet, high - 3, high)
        bounds[node + "_Outflow_Lower_m3s"] = 100
        bounds[node + "_Outflow_Upper_m3s"] = maximum
    save("4_Boundary_Conditions.xlsx", TimeSeries=series, Operational_Bounds=bounds)

    zv = {
        R1: [(155, 0), (161, 0.71), (164, 1.15), (168, 1.95), (174, 3.35), (180, 5.2)],
        R2: [(124, 0), (128, 0.21), (130, 0.33), (132, 0.48)],
        R3: [(88, 0), (94, 0.49), (97, 0.88), (101, 1.55), (107, 2.95), (112, 4.6)],
    }
    qz = [(node, q, z + q * 0.003) for node, z in [(R1, 141), (R2, 120), (R3, 79)]
          for q in (0, 250, 500, 900, 1200, 1600)]
    save("5_Reservoir_Curves.xlsx",
         Z_V_Curve=pd.DataFrame([(node, z, v) for node, pts in zv.items() for z, v in pts],
                                columns=["Node_ID", "Z", "V"]),
         Q_Ztail_Curve=pd.DataFrame(qz, columns=["Node_ID", "Q", "Zt"]))


if __name__ == "__main__":
    generate()
