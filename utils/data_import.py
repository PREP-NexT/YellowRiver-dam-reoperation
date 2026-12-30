"""Read the five monthly model input tables using explicit node IDs."""
from pathlib import Path

import numpy as np
import pandas as pd

from config import INPUT_DIR, INTERVALS_PER_YEAR, YEAR_NUM


def load_topology(folder=INPUT_DIR):
    nodes = pd.read_excel(Path(folder) / "1_Topology_Network.xlsx", sheet_name="Nodes")
    nodes = nodes.set_index("Node_ID", verify_integrity=True)
    kinds = {"SOURCE", "JUNCTION", "OPT_RES", "ROR_RES", "REACH", "SINK"}
    if not nodes.Node_Type.isin(kinds).all() or (nodes.Node_Type == "SINK").sum() != 1:
        raise ValueError("Use supported node types and exactly one outlet.")
    topology = {}
    for node, row in nodes.iterrows():
        ds = row.Downstream_Node if pd.notna(row.Downstream_Node) else None
        if (row.Node_Type == "SINK" and ds) or (row.Node_Type != "SINK" and ds not in nodes.index):
            raise ValueError(f"Invalid downstream link at {node}")
        topology[node] = dict(Type=row.Node_Type, Downstream=ds, Distance_km=row.Distance_km)
    return topology


def load_reservoir_parameters(folder=INPUT_DIR):
    frame = pd.read_excel(Path(folder) / "2_Reservoir_Params.xlsx", sheet_name="Parameters")
    if frame.Initial_Sediment_Vol.isna().any() or (frame.Initial_Sediment_Vol < 0).any():
        raise ValueError("Specify a nonnegative initial sediment volume for every reservoir.")
    return frame.set_index("Node_ID", verify_integrity=True).to_dict("index")


def load_sediment_parameters(folder=INPUT_DIR):
    frame = pd.read_excel(Path(folder) / "3_Sediment_Model_Params.xlsx", sheet_name="Parameters")
    frame = frame.set_index("Node_ID", verify_integrity=True)
    return {node: row.dropna().to_dict() for node, row in frame.iterrows()}


def load_reservoir_curves(folder=INPUT_DIR):
    file = Path(folder) / "5_Reservoir_Curves.xlsx"
    curves = {}
    for sheet, x, y, x_key, y_key in [
        ("Z_V_Curve", "Z", "V", "Z_pts", "V_pts"),
        ("Q_Ztail_Curve", "Q", "Zt", "Q_pts", "Ztail_pts"),
    ]:
        for node, group in pd.read_excel(file, sheet_name=sheet).groupby("Node_ID"):
            pts = group.sort_values(x)[[x, y]].to_numpy(float)
            if len(pts) < 2 or not np.isfinite(pts).all() or (np.diff(pts[:, 0]) <= 0).any():
                raise ValueError(f"Invalid {sheet} at {node}")
            if y == "V" and (np.diff(pts[:, 1]) <= 0).any():
                raise ValueError(f"Storage must increase with level at {node}")
            curves.setdefault(node, {}).update({x_key: pts[:, 0], y_key: pts[:, 1]})
    return curves


def load_series(sheet, fields, folder=INPUT_DIR):
    data = pd.read_excel(Path(folder) / "4_Boundary_Conditions.xlsx", sheet_name=sheet)
    steps = np.arange(1, YEAR_NUM * INTERVALS_PER_YEAR + 1)
    if not np.array_equal(data.pop("Time_Step"), steps):
        raise ValueError(f"{sheet} must have consecutive monthly steps 1 to {len(steps)}")
    series = {}
    for column in data:
        field = next((f for f in fields if column.endswith("_" + f)), None)
        if field is None:
            raise ValueError(f"Unexpected {sheet} column {column}")
        node = column.removesuffix("_" + field)
        values = data[column].to_numpy(float)
        if not np.isfinite(values).all() or (sheet == "TimeSeries" and (values < 0).any()):
            raise ValueError(f"Invalid values in {column}")
        series.setdefault(node, {})[field] = values
    return series


def load_boundary_conditions(folder=INPUT_DIR):
    return load_series("TimeSeries", ("Flow_m3s", "Sed_kg_m3", "Withdraw_m3s"), folder)


def load_operational_bounds(folder=INPUT_DIR):
    fields = ("Level_Lower_m", "Level_Upper_m", "Outflow_Lower_m3s", "Outflow_Upper_m3s")
    bounds = load_series("Operational_Bounds", fields, folder)
    for node, v in bounds.items():
        if set(v) != set(fields) or any((v[lo] > v[hi]).any() for lo, hi in zip(fields[::2], fields[1::2])):
            raise ValueError(f"Missing or inverted bounds for {node}")
    return bounds


def validate_inputs(topology, params, sediment, curves, boundaries, bounds):
    reservoirs = {n for n, row in topology.items() if row["Type"] in ("OPT_RES", "ROR_RES")}
    targets = {n for n in reservoirs if topology[n]["Type"] == "OPT_RES"}
    if not targets or set(bounds) != targets or set(curves) != reservoirs or set(params) != reservoirs:
        raise ValueError("Reservoir IDs disagree between topology, bounds, curves or parameters.")
    if not boundaries.keys() <= topology.keys():
        raise ValueError("Unknown node in boundary conditions.")
    for node, row in topology.items():
        kind = row["Type"]
        if kind == "SOURCE" and not {"Flow_m3s", "Sed_kg_m3"} <= boundaries.get(node, {}).keys():
            raise ValueError(f"Missing source boundary at {node}")
        if kind == "REACH" and (node not in sediment or not row["Distance_km"] > 0):
            raise ValueError(f"Invalid reach {node}")
        if node not in reservoirs:
            continue
        cfg = params[node]
        if not {"V_pts", "Z_pts"} <= curves[node].keys() or node not in sediment:
            raise ValueError(f"Missing storage curve or sediment parameters at {node}")
        if not sediment[node].get("dry_density", 0) > 0:
            raise ValueError(f"Missing or invalid sediment dry density at {node}")
        if kind == "ROR_RES":
            if not 0 <= sediment[node].get("reservoir_te", -1) <= 1:
                raise ValueError(f"Invalid trapping efficiency at {node}")
        else:
            if "Q_pts" not in curves[node] or not cfg["Annual_inflow_mean"] > 0:
                raise ValueError(f"Check tailwater curve and annual inflow at {node}")
            z = curves[node]["Z_pts"]
            lo, hi = bounds[node]["Level_Lower_m"], bounds[node]["Level_Upper_m"]
            if min(lo.min(), cfg["Z_initial"]) < z[0] or max(hi.max(), cfg["Z_initial"]) > z[-1]:
                raise ValueError(f"Level outside storage curve at {node}")
            if not lo[-1] <= cfg["Z_end"] <= hi[-1]:
                raise ValueError(f"Terminal level outside final bounds at {node}")
