"""Convert one sediment-hydropower model result to the six Excel inputs of the sediment-aware PREP-SHOT model."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import MAX_INNER_ITER, MAX_SED_ITER

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "examples" / "input"
HOURS = 48


def station_id(node):
    match = re.fullmatch(r"N_Res_R(\d+)(?:_\w+)?", node)
    if not match:
        raise ValueError(f"Expected a reservoir ID such as N_Res_R1_Pine, got {node}")
    return int(match.group(1))


def build_dynamic_zv_curve(base, deposited):
    """Subtract bottom-up deposition. Store V in 10^8 m3 throughout."""
    z, v = base
    if not np.isfinite(deposited) or deposited < -1e-10 or deposited >= v[-1]:
        raise ValueError(f"Invalid deposit volume {deposited}")
    dynamic = np.maximum(v - max(deposited, 0), 0)
    # Keep the highest elevation of the zero-volume plateau for inverse interpolation.
    first = max(0, np.searchsorted(dynamic, 0, side="right") - 1)
    return z[first:], dynamic[first:]


def process_opt_reservoir(row, base, params, lower, upper):
    # Sediment deposition is assumed to vary slowly relative to the representative 48-hour dispatch period.
    # The beginning-of-month sediment state is therefore used to construct the storage-elevation relationship
    # throughout the short-term dispatch period.
    curve = build_dynamic_zv_curve(base, row.Start_Sed_Vol_108m3)
    end_curve = build_dynamic_zv_curve(base, row.End_Sed_Vol_108m3)
    mode = row.Operation_Mode
    if mode == "flushing":
        upper = params.Z_flush_limit
    elif mode == "sluicing":
        upper = params.Z_sluice_limit
    elif mode != "normal":
        raise ValueError(f"Unknown regulating mode {mode}")
    if not base[0][0] <= lower <= upper <= base[0][-1]:
        raise ValueError(f"Invalid level bounds at step {row.Time_Step}")
    lo, hi = np.interp([lower, upper], *curve)
    # Map the monthly endpoint onto the 48-hour envelope, then close the cycle.
    target = np.interp(row.End_Level_m, *end_curve)
    start = np.clip(target, lo, hi)
    return start, start, lo, hi, curve, abs(start - target) > 1e-9


def process_ror_reservoir(params, base):
    """Use the static curve and fall back to dead level when intake elevation is missing."""
    def first_level(*fields, default):
        for field in fields:
            value = params.get(field)
            if pd.notna(value):
                return value
        return default

    initial = first_level("Z_initial", "Z_normal", "Z_dead", "Z_intake", default=base[0][-1])
    final = first_level("Z_end", default=initial)
    lower = first_level("Z_intake", "Z_dead", default=initial)
    lo, start, end = np.interp([lower, initial, final], *base)
    return start, end, min(lo, start), max(lo, start), base, False


def _read_result(seom_output):
    """Read a model result and validate its iteration history."""
    sheets = pd.read_excel(seom_output, sheet_name=None)
    summary = sheets["Summary"].iloc[0]
    # Each outer iteration has its own DPSA sweep count and convergence flag.
    history = sheets["Iterations"]
    if history.empty or len(history) != summary.Outer_Iterations:
        raise ValueError("Incomplete iteration history.")
    if history.Inner_Converged.iat[-1] != summary.Inner_Converged:
        raise ValueError("Final inner convergence flag differs from the summary.")
    capped = history.loc[~history.Inner_Converged, "Inner_Sweeps"]
    if not capped.empty:
        if not capped.eq(MAX_INNER_ITER).all():
            raise ValueError("An inner loop neither converged nor reached the configured sweep limit.")
        print(f"PREP-SHOT: {len(capped)} inner loop(s) reached {MAX_INNER_ITER} sweeps without convergence.")
    if not summary.Outer_Converged:
        if summary.Outer_Iterations != MAX_SED_ITER:
            raise ValueError("Outer loop neither converged nor reached the configured iteration limit.")
        print(f"PREP-SHOT: using the final trajectory after {MAX_SED_ITER} outer iterations "
              "without convergence.")
    return sheets, int(summary.Start_Year), int(summary.Months), summary.Weight_kWh_t


def generate_constraints_for_scenario(seom_output, output_dir=None, input_dir=DEFAULT_INPUT,
                                      planning_years=None):
    """Use January of the result's start year as step 1."""
    seom_output = Path(seom_output)
    folder = Path(input_dir)
    sheets, start_year, months, weight = _read_result(seom_output)
    if months < 12 or months % 12:
        raise ValueError("Expected one or more complete years.")
    available = set(range(start_year, start_year + months // 12))
    years = available if planning_years is None else set(planning_years)
    if not years or not years <= available:
        raise ValueError(f"Choose planning years within {sorted(available)}.")

    nodes = pd.read_excel(folder / "1_Topology_Network.xlsx", sheet_name="Nodes")
    nodes = nodes[nodes.Node_Type.isin(["OPT_RES", "ROR_RES"])]
    kinds = nodes.set_index("Node_ID", verify_integrity=True).Node_Type.to_dict()
    params = pd.read_excel(folder / "2_Reservoir_Params.xlsx", sheet_name="Parameters")
    params = params.set_index("Node_ID", verify_integrity=True)
    bounds = pd.read_excel(folder / "4_Boundary_Conditions.xlsx", sheet_name="Operational_Bounds")
    curves = pd.read_excel(folder / "5_Reservoir_Curves.xlsx", sheet_name="Z_V_Curve")
    ids = {station_id(node): node for node in kinds}

    if not ids or len(ids) != len(kinds) or set(params.index) != set(kinds) or set(curves.Node_ID) != set(kinds):
        raise ValueError("Check station IDs in topology, parameters and Z-V curves.")
    steps = np.arange(1, months + 1)

    if not np.array_equal(bounds.Time_Step, steps):
        raise ValueError("Monthly bounds must match the entire SEOM horizon.")

    storage = []
    zv_rows = []
    mode_rows = []
    clipped = 0

    for code, node in sorted(ids.items()):
        data = sheets[node + "_Summary"]
        if not np.array_equal(data.Time_Step, steps):
            raise ValueError(f"Incomplete trajectory for {node}")
        p = params.loc[node]
        pts = curves.loc[curves.Node_ID == node, ["Z", "V"]].sort_values("Z").to_numpy(float)
        if len(pts) < 2 or not np.isfinite(pts).all() or np.any(np.diff(pts, axis=0) <= 0):
            raise ValueError(f"Invalid Z-V curve for {node}")
        base = pts[:, 0], pts[:, 1]
        for i, row in enumerate(data.itertuples(index=False)):
            year, month = start_year + i // 12, i % 12 + 1
            if year not in years:
                continue
            mode = row.Operation_Mode

            if (mode == "flushing") != (row.Power_kW == 0 or row.Turbine_Discharge_m3s == 0):
                raise ValueError(f"Outage cannot be encoded by mode alone at {node}, step {i+1}")
            if kinds[node] == "ROR_RES":
                if mode != "ror_pass":
                    raise ValueError(f"Invalid pass-through mode at {node}")
                result = process_ror_reservoir(p, base)
            else:
                result = process_opt_reservoir(
                    row, base, p, bounds[node + "_Level_Lower_m"].iat[i],
                    bounds[node + "_Level_Upper_m"].iat[i])

            initial, final, lower, upper, (z, v), adjusted = result

            if not (0 <= lower <= initial <= upper and lower <= final <= upper):
                raise ValueError(f"Infeasible storage at {node}, step {i+1}")
            clipped += int(adjusted)
            storage.append((year, month, code, initial, final, lower, upper))
            mode_rows.append((code, year, month, mode))
            zv_rows.extend((code, year, month, level, vol) for level, vol in zip(z, v))

    monthly = pd.DataFrame(storage, columns=["year", "month", "stcd", "initial", "final", "lower", "upper"])
    tables = {}

    for name, field in [
        ("initial_reservoir_storage_level", "initial"),
        ("final_reservoir_storage_level", "final"),
        ("reservoir_storage_lower_bound", "lower"),
        ("reservoir_storage_upper_bound", "upper"),
    ]:
        table = monthly.pivot(index=["year", "month"], columns="stcd", values=field).reset_index()
        if field in ("lower", "upper"):
            table = table.loc[table.index.repeat(HOURS)].reset_index(drop=True)
            table.insert(2, "hour", np.arange(len(table)) % HOURS + 1)
        tables[name] = table

    tables["reservoir_forebay_level_volume_function"] = pd.DataFrame(
        zv_rows, columns=["name", "year", "month", "Z", "V"])
    tables["sediment_operation_mode"] = pd.DataFrame(
        mode_rows, columns=["stcd", "year", "month", "mode"])

    if output_dir is None:
        output_dir = seom_output.parent / "prepshot" / f"wsed={weight:g}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, table in tables.items():
        table.to_excel(output_dir / f"{name}.xlsx", engine="xlsxwriter", index=False)
    print(f"PREP-SHOT: {len(storage)} station-months, {clipped} targets clipped -> {output_dir}")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--years", type=int, nargs="+")
    args = parser.parse_args()
    generate_constraints_for_scenario(args.result, args.output_dir, args.input_dir, args.years)
