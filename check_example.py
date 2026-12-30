"""Check the bundled example after run_batch.py. No PREP-SHOT installation is needed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import INPUT_DIR, OUTPUT_DIR, PROJECT_ROOT

REFERENCE = PROJECT_ROOT / "examples" / "output"
STATIONS = {1: "N_Res_R1_Pine", 2: "N_Res_R2_Ford", 3: "N_Res_R3_Lake"}


def compare_workbook(output, relative):
    actual = pd.read_excel(output / relative, sheet_name=None)
    expected = pd.read_excel(REFERENCE / relative, sheet_name=None)

    if actual.keys() != expected.keys():
        raise ValueError(f"Sheet names differ in {relative}")
    for key, df in actual.items():
        pd.testing.assert_frame_equal(df, expected[key], check_dtype=False, check_exact=False,
                                      rtol=1e-8, atol=1e-7, obj=f"{relative} / {key}")
    return actual


def check_scenario(output, weight):
    data = compare_workbook(output, Path(f"Network_OPT_wsed_{weight:.2f}.xlsx"))
    s = data["Summary"].iloc[0]

    if not (s.Inner_Converged and s.Outer_Converged) or s.Release_Violations:
        raise ValueError("Check convergence and regulated releases.")
    np.testing.assert_allclose(data["Outlet"].Sediment_t.sum(), s.Outlet_t)
    density = pd.read_excel(INPUT_DIR / "3_Sediment_Model_Params.xlsx").set_index("Node_ID").dry_density

    folder = Path("prepshot") / f"wsed={weight}"
    tables = {}

    for file in sorted((REFERENCE / folder).glob("*.xlsx")):
        book = compare_workbook(output, folder / file.name)
        tables[file.stem] = next(iter(book.values()))
    if len(tables) != 6:
        raise ValueError("Expected six PREP-SHOT reference files.")

    initial = tables["initial_reservoir_storage_level"]
    final = tables["final_reservoir_storage_level"]
    lower = tables["reservoir_storage_lower_bound"]
    upper = tables["reservoir_storage_upper_bound"]
    modes = tables["sediment_operation_mode"]

    np.testing.assert_array_equal(lower.hour, np.tile(np.arange(1, 49), 24))
    np.testing.assert_array_equal(lower.hour, upper.hour)
    pd.testing.assert_frame_equal(initial, final)

    energy = 0.0

    for code, node in STATIONS.items():
        df = data[node + "_Summary"]
        energy += df.Energy_kWh.sum()
        delta_s = df.End_Sed_Vol_108m3 - df.Start_Sed_Vol_108m3

        np.testing.assert_allclose(df.Inflow_Sed_t - df.Out_Sed_t, delta_s * density[node], atol=1e-5)
        np.testing.assert_array_equal(modes.loc[modes.stcd == code, "mode"], df.Operation_Mode)
        np.testing.assert_array_equal(df.Operation_Mode == "flushing", df.Power_kW == 0)

        target = np.repeat(initial[code].to_numpy(), 48)
        if ((target < lower[code] - 1e-9) | (target > upper[code] + 1e-9)).any():
            raise ValueError(f"Storage outside hourly bounds at {node}")

    np.testing.assert_allclose(energy, s.Energy_kWh)
    print(f"w={weight} passed. {energy / 1e9:.6f} TWh, {s.Outlet_t / 1e6:.6f} Mt at the outlet.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    for w in (0, 10):
        check_scenario(args.output_dir, w)
