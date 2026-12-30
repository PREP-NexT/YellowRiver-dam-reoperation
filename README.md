# Yellow River Dam Reoperation

This repository contains the code for the sediment-hydropower coupled optimization model of the Yellow River cascade and its integration with the PREP-SHOT power-system expansion model. The sediment-hydropower model optimizes the monthly operation of five regulating reservoirs (Longyangxia, Liujiaxia, Wanjiazhai, Guxian, and Xiaolangdi). It accounts for reservoir sediment trapping, sluicing, flushing, and river-channel sediment routing. Its monthly operating envelopes then constrain hourly hydropower dispatch in PREP-SHOT across eight Yellow River provinces under 21 carbon emission pathways, from business-as-usual (BAU) to net zero. Together, the two models trace the trade-off between sediment delivery to the river outlet and power-system cost.

Here, we provide the implementation of the sediment-hydropower coupled optimization model, the complete input data for the Yellow River case study, and the interface for translating monthly reservoir operating trajectories into hourly hydropower dispatch constraints. For the power-system capacity expansion model, please refer to the [PREP-SHOT documentation](https://prep-next.github.io/PREP-SHOT/) and its [GitHub repository](https://github.com/PREP-NexT/PREP-SHOT).

## Run the Yellow River case

From the repository root, create the environment once, then activate it and start Python.

```sh
conda env create -f environment.yml
conda activate sediment-hydro
python
```

Paste the following into the Python prompt to run the [Yellow River case](yellow_river/input) for 2025–2050 with a sediment weight of 10 kWh/t. Set the case parameters before importing the solver so that the changes apply only to this session.

```python
import config

config.INPUT_DIR = config.PROJECT_ROOT / "yellow_river" / "input"
config.YEAR_NUM = 26
config.M_DISCRETE = 100
config.SED_TOLERANCE = 0.2

from main_coupled_optimization import coupled_optimize
from build_constraints_for_power_model import generate_constraints_for_scenario

result = coupled_optimize(w_sed=10.0, output_dir=config.OUTPUT_DIR / "yellow_river")
generate_constraints_for_scenario(
    result,
    input_dir=config.INPUT_DIR,
    planning_years=[2025, 2030, 2035, 2040, 2045, 2050],
)
```

The optimization workbook is saved in `outputs/yellow_river/`. The [six PREP-SHOT inputs](docs/prepshot.md) are saved in `outputs/yellow_river/prepshot/wsed=10/`. To run another scenario, change `w_sed` and repeat the last two calls. Type `exit()` to return to the shell.

## Run the simplified example

Given the large scale and long computational runtime of the Yellow River case study, we also provide a simplified illustrative case with [synthetic data](examples/input) to facilitate rapid model testing and demonstrate the computational workflow and coupling interface.

The illustrative network consists of nine nodes: two upstream inflow sources, two regulating reservoirs, one run-of-river hydropower plant, two river reaches, one junction, and one outlet. The simulation covers January 2025 to December 2026, with each monthly time step represented by 30 days. Both optimization runs use the same inflow conditions with different sediment reward factors. A higher sediment reward factor gives greater priority on sediment delivery to the river outlet.

Run the following commands from the repository root in a shell. Skip the first command if you already created the [environment](environment.yml) for the Yellow River case.

```sh
conda env create -f environment.yml
conda activate sediment-hydro
python run_batch.py
python check_example.py
```

`run_batch.py` reads the five bundled workbooks and writes the optimization results and six PREP-SHOT inputs per scenario to `outputs/`. The example runs offline without an external solver or a PREP-SHOT installation. `check_example.py` compares the results with the [reference workbooks](examples/output) and checks convergence, sediment balances, operating modes and storage bounds.

| Sediment reward factor (kWh/t) | Generation (TWh) | Outlet sediment (Mt) | Outer iterations | Six PREP-SHOT inputs |
|---:|---:|---:|---:|---|
| [0](examples/output/Network_OPT_wsed_0.00.xlsx) | 4.124274 | 18.294875 | 16 | [wsed=0](examples/output/prepshot/wsed=0) |
| [10](examples/output/Network_OPT_wsed_10.00.xlsx) | 2.832713 | 84.168908 | 14 | [wsed=10](examples/output/prepshot/wsed=10) |

The higher weight delivers more sediment to the outlet at the cost of lower generation. To compare the two-year totals, use `Outlet_t` and `Energy_kWh` in the `Summary` sheet. The optimization reward also counts sediment released by intermediate reservoirs.

## Model documentation

- [Model formulation](docs/model.md) covers the equations, parameters, units and solution algorithm.
- [PREP-SHOT interface](docs/prepshot.md) explains how monthly reservoir operations translate into hourly dispatch constraints.
- [Input generator](examples/generate_inputs.py) shows how the synthetic inputs were constructed. To regenerate them, run `python examples/generate_inputs.py`.

## Citation

Gou, H., Ma, C., Liu, Z., Yuan, Q., Huang, H., and He, X. Low-cost opportunities for improving sediment connectivity amid power-system decarbonization. (under review)
