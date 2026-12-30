"""Run multiple scenarios and build the PREP-SHOT model inputs."""
import argparse
from config import SCENARIOS, OUTPUT_DIR
from main_coupled_optimization import coupled_optimize
from build_constraints_for_power_model import generate_constraints_for_scenario


def run_all_scenarios(output_dir=OUTPUT_DIR):
    for weight in SCENARIOS:
        result = coupled_optimize(weight, output_dir)
        generate_constraints_for_scenario(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    run_all_scenarios(parser.parse_args().output_dir)
