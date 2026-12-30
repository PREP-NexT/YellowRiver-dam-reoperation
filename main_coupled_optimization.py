"""Solve the sediment-hydropower model by nested simulation and DPSA."""
import numpy as np
from utils.data_import import (
    load_topology, load_reservoir_parameters, load_reservoir_curves, validate_inputs,
    load_sediment_parameters, load_boundary_conditions, load_operational_bounds
)
from utils.data_output import export_network_results
import utils.two_curves as tc
from single_reservoir_dp.single_dp_optimizer import single_node_optimize
from cascade_reservoirs_dp.cascade_dp_optimizer import optimize_node_in_network
from sediment_module.network_simulation import simulate_full_network
from config import (YEAR_NUM, INTERVALS_PER_YEAR, DAYS_PER_INTERVAL, M_DISCRETE,
                    MAX_SED_ITER, MAX_INNER_ITER, SED_TOLERANCE, ALPHA_RELAXATION,
                    ECO_FLOW_BASE_DEFAULT, INNER_TOLERANCE, MIN_INNER_ITER, OUTPUT_DIR)


def get_topological_order(topology):
    """Order a single-outlet river network from sources to river outlet."""
    in_degree = {n: 0 for n in topology}
    for n, attr in topology.items():
        ds = attr.get('Downstream')
        if ds and ds in in_degree:
            in_degree[ds] += 1

    queue = [n for n in in_degree if in_degree[n] == 0]
    sorted_nodes = []

    while queue:
        node = queue.pop(0)
        sorted_nodes.append(node)
        ds = topology[node].get('Downstream')
        if ds and ds in in_degree:
            in_degree[ds] -= 1
            if in_degree[ds] == 0:
                queue.append(ds)

    if len(sorted_nodes) != len(topology):
        raise ValueError("Cycle in the network")
    return sorted_nodes


def coupled_optimize(w_sed=0.0, output_dir=OUTPUT_DIR):
    """Optimize a fixed monthly horizon, then export its forward simulation."""
    if not np.isfinite(w_sed) or w_sed < 0:
        raise ValueError("Use a finite, nonnegative sediment weight.")
    if round(w_sed, 2) != w_sed:
        raise ValueError("Use at most two decimal places in the sediment weight.")
    if not (2 <= MIN_INNER_ITER <= MAX_INNER_ITER and MAX_SED_ITER >= 1):
        raise ValueError("Check the inner and outer iteration limits.")
    if not (0 < ALPHA_RELAXATION <= 1 and INNER_TOLERANCE > 0 and SED_TOLERANCE > 0):
        raise ValueError("Check the relaxation factor and convergence tolerances.")
    topology = load_topology()
    res_params = load_reservoir_parameters()
    sed_params = load_sediment_parameters()
    boundaries = load_boundary_conditions()
    op_bounds = load_operational_bounds()

    curve_data = load_reservoir_curves()
    validate_inputs(topology, res_params, sed_params, curve_data, boundaries, op_bounds)
    tc.init_curves(curve_data)

    cascade_nodes = get_topological_order(topology)
    opt_nodes = [n for n in cascade_nodes if topology[n]['Type'] == 'OPT_RES']
    ror_nodes = [n for n in cascade_nodes if topology[n]['Type'] == 'ROR_RES']

    T_TOTAL = YEAR_NUM * INTERVALS_PER_YEAR
    sys_params = {
        'T': T_TOTAL,
        'days': DAYS_PER_INTERVAL,
        'm': M_DISCRETE,
        'w_sed': w_sed,
        'res_params': res_params,
        'sed_params': sed_params,
    }

    # Initialize from upstream to downstream using single_reservoir_dp.
    all_trajectories = {}
    node_outflows = {}

    upstream_map = {n: [] for n in cascade_nodes}
    for n, attr in topology.items():
        ds = attr.get('Downstream')
        if ds and ds in upstream_map:
            upstream_map[ds].append(n)

    for node_id in cascade_nodes:
        node_type = topology[node_id]['Type']

        ext_flow = boundaries.get(node_id, {}).get('Flow_m3s', np.zeros(T_TOTAL))
        current_inflow = np.copy(ext_flow)
        for up_node in upstream_map[node_id]:
            if up_node in node_outflows:
                current_inflow += node_outflows[up_node]

        if node_type == 'OPT_RES':
            zi = res_params[node_id]['Z_initial']
            ze = res_params[node_id]['Z_end']

            state_bd = np.vstack([
                op_bounds[node_id]['Level_Lower_m'],
                op_bounds[node_id]['Level_Upper_m']
            ])
            q_out_bd = np.vstack([
                op_bounds[node_id]['Outflow_Lower_m3s'],
                op_bounds[node_id]['Outflow_Upper_m3s']
            ])

            rp, outf, _ = single_node_optimize(
                node_id=node_id,
                state_initial=zi,
                state_end=ze,
                inflow=current_inflow,
                T=T_TOTAL,
                days=DAYS_PER_INTERVAL,
                m=M_DISCRETE,
                params=res_params[node_id],
                state_bd=state_bd,
                q_out_bd=q_out_bd
            )

            all_trajectories[node_id] = rp
            node_outflows[node_id] = outf

        elif node_type == 'ROR_RES':
            zi = res_params[node_id]['Z_initial']
            all_trajectories[node_id] = np.full(T_TOTAL + 1, zi)

            node_outflows[node_id] = current_inflow

        elif node_type in ['REACH', 'JUNCTION']:
            q_withdraw = boundaries.get(node_id, {}).get('Withdraw_m3s', np.zeros(T_TOTAL))
            actual_withdraw = np.minimum(q_withdraw, np.maximum(0, current_inflow - ECO_FLOW_BASE_DEFAULT))
            node_outflows[node_id] = current_inflow - actual_withdraw

        elif node_type == 'SOURCE':
            node_outflows[node_id] = current_inflow

    initial_sed_vols = {
        n: float(res_params[n].get('Initial_Sediment_Vol', 0.0))
        for n in opt_nodes + ror_nodes
    }
    all_sed_vols = {
        n: np.full(T_TOTAL + 1, initial_sed_vols[n])
        for n in opt_nodes + ror_nodes
    }

    outer_iteration_records = []

    for sed_iter in range(MAX_SED_ITER):
        state_dict = {}
        for node in opt_nodes + ror_nodes:
            if node in opt_nodes:
                orig_lower = op_bounds[node]['Level_Lower_m']
                orig_upper = op_bounds[node]['Level_Upper_m']
                dyn_lower = np.copy(orig_lower)

                for t in range(T_TOTAL):
                    sed_elev = tc.reverse_V_L1_curve(all_sed_vols[node][t + 1], node)
                    dyn_lower[t] = max(orig_lower[t], sed_elev)
                    if dyn_lower[t] > orig_upper[t]:
                        raise ValueError(f"Sediment exceeds the upper level at {node}, month {t+1}")

                dyn_zi = max(res_params[node]['Z_initial'], tc.reverse_V_L1_curve(all_sed_vols[node][0], node))
                dyn_ze = max(res_params[node]['Z_end'], tc.reverse_V_L1_curve(all_sed_vols[node][-1], node))

                q_out_bd = np.vstack([
                    op_bounds[node]['Outflow_Lower_m3s'],
                    op_bounds[node]['Outflow_Upper_m3s']
                ])

            else:
                zi = res_params[node]['Z_initial']
                dyn_lower = np.full(T_TOTAL, zi)
                orig_upper = np.full(T_TOTAL, zi)
                dyn_zi = zi
                dyn_ze = zi

                q_out_bd = np.vstack([
                    np.zeros(T_TOTAL),
                    np.full(T_TOTAL, 999999.0)
                ])

            state_dict[node] = {
                'Z_seq': all_trajectories[node],
                'Sed_seq': all_sed_vols[node],
                'Z_bd': np.vstack([dyn_lower, orig_upper]),
                'Q_out_bd': q_out_bd,
                'Z_initial': dyn_zi,
                'Z_end': dyn_ze
            }

        inner_iter = 0
        sweep_values = []
        inner_converged = False

        # Hold sediment deposition fixed during DPSA so the state grid needs only water levels.
        # Pass the latest water levels to the forward simulation once Eq. S45 is met
        # or the sweep limit is reached (Supplementary Note 3).
        while inner_iter < MAX_INNER_ITER:
            inner_iter += 1
            for target_node in opt_nodes:
                new_traj, obj_v = optimize_node_in_network(
                    target_node=target_node,
                    cascade_nodes=cascade_nodes,
                    topology=topology,
                    boundaries=boundaries,
                    state_dict=state_dict,
                    sys_params=sys_params
                )

                all_trajectories[target_node] = new_traj
                state_dict[target_node]['Z_seq'] = new_traj
            if not np.isfinite(obj_v):
                raise ValueError(f"Non-finite objective at outer iteration {sed_iter + 1}, sweep {inner_iter}.")
            sweep_values.append(obj_v)
            if inner_iter >= MIN_INNER_ITER:
                diff = abs(sweep_values[-1] - sweep_values[-2]) / (abs(sweep_values[-2]) + 1e-9)
                if not np.isfinite(diff):
                    raise ValueError(f"Non-finite relative change at outer iteration {sed_iter + 1}, sweep {inner_iter}.")
                if diff <= INNER_TOLERANCE:
                    inner_converged = True
                    break

        network_dfs, new_sed_vols = simulate_full_network(
            topology=topology,
            cascade_nodes=cascade_nodes,
            trajectories=all_trajectories,
            boundaries=boundaries,
            res_params=res_params,
            sed_params=sed_params,
            sys_params=sys_params
        )
        residuals = {
            n: float(np.max(np.abs(new_sed_vols[n] - all_sed_vols[n])))
            for n in opt_nodes + ror_nodes
        }
        if not all(np.isfinite(v) for v in residuals.values()):
            raise ValueError(f"Non-finite sediment residual at outer iteration {sed_iter + 1}.")
        max_diff = max(residuals.values())
        outer_converged = max_diff <= SED_TOLERANCE
        outer_iteration_records.append({
            "Outer_Iteration": sed_iter + 1,
            "Inner_Sweeps": inner_iter,
            "Inner_Converged": inner_converged,
            "Inner_Relative_Change": diff,
            "Outer_Converged": outer_converged,
            "DP_Proxy_kWh": sweep_values[-1],
            "Max_Sediment_Residual_108m3": max_diff,
            "Outlet_t": sum(df.In_Sed_Mass.sum() for df in network_dfs.values()
                            if "In_Sed_Mass" in df),
            **{f"{n}_Residual_108m3": v for n, v in residuals.items()},
        })
        # Both stopping rules retain the last forward simulation (Supplementary Note 3).
        # Apply relaxation (Eq. S47) only when another optimization will follow.
        if outer_converged or sed_iter + 1 == MAX_SED_ITER:
            break

        for n in opt_nodes + ror_nodes:
            all_sed_vols[n] = (ALPHA_RELAXATION * new_sed_vols[n]
                               + (1 - ALPHA_RELAXATION) * all_sed_vols[n])

    result = export_network_results(output_dir, topology, res_params, sed_params, op_bounds,
                                    sys_params, network_dfs, outer_iteration_records)
    inner_status = "converged" if inner_converged else "sweep limit reached without convergence"
    outer_status = "converged" if outer_converged else "iteration limit reached without convergence"
    print(f"w={w_sed:g}: {inner_iter} final inner sweeps ({inner_status}, relative change {diff:.6g}), "
          f"{sed_iter + 1} outer iterations ({outer_status}, max residual {max_diff:.6g} in 10^8 m3) "
          f"-> {result}")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", type=float, default=0.0, help="Sediment weight (kWh/t)")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()
    coupled_optimize(args.weight, args.output_dir)
