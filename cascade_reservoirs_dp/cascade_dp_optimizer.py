import numpy as np
from utils import two_curves as tc
from utils.optimal_state_extraction import opt_s_extraction as ose
from cascade_reservoirs_dp.cascade_obj_cal import cascade_obj_cal_matrix
from config import ECO_FLOW_BASE_DEFAULT, MAX_LEVEL_CHANGE_M


def _estimate_target_inflow_for_screen(target_node, cascade_nodes, topology, boundaries_t,
                                       state_dict_t, sys_params, upstream_map):
    """Route water upstream of the target for the feasibility screen."""
    days = sys_params['days']
    dt = days * 24 * 3600
    q_outs = {}
    eco_flow = ECO_FLOW_BASE_DEFAULT

    for node_id in cascade_nodes:
        node_type = topology[node_id]['Type']
        ext_inflow = boundaries_t.get(node_id, {}).get('Flow_m3s', 0.0)
        current_inflow = ext_inflow

        for up_node in upstream_map[node_id]:
            if up_node in q_outs:
                current_inflow += q_outs[up_node]

        current_inflow = max(current_inflow, 0.0)

        if node_id == target_node:
            return current_inflow

        if node_type in ['OPT_RES', 'ROR_RES']:
            if node_type == 'OPT_RES':
                node_state = state_dict_t[node_id]
                c_s = node_state['c_s']
                n_s = node_state['n_s']
                sed_vol_start = node_state['sed_start']
                sed_vol_end = node_state['sed_end']
                c_v = tc.V_L1_curve(c_s, node_id, sed_vol=sed_vol_start)
                n_v = tc.V_L1_curve(n_s, node_id, sed_vol=sed_vol_end)
                q_out = (c_v - n_v) * 1e8 / dt + current_inflow
            else:
                q_out = current_inflow
            q_outs[node_id] = max(q_out, 0.0)
        elif node_type in ['REACH', 'JUNCTION']:
            q_dem = boundaries_t.get(node_id, {}).get('Withdraw_m3s', 0.0)
            q_w = min(q_dem, max(0, current_inflow - eco_flow))
            q_outs[node_id] = current_inflow - q_w
        else:
            q_outs[node_id] = current_inflow

    return 0.0


def optimize_node_in_network(target_node, cascade_nodes, topology, boundaries, state_dict, sys_params):
    """Optimize one reservoir with all other reservoir trajectories fixed (S41-S44)."""
    T = sys_params['T']
    m = sys_params['m']
    upstream_map = {node: [] for node in cascade_nodes}
    for n, attr in topology.items():
        ds = attr.get('Downstream')
        if ds in upstream_map:
            upstream_map[ds].append(n)

    Z_bd = state_dict[target_node]['Z_bd']
    Z_initial = state_dict[target_node]['Z_initial']
    Z_end = state_dict[target_node]['Z_end']

    state = np.zeros(shape=(m, T + 1))
    state[:, 0] = Z_initial
    state[:, -1] = Z_end
    for i in range(T - 1):
        state[:, i + 1] = np.linspace(Z_bd[0, i], Z_bd[1, i], m)

    current_cumu_opt_value = np.zeros(m)
    optimal_outflow = np.zeros(shape=(m, T))
    optimal_dis_num = np.zeros(shape=(m, T), dtype=int)

    for t in range(T):
        opt_cumu_obj = np.ones(m) * (-10 ** 12)
        decision2 = np.zeros(m)
        decision3 = np.zeros(m, dtype=int)

        boundaries_t = {}
        for node, b_data in boundaries.items():
            boundaries_t[node] = {}
            for key, val in b_data.items():
                if isinstance(val, (list, np.ndarray)) and len(val) > t:
                    boundaries_t[node][key] = val[t]
                else:
                    boundaries_t[node][key] = val

        state_dict_t = {}
        for node in cascade_nodes:
            if topology[node]['Type'] in ['OPT_RES', 'ROR_RES']:
                node_state = state_dict[node]
                state_dict_t[node] = {
                    'c_s': node_state['Z_seq'][t],
                    'n_s': node_state['Z_seq'][t + 1],
                    'sed_start': node_state['Sed_seq'][t],
                    'sed_end': node_state['Sed_seq'][t + 1],
                    'q_low': node_state['Q_out_bd'][0, t],
                    'q_high': node_state['Q_out_bd'][1, t]
                }

        state_prev = state[:, t]
        state_next = state[:, t + 1]
        reachable_mask = current_cumu_opt_value > -10 ** 10
        # Screen unreachable states before routing the candidate pairs.
        transition_mask = (
            (np.abs(state_next[None, :] - state_prev[:, None]) < MAX_LEVEL_CHANGE_M) &
            reachable_mask[:, None]
        )

        target_inflow_t = _estimate_target_inflow_for_screen(
            target_node=target_node,
            cascade_nodes=cascade_nodes,
            topology=topology,
            boundaries_t=boundaries_t,
            state_dict_t=state_dict_t,
            sys_params=sys_params,
            upstream_map=upstream_map
        )

        target_state = state_dict_t[target_node]
        target_sed_start = target_state['sed_start']
        target_sed_end = target_state['sed_end']
        dt = sys_params['days'] * 24 * 3600
        c_v_screen = tc.V_L1_curve(state_prev[:, None], target_node, sed_vol=target_sed_start)
        n_v_screen = tc.V_L1_curve(state_next[None, :], target_node, sed_vol=target_sed_end)
        q_out_screen = (c_v_screen - n_v_screen) * 1e8 / dt + target_inflow_t
        q_low_screen = target_state.get('q_low', 0)
        q_high_screen = target_state.get('q_high', 10000)
        actual_lower_bound = np.maximum(ECO_FLOW_BASE_DEFAULT, q_low_screen)
        transition_mask &= (q_out_screen >= actual_lower_bound) & (q_out_screen <= q_high_screen)

        pair_obj_values = np.ones((m, m)) * (-10 ** 12)
        pair_outflows = np.zeros((m, m))
        pair_indicators = np.zeros((m, m), dtype=bool)
        valid_prev_idx, valid_next_idx = np.where(transition_mask)

        if len(valid_prev_idx) > 0:
            obj_val_all, outflow_all, idctor_all = cascade_obj_cal_matrix(
                t=t,
                target_node=target_node,
                c_s_arr=state_prev[valid_prev_idx],
                n_s_arr=state_next[valid_next_idx],
                cascade_nodes=cascade_nodes,
                topology=topology,
                boundaries_t=boundaries_t,
                state_dict_t=state_dict_t,
                sys_params=sys_params
            )
            pair_obj_values[valid_prev_idx, valid_next_idx] = obj_val_all
            pair_outflows[valid_prev_idx, valid_next_idx] = outflow_all
            pair_indicators[valid_prev_idx, valid_next_idx] = idctor_all

        cumu_matrix = pair_obj_values + current_cumu_opt_value[:, None]
        cumu_matrix = np.where(pair_indicators, cumu_matrix, -np.inf)
        best_prev_idx = np.argmax(cumu_matrix, axis=0)
        best_cols = np.arange(m)
        best_values = cumu_matrix[best_prev_idx, best_cols]
        valid_best = np.isfinite(best_values)
        opt_cumu_obj[valid_best] = best_values[valid_best]
        decision2[valid_best] = pair_outflows[best_prev_idx[valid_best], best_cols[valid_best]]
        decision3[valid_best] = best_prev_idx[valid_best]

        current_cumu_opt_value = opt_cumu_obj
        optimal_outflow[:, t] = decision2
        optimal_dis_num[:, t] = decision3

        if np.max(current_cumu_opt_value) < -10 ** 10:
            raise ValueError(f"No cascade path for {target_node} at month {t+1}")

    opt_state_process, opt_outflow_process = ose(optimal_outflow, state, optimal_dis_num)

    return opt_state_process, current_cumu_opt_value.max()
