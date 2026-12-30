import numpy as np
from utils import two_curves as tc
from cascade_reservoirs_dp.electricity_cal import electricity_cal
from cascade_reservoirs_dp.sediment_cal import channel_sediment_cal, reservoir_sediment_cal
from config import (INTERVALS_PER_YEAR, FLOOD_SEASON_START, FLOOD_SEASON_END, ECO_FLOW_BASE_DEFAULT,
                    SINK_SED_REWARD_MULTIPLIER, SED_WITHDRAWAL_FACTOR)


def cascade_obj_cal_matrix(t, target_node, c_s_arr, n_s_arr, cascade_nodes, topology,
                           boundaries_t, state_dict_t, sys_params):
    """Score candidate level transitions in upstream-to-downstream order."""
    c_s_arr = np.asarray(c_s_arr, dtype=float).reshape(-1)
    n_s_arr = np.asarray(n_s_arr, dtype=float).reshape(-1)
    if n_s_arr.size == 1 and c_s_arr.size != 1:
        n_s_arr = np.full(c_s_arr.shape, n_s_arr[0], dtype=float)
    if c_s_arr.size != n_s_arr.size:
        raise ValueError("c_s_arr and n_s_arr must have the same length.")

    M = len(c_s_arr)
    if M == 0:
        return np.array([]), np.array([]), np.array([], dtype=bool)

    days = sys_params['days']
    w_sed = sys_params['w_sed']

    res_params_dict = sys_params['res_params']
    sed_params_dict = sys_params['sed_params']
    eco_flow = ECO_FLOW_BASE_DEFAULT
    dt = days * 24 * 3600

    indicator = np.ones(M, dtype=bool)
    energy = np.zeros(M)
    total_sed_out_reward = np.zeros(M)

    q_outs = {}
    mass_outs = {}

    is_flood_season = FLOOD_SEASON_START <= (t % INTERVALS_PER_YEAR) <= FLOOD_SEASON_END

    upstream_map = {node: [] for node in cascade_nodes}
    for n, attr in topology.items():
        ds = attr.get('Downstream')
        if ds in upstream_map:
            upstream_map[ds].append(n)

    for node_id in cascade_nodes:
        node_type = topology[node_id]['Type']

        ext_inflow = boundaries_t.get(node_id, {}).get('Flow_m3s', 0.0)
        ext_sed_conc = boundaries_t.get(node_id, {}).get('Sed_kg_m3', 0.0)

        current_inflow = np.full(M, ext_inflow, dtype=float)
        current_sed_mass = current_inflow * ext_sed_conc * dt / 1000.0

        for up_node in upstream_map[node_id]:
            if up_node in q_outs:
                current_inflow += q_outs[up_node]
                current_sed_mass += mass_outs[up_node]

        current_inflow = np.maximum(current_inflow, 0.0)
        current_sed_mass = np.maximum(current_sed_mass, 0.0)

        if node_type in ['OPT_RES', 'ROR_RES']:
            if node_id == target_node:
                c_s = c_s_arr
                n_s = n_s_arr
            else:
                c_s = state_dict_t[node_id]['c_s']
                n_s = state_dict_t[node_id]['n_s']

            sed_vol_start = state_dict_t[node_id]['sed_start']
            sed_vol_end = state_dict_t[node_id]['sed_end']

            if node_type == 'OPT_RES':
                c_V_phys = tc.V_L1_curve(c_s, node_id, sed_vol=sed_vol_start)
                n_V_phys = tc.V_L1_curve(n_s, node_id, sed_vol=sed_vol_end)
                q_out_est = (c_V_phys - n_V_phys) * 1e8 / dt + current_inflow
                q_out_est = np.maximum(q_out_est, 0.0)
            else:
                q_out_est = np.copy(current_inflow)

            mass_out, current_out_conc, mode_tags = reservoir_sediment_cal(
                node_id=node_id,
                node_type=node_type,
                c_s=c_s,
                n_s=n_s,
                q_out_est=q_out_est,
                current_inflow=current_inflow,
                current_sed_mass=current_sed_mass,
                sed_vol_start=sed_vol_start,
                dt=dt,
                is_flood_season=is_flood_season,
                res_params_dict=res_params_dict,
                sed_params_dict=sed_params_dict
            )

            params_res = res_params_dict[node_id]
            e, q_out = electricity_cal(c_s, n_s, current_inflow, node_id, days, params_res,
                          sed_vol_start=sed_vol_start, sed_vol_end=sed_vol_end,
                          current_sed_conc=current_out_conc, mode=mode_tags, node_type=node_type)

            q_outs[node_id] = np.maximum(q_out, 0.0)
            mass_outs[node_id] = mass_out
            energy += e
            # Reward passage through each reservoir, including run-of-river plants.
            total_sed_out_reward += mass_out * w_sed

            if node_type == 'OPT_RES':
                q_low = state_dict_t[node_id].get('q_low', 0)
                q_high = state_dict_t[node_id].get('q_high', 10000)
                actual_lower_bound = np.maximum(eco_flow, q_low)
                indicator &= (q_out >= actual_lower_bound) & (q_out <= q_high)

        elif node_type in ['REACH', 'JUNCTION']:
            q_dem = boundaries_t.get(node_id, {}).get('Withdraw_m3s', 0.0)
            q_w = np.minimum(q_dem, np.maximum(0, current_inflow - eco_flow))

            indicator &= (q_w >= 0)
            q_out_reach = current_inflow - q_w
            q_outs[node_id] = q_out_reach

            if node_type == 'REACH':
                c_sed_conc = sed_params_dict.get(node_id, {}).get('channel_sed_conc', 0.0)
                ext_local_mass = ext_inflow * c_sed_conc * dt / 1000.0
                total_mass_in = current_sed_mass + ext_local_mass

                mass_outs[node_id] = channel_sediment_cal(
                    q_in_arr=current_inflow,
                    mass_in_arr=total_mass_in,
                    q_out_arr=q_out_reach,
                    days=days,
                    is_flood_season=is_flood_season,
                    node_id=node_id,
                    topology=topology,
                    sed_params_dict=sed_params_dict,
                    q_withdraw_arr=q_w
                )
            else:
                withdraw_ratio = q_w / (current_inflow + 1e-9)
                mass_withdraw = current_sed_mass * SED_WITHDRAWAL_FACTOR * withdraw_ratio
                mass_outs[node_id] = np.maximum(current_sed_mass - mass_withdraw, 0.0)

        else:
            q_outs[node_id] = current_inflow
            mass_outs[node_id] = current_sed_mass

            if node_type == 'SINK':
                total_sed_out_reward += current_sed_mass * (w_sed * SINK_SED_REWARD_MULTIPLIER)

    obj_value = energy + total_sed_out_reward
    obj_value = np.where(indicator, obj_value, -10 ** 12)

    return obj_value, q_outs.get(target_node, np.zeros(M)), indicator
