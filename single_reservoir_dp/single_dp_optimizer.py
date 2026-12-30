import numpy as np
from config import MAX_LEVEL_CHANGE_M
from utils.optimal_state_extraction import opt_s_extraction as ose
from cascade_reservoirs_dp.electricity_cal import electricity_cal


def single_node_optimize(node_id, state_initial, state_end, inflow, T, days, m, params, state_bd, q_out_bd):
    """Initialize reservoir trajectories by maximizing generation without sediment feedback."""
    wl_lower_bound = state_bd[0]
    wl_upper_bound = state_bd[1]

    state = np.zeros(shape=(m, T + 1))
    state[:, 0] = state_initial
    state[:, -1] = state_end

    for i in range(T - 1):
        state[:, i + 1] = np.linspace(wl_lower_bound[i], wl_upper_bound[i], m)

    current_cumu_opt_value = np.zeros(m)
    optimal_outflow = np.zeros(shape=(m, T))
    optimal_dis_num = np.zeros(shape=(m, T), dtype=int)

    for t in range(T):
        next_cumu_opt_value = np.ones(m) * (-10 ** 12)
        decision2 = np.zeros(m)
        decision3 = np.zeros(m, dtype=int)

        inflow_t = inflow[t]
        q_out_low = q_out_bd[0, t]
        q_out_high = q_out_bd[1, t]

        for j in range(m):
            state2 = state[j, t + 1]

            valid_indices = np.where(
                (np.abs(state2 - state[:, t]) < MAX_LEVEL_CHANGE_M) &
                (current_cumu_opt_value > -10 ** 10)
            )[0]

            if len(valid_indices) == 0:
                continue

            c_s_arr = state[valid_indices, t]

            E_arr, outflow_arr = electricity_cal(
                c_s=c_s_arr,
                n_s=state2,
                inflow=inflow_t,
                node_id=node_id,
                days=days,
                params=params,
                sed_vol_start=0.0,
                sed_vol_end=0.0,
                current_sed_conc=0.0,
                mode='normal'
            )

            valid_q = (outflow_arr >= q_out_low) & (outflow_arr <= q_out_high)
            cumu_val_arr = E_arr + current_cumu_opt_value[valid_indices]
            cumu_val_arr = np.where(valid_q, cumu_val_arr, -np.inf)

            if np.any(valid_q):
                best_idx_in_valid = np.argmax(cumu_val_arr)
                max_cumu_val = cumu_val_arr[best_idx_in_valid]

                if max_cumu_val > next_cumu_opt_value[j]:
                    next_cumu_opt_value[j] = max_cumu_val
                    decision2[j] = outflow_arr[best_idx_in_valid]
                    decision3[j] = valid_indices[best_idx_in_valid]

        current_cumu_opt_value = next_cumu_opt_value
        optimal_outflow[:, t] = decision2
        optimal_dis_num[:, t] = decision3

        if np.max(current_cumu_opt_value) < -10 ** 10:
            raise ValueError(f"No initial path for {node_id} at month {t+1}")

    opt_state_process, opt_outflow_process = ose(optimal_outflow, state, optimal_dis_num)

    return opt_state_process, opt_outflow_process, current_cumu_opt_value.max()
