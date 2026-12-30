import numpy as np


def opt_s_extraction(optimal_outflow, state, optimal_dis_num):
    """Backtrack from the common fixed terminal level."""
    T = optimal_dis_num.shape[1]

    optimal_state_num = np.zeros(shape=(T,))
    n = 0
    state_end = state[n, -1]
    optimal_state_num[-1] = optimal_dis_num[n, -1]

    for i in range(T - 1):
        opt_index = int(optimal_state_num[-1 - i])
        optimal_state_num[-2 - i] = optimal_dis_num[opt_index, -2 - i]

    state_ = state[:, :-1]
    opt_state_process = np.zeros(shape=(T,))
    for j in range(T):
        opt_index_1 = int(optimal_state_num[j])
        opt_state_process[j] = state_[opt_index_1, j]

    opt_state_process = np.hstack([opt_state_process, state_end])

    opt_outflow_process = np.zeros(shape=(T-1,))
    for j in range(T-1):
        opt_index_2 = int(optimal_state_num[j+1])
        opt_outflow_process[j] = optimal_outflow[opt_index_2, j]

    outflow_end = optimal_outflow[0, -1]
    opt_outflow_process = np.hstack([opt_outflow_process, outflow_end])

    return opt_state_process, opt_outflow_process
