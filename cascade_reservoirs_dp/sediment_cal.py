import numpy as np
from utils import two_curves as tc
from config import SED_WITHDRAWAL_FACTOR

_NUM_ETAS = 100
_ETA_ARRAY = np.linspace(1e-3, 1.0, _NUM_ETAS)
_ETA_TERM_F = np.sqrt(_ETA_ARRAY - _ETA_ARRAY ** 2) + np.arcsin(np.sqrt(_ETA_ARRAY))
_ETA_TERM_EXP = np.arctan(np.sqrt(1.0 / _ETA_ARRAY - 1.0))


def _calc_N_vec(g, c_n, C, omega_s, kappa_m, V_star):
    """Numerically integrate the vertical profile (S26)."""
    s = np.sqrt(g) / (c_n * C)

    f_eta = 1.0 - (3 * np.pi * s[:, None]) / 8.0 + (s[:, None] / 8.0) * _ETA_TERM_F[None, :]
    Z = 5.33 * omega_s / (kappa_m * V_star + 1e-8)
    val = Z[:, None] * _ETA_TERM_EXP[None, :]
    integrand = f_eta * np.exp(np.clip(val, -50, 50))

    return np.trapezoid(integrand, _ETA_ARRAY, axis=1)


def channel_sediment_cal(q_in_arr, mass_in_arr, q_out_arr, days, is_flood_season, node_id, topology, sed_params_dict,
                         q_withdraw_arr=0.0):
    """Route sediment mass (t) for candidate transitions in a month."""
    dt = days * 24 * 3600
    attr = topology[node_id]
    sed_params = sed_params_dict.get(node_id, {})

    x = attr.get('Distance_km', 10.0) * 1000.0
    J = sed_params.get('J', 0.0003)
    d50 = sed_params.get('d50', 0.02)
    D50 = sed_params.get('D50', 0.08e-3)

    g = 9.81
    r = 1000.0
    rs = sed_params.get('rs', 2650.0)
    k0 = 0.4
    w0 = sed_params.get('w0', 0.003)
    q_threshold = sed_params.get('q_threshold', 800.0)

    Q_in = np.maximum(q_in_arr, 0.1)
    Q_out = np.maximum(q_out_arr, 0.1)
    Q_reach = np.maximum((Q_in + Q_out) / 2.0, 0.1)

    cond_flood = is_flood_season | (Q_reach > q_threshold)

    K_cap = np.where(cond_flood, sed_params.get('K_cap_f', 1.0), sed_params.get('K_cap_nf', 1.0))
    K_rec_dep = np.where(cond_flood, sed_params.get('K_rec_dep_f', 0.25), sed_params.get('K_rec_dep_nf', 0.25))
    K_rec_scour = np.where(cond_flood, sed_params.get('K_rec_scour_f', 0.05), sed_params.get('K_rec_scour_nf', 0.05))
    K_b = np.where(cond_flood, sed_params.get('K_b_f', 8.0), sed_params.get('K_b_nf', 8.0))

    B_effective = K_b * (Q_reach ** 0.5)
    V = 0.4 * (Q_reach ** 0.25)
    h = Q_reach / (B_effective * V)
    q = Q_reach / B_effective
    C = V / (h * J) ** 0.5

    S_in = np.where(Q_in > 0.1, (mass_in_arr * 1000.0) / (Q_in * dt), 0.001)
    S_in_safe = np.maximum(S_in, 1e-4)

    S_opt = np.minimum(S_in_safe, 200.0)
    for _ in range(20):
        Sv = S_opt / rs
        k = k0 * (1 - 4.2 * (0.365 - Sv) * Sv ** 0.5)
        base_term = np.maximum(1 - Sv / 2.25 / (d50 ** 0.5), 1e-6)
        ws = w0 * (1 - 1.25 * Sv) * (base_term ** 3.5)

        rm = r + (rs - r) / rs * S_opt
        denominator = np.maximum(k * g * h * ws * (rs - rm) / rm, 1e-6)
        term = np.maximum((np.log(h / 6 / D50) * (0.0022 + Sv) * V ** 3) / denominator, 1e-6)
        # The factor 2.5 is fixed during calibration and routing (S16).
        S_cap = np.clip(K_cap * 2.5 * (term ** 0.62), 0.001, 200.0)

        converged = (np.abs(S_cap - S_opt) / (S_cap + 1e-6)) <= 0.01
        S_opt = np.where(converged, S_cap, 0.5 * S_opt + 0.5 * S_cap)

        if np.all(converged):
            break

    Sv = S_opt / rs
    km = k0 * (1 - 4.2 * (0.365 - Sv) * Sv ** 0.5)
    base_term = np.maximum(1 - Sv / 2.25 / (d50 ** 0.5), 1e-6)
    ws = w0 * (1 - 1.25 * Sv) * (base_term ** 3.5)

    V_opt = V * g ** 0.5 / C
    c_n = 0.15 - 0.63 * (0.365 - Sv) * Sv ** 0.5
    N_val = _calc_N_vec(g, c_n, C, ws, km, V_opt)

    a_opt = np.exp(np.clip(8.21 * ws / km / V_opt, -50, 50)) / (N_val + 1e-6)
    S_ratio_base = np.clip(S_in_safe / (S_opt + 1e-6), 0.1, 10.0)
    fs = np.maximum(S_ratio_base ** (0.1 / (np.arctan(S_ratio_base) + 1e-6)), 1e-3)

    decay_power_dep = np.clip(-K_rec_dep * a_opt * fs * ws * x / q, -100, 0)
    S_out_dep = S_opt / fs + (S_in_safe - S_opt / fs) * np.exp(decay_power_dep)

    decay_power_scour = np.clip(-K_rec_scour * w0 * x / q, -100, 0)
    S_out_scour = S_opt + (S_in_safe - S_opt) * np.exp(decay_power_scour)

    S_out = np.where(S_in_safe >= S_opt, S_out_dep, S_out_scour)
    S_out = np.maximum(S_out, 0.001)

    mass_out_arr = S_out * Q_out * dt / 1000.0
    mass_withdraw_arr = SED_WITHDRAWAL_FACTOR * S_in * np.maximum(q_withdraw_arr, 0.0) * dt / 1000.0

    max_erosion_capacity = sed_params.get('max_erosion_capacity', np.inf)
    if np.isnan(max_erosion_capacity):
        max_erosion_capacity = np.inf

    delta_mass_raw = mass_in_arr - mass_out_arr - mass_withdraw_arr
    erosion_raw = np.maximum(-delta_mass_raw, 0.0)
    erosion_limited = np.minimum(erosion_raw, max_erosion_capacity)

    delta_mass_limited = np.where(delta_mass_raw < 0, -erosion_limited, delta_mass_raw)

    mass_out_arr = mass_in_arr - mass_withdraw_arr - delta_mass_limited
    mass_out_arr = np.maximum(mass_out_arr, 0.0)

    return mass_out_arr


def reservoir_sediment_cal(node_id, node_type, c_s, n_s, q_out_est, current_inflow, current_sed_mass,
                           sed_vol_start, dt, is_flood_season, res_params_dict, sed_params_dict):
    """Evaluate pass-through, normal, sluicing and flushing releases."""
    res_params = res_params_dict.get(node_id, {})
    sed_params = sed_params_dict.get(node_id, {})

    M = len(current_inflow) if isinstance(current_inflow, np.ndarray) else 1

    if node_type == 'ROR_RES':
        te_ror = sed_params['reservoir_te']
        mass_out = current_sed_mass * (1.0 - te_ror)
        mode_tags = np.full(M, 'ror_pass', dtype='<U10')

    elif node_type == 'OPT_RES':
        avg_level = (c_s + n_s) / 2.0
        flush_limit = res_params.get('Z_flush_limit', 0)
        sluice_limit = res_params.get('Z_sluice_limit', 0)
        q_flush_threshold = res_params.get('Q_flush_threshold', 1000.0)
        psi_flush = sed_params.get('psi_flush', 650)
        energy_slope = sed_params.get('energy_slope', 5e-4)
        b_flush = sed_params.get('b_flush', 12.8)

        cond_flush = is_flood_season & (avg_level < flush_limit) & (q_out_est >= q_flush_threshold)

        cond_sluice = is_flood_season & (~cond_flush) & (avg_level < sluice_limit)

        mode_tags = np.full(M, 'normal', dtype='<U10')
        mode_tags[cond_flush] = 'flushing'
        mode_tags[cond_sluice] = 'sluicing'

        v1_real = tc.V_L1_curve(c_s, node_id, sed_vol_start)
        v2_real = tc.V_L1_curve(n_s, node_id, sed_vol_start)
        storage_mean = (v1_real + v2_real) / 2.0

        annual_inflow = res_params.get('Annual_inflow_mean', current_inflow * 365.0 * 24.0 * 3600.0 / 1e8)
        ci = storage_mean / (annual_inflow + 1e-9)
        brune_te = (8.5e-5 + ci ** 1.1) / (8.5e-3 + ci ** 1.1)
        brune_te = np.clip(brune_te, 0.0, 1.0)

        L = res_params.get('reservoir_length', 100000.0)
        V_m3 = storage_mean * 1e8
        q_char = np.maximum(0.5 * (current_inflow + q_out_est), 1e-6)
        SI = (V_m3 ** 2) / (q_char ** 2 * L)

        te_mid = -1.1 + 0.25 * np.log10(np.maximum(SI, 1e-9))
        te_high = (-20.0 + 0.95 * (SI ** 0.63)) / (7500.0 + SI ** 0.63)

        churchill_te = np.where(
            SI <= 2.6e4, 0.0,
            np.where(SI <= 6e4, te_mid, te_high)
        )

        churchill_te = np.clip(churchill_te, 0.0, 1.0)

        q_safe = np.maximum(q_out_est, 1e-6)
        B_width = b_flush * (q_safe ** 0.5)
        transport_capacity = psi_flush * (q_safe ** 1.6) * (energy_slope ** 1.2) / (B_width ** 0.6)
        mass_out_flush = current_sed_mass + transport_capacity * dt

        mass_out = np.where(
            cond_flush, mass_out_flush,
            np.where(cond_sluice, current_sed_mass * (1 - churchill_te),
                     current_sed_mass * (1 - brune_te))
        )

    else:
        mass_out = np.copy(current_sed_mass)
        mode_tags = np.full(M, 'normal', dtype='<U10')

    dry_density = sed_params.get('dry_density', 1.2e8)
    current_sed_tons = sed_vol_start * dry_density
    max_possible_out = current_sed_mass + current_sed_tons
    mass_out = np.minimum(mass_out, max_possible_out)

    current_out_conc = (mass_out * 1000.0) / (np.maximum(q_out_est, 1e-6) * dt)

    return mass_out, current_out_conc, mode_tags
