import numpy as np
from utils import two_curves as tc
from config import MAX_TURBINE_CONC_DEFAULT


def electricity_cal(c_s, n_s, inflow, node_id, days, params,
                    sed_vol_start=0.0, sed_vol_end=0.0, current_sed_conc=0.0, mode='normal', node_type='OPT_RES',
                    return_turbine=False):
    """Return energy (kWh), release and optional hydropower turbine discharge (m3/s)."""
    dt = 3600 * 24 * days

    A = params['A']
    q_e_max = params['q_e_max']
    P_max = params['P_max']
    Z_intake = params['Z_intake']
    H_fixed = params['Head']

    # Run-of-river plants are represented as pass-through nodes with fixed hydraulic heads (Eqs. S9-S10).
    # Their hydropower generation is determined only by available discharge and turbine capacity.
    if node_type == 'ROR_RES':
        q_out = np.maximum(inflow, 0.0)
        q_e = np.minimum(q_out, q_e_max)

        P = A * q_e * H_fixed
        P = np.minimum(P, P_max)
        E = P * 24.0 * days

        return (E, q_out, q_e) if return_turbine else (E, q_out)

    c_V = tc.V_L1_curve(c_s, node_id, sed_vol=sed_vol_start)
    n_V = tc.V_L1_curve(n_s, node_id, sed_vol=sed_vol_end)
    q_out = (c_V - n_V) * 1e8 / dt + inflow

    # For regulating reservoirs, turbine availability depends on intake accessibility, sediment concentration and sediment operation mode.
    # Turbine shutdown restricts generation while allowing water and sediment releases through non-generating outlets.
    v_intake = tc.V_L1_curve(Z_intake, node_id, sed_vol=0.0)
    is_intake_blocked = sed_vol_start >= v_intake

    is_abrasion_risk = current_sed_conc > MAX_TURBINE_CONC_DEFAULT

    is_flushing = (mode == 'flushing')

    cannot_generate = is_intake_blocked | is_abrasion_risk | is_flushing
    q_e_normal = np.maximum(np.minimum(q_out, q_e_max), 0.0)
    q_e = np.where(cannot_generate, 0.0, q_e_normal)

    L_upper = (c_s + n_s) / 2.0
    L_lower = tc.Q_L2_curve(q_out, node_id)
    dH = np.maximum(L_upper - L_lower, 0.0)

    P_real = np.minimum(A * q_e * dH, P_max)
    E = P_real * 24 * days

    return (E, q_out, q_e) if return_turbine else (E, q_out)
