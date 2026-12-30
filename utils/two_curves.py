import numpy as np

CURVES = {}


def init_curves(loaded_curve_dict):
    global CURVES
    CURVES = loaded_curve_dict


def V_L1_curve(water_level, node_id, sed_vol=0.0):
    """Convert elevation (m) to water volume (10^8 m3) after sediment deposition."""
    data = CURVES.get(node_id)
    if data is None:
        raise ValueError(f"Missing storage curve for {node_id}")

    z_pts = data['Z_pts']
    v_pts = data['V_pts']

    orig_v = np.interp(water_level, z_pts, v_pts)

    return np.maximum(0.0, orig_v - sed_vol)


def reverse_V_L1_curve(eff_capacity, node_id, sed_vol=0.0):
    """Invert the sediment-adjusted storage curve (Eq. 3)."""
    data = CURVES[node_id]
    return np.interp(eff_capacity + sed_vol, data['V_pts'], data['Z_pts'])


def Q_L2_curve(q_out, node_id):
    """Interpolate tailwater elevation at the total release."""
    data = CURVES.get(node_id)
    if data is None or 'Q_pts' not in data:
        raise ValueError(f"Missing tailwater curve for {node_id}")

    q_pts = data['Q_pts']
    ztail_pts = data['Ztail_pts']

    tailwater_level = np.interp(q_out, q_pts, ztail_pts)
    return tailwater_level
