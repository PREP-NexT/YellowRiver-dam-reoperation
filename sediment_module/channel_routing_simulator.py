import numpy as np
from config import SED_WITHDRAWAL_FACTOR


class ChannelRoutingSimulator:
    _NUM_ETAS = 100
    _ETA_ARRAY = np.linspace(1e-3, 1.0, _NUM_ETAS)
    _ETA_TERM_F = np.sqrt(_ETA_ARRAY - _ETA_ARRAY ** 2) + np.arcsin(np.sqrt(_ETA_ARRAY))
    _ETA_TERM_EXP = np.arctan(np.sqrt(1.0 / _ETA_ARRAY - 1.0))

    def __init__(self, node_id, topology, sed_params):
        self.node_id = node_id
        self.attr = topology[node_id]
        self.sed_params = sed_params.get(node_id, {})

        self.x = self.attr.get('Distance_km', 10.0) * 1000.0
        self.J = self.sed_params.get('J', 0.0003)
        self.d50 = self.sed_params.get('d50', 0.02)
        self.D50 = self.sed_params.get('D50', 0.08e-3)

        self.K_cap_f = self.sed_params.get('K_cap_f', 1.0)
        self.K_rec_dep_f = self.sed_params.get('K_rec_dep_f', 0.25)
        self.K_rec_scour_f = self.sed_params.get('K_rec_scour_f', 0.05)
        self.K_b_f = self.sed_params.get('K_b_f', 8.0)

        self.K_cap_nf = self.sed_params.get('K_cap_nf', 1.0)
        self.K_rec_dep_nf = self.sed_params.get('K_rec_dep_nf', 0.25)
        self.K_rec_scour_nf = self.sed_params.get('K_rec_scour_nf', 0.05)
        self.K_b_nf = self.sed_params.get('K_b_nf', 8.0)

        self.g = 9.81
        self.r = 1000.0
        self.rs = self.sed_params.get('rs', 2650.0)
        self.k0 = 0.4
        self.w0 = self.sed_params.get('w0', 0.003)

        self.channel_sed_conc = self.sed_params.get('channel_sed_conc', 0.0)

        self.channel_bed_erosion = 0.0

    def _calc_N(self, g, c_n, C, omega_s, kappa_m, V_star):
        s = np.sqrt(g) / (c_n * C)
        f_eta = 1 - (3 * np.pi * s) / 8 + (s / 8) * self._ETA_TERM_F
        Z = 5.33 * omega_s / (kappa_m * V_star + 1e-8)
        val = Z * self._ETA_TERM_EXP
        integrand = f_eta * np.exp(np.clip(val, -50, 50))
        return np.trapezoid(integrand, self._ETA_ARRAY)

    def _sediment_carrying_capacity(self, r, S, rs, d50, D50, h, V, g, k0, w0, K_cap):
        S = min(S, 200.0)
        for _ in range(50):
            Sv = S / rs
            k = k0 * (1 - 4.2 * (0.365 - Sv) * Sv ** 0.5)
            base_term = 1 - Sv / 2.25 / (d50 ** 0.5)
            base_term = base_term if base_term > 1e-6 else 1e-6
            ws = w0 * (1 - 1.25 * Sv) * (base_term) ** 3.5

            rm = r + (rs - r) / rs * S
            denominator = k * g * h * ws * (rs - rm) / rm
            if denominator <= 0:
                return 0.001

            term = (np.log(h / 6 / D50) * (0.0022 + Sv) * V ** 3) / denominator
            if term <= 0:
                return 0.001

            # Fixed empirical coefficient in the carrying capacity (S16).
            S_cap = K_cap * 2.5 * (term ** 0.62)
            S_cap = min(S_cap, 200.0)

            if abs(S_cap - S) / (S_cap + 1e-6) <= 0.01:
                return S_cap
            S = S_cap
        return S

    def _sediment_concentration_out(self, S_in, S_opt, g, rs, k0, w0, d50, V, C, x, q, K_rec_dep, K_rec_scour):
        S_in_safe = max(S_in, 1e-4)
        Sv = S_opt / rs
        km = k0 * (1 - 4.2 * (0.365 - Sv) * Sv ** 0.5)

        base_term = 1 - Sv / 2.25 / (d50 ** 0.5)
        base_term = base_term if base_term > 1e-6 else 1e-6
        ws = w0 * (1 - 1.25 * Sv) * (base_term) ** 3.5

        if S_in_safe >= S_opt:
            V_opt = V * g ** 0.5 / C
            c_n = 0.15 - 0.63 * (0.365 - Sv) * Sv ** 0.5
            N = self._calc_N(g, c_n, C, ws, km, V_opt)

            a_opt = np.exp(np.clip(8.21 * ws / km / V_opt, -50, 50)) / (N + 1e-6)
            S_ratio_base = np.clip(S_in_safe / (S_opt + 1e-6), 0.1, 10.0)
            fs = S_ratio_base ** (0.1 / (np.arctan(S_ratio_base) + 1e-6))
            fs = max(fs, 1e-3)

            decay_power = np.clip(-K_rec_dep * a_opt * fs * ws * x / q, -100, 0)
            S_out = S_opt / fs + (S_in_safe - S_opt / fs) * np.exp(decay_power)
        else:
            decay_power = np.clip(-K_rec_scour * w0 * x / q, -100, 0)
            S_out = S_opt + (S_in_safe - S_opt) * np.exp(decay_power)

        return max(S_out, 0.001)

    def route_water_and_sediment(self, q_up_out, mass_up_out, q_zone, q_zone_sed_mass,
                                 q_withdraw, days, is_flood_season):
        """Return flow, exported sedimentmass, sediment concentration, sediment carrying capacity, and net deposition."""
        dt = days * 24 * 3600

        Q_in = q_up_out + q_zone
        Q_out = max(0.1, Q_in - q_withdraw)
        Q_reach = (Q_in + Q_out) / 2.0
        if Q_reach <= 0.1:
            Q_reach = 0.1

        q_threshold = self.sed_params.get('q_threshold', 800.0)

        if is_flood_season or Q_reach > q_threshold:
            K_cap = self.K_cap_f
            K_rec_dep = self.K_rec_dep_f
            K_rec_scour = self.K_rec_scour_f
            K_b = self.K_b_f
        else:
            K_cap = self.K_cap_nf
            K_rec_dep = self.K_rec_dep_nf
            K_rec_scour = self.K_rec_scour_nf
            K_b = self.K_b_nf

        local_sed_mass = q_zone * self.channel_sed_conc * dt / 1000.0
        total_mass_in = mass_up_out + q_zone_sed_mass + local_sed_mass

        if Q_in > 0.1 and total_mass_in > 0:
            S_in = (total_mass_in * 1000.0) / (Q_in * dt)
        else:
            S_in = 0.001

        B_effective = K_b * (Q_reach ** 0.5)
        V = 0.4 * (Q_reach ** 0.25)
        h = Q_reach / (B_effective * V)
        q = Q_reach / B_effective
        C = V / (h * self.J) ** 0.5

        S_opt = self._sediment_carrying_capacity(
            self.r, max(S_in, 0.1), self.rs, self.d50, self.D50,
            h, V, self.g, self.k0, self.w0, K_cap
        )

        S_out = self._sediment_concentration_out(
            S_in, S_opt, self.g, self.rs, self.k0, self.w0, self.d50,
            V, C, self.x, q, K_rec_dep, K_rec_scour
        )

        mass_down_in = S_out * Q_out * dt / 1000.0

        mass_withdraw = SED_WITHDRAWAL_FACTOR * S_in * q_withdraw * dt / 1000.0

        delta_mass_raw = total_mass_in - mass_down_in - mass_withdraw

        max_erosion_capacity = self.sed_params.get('max_erosion_capacity', np.inf)
        if np.isnan(max_erosion_capacity):
            max_erosion_capacity = np.inf

        if delta_mass_raw < 0:
            erosion_raw = -delta_mass_raw
            erosion_limited = min(erosion_raw, max_erosion_capacity)
            delta_mass = -erosion_limited

            mass_down_in = total_mass_in - mass_withdraw - delta_mass
            S_out = (mass_down_in * 1000.0) / (Q_out * dt)
        else:
            delta_mass = delta_mass_raw

        self.channel_bed_erosion += delta_mass

        return Q_out, mass_down_in, S_out, S_opt, delta_mass
