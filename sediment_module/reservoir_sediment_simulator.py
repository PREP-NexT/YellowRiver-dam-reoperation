import numpy as np
import utils.two_curves as tc


class SedimentOperationSimulator:
    def __init__(self, node_id, node_type, initial_sediment_vol, res_params, sed_params):
        self.node_id = node_id
        self.node_type = node_type
        self.current_sediment_vol = initial_sediment_vol

        self.res_params = res_params[node_id]
        self.sed_params = sed_params.get(node_id, {})

        self.bed_density = self.sed_params.get('dry_density', 1.2e8)

        if self.node_type == 'OPT_RES':
            self.sluice_limit_level = self.res_params['Z_sluice_limit']
            self.flush_limit_level = self.res_params['Z_flush_limit']
            self.psi_flush = self.sed_params.get('psi_flush', 650)
            self.energy_slope = self.sed_params.get('energy_slope', 5e-4)
            self.b_flush = self.sed_params.get('b_flush', 12.8)

        elif self.node_type == 'ROR_RES':
            self.te_ror = self.sed_params['reservoir_te']

    def get_effective_capacity(self, water_level):
        """Water volume above the sediment deposit, in 10^8 m3."""
        original_cap = tc.V_L1_curve(water_level, self.node_id)
        effective_storage = max(0, original_cap - self.current_sediment_vol)
        return effective_storage

    def _brune_te(self, storage, inflow):
        annual_inflow = self.res_params.get(
            'Annual_inflow_mean',
            inflow * 365.0 * 24.0 * 3600.0 / 1e8
        )

        ci = storage / annual_inflow
        te = (8.5e-5 + ci ** 1.1) / (8.5e-3 + ci ** 1.1)
        return np.clip(te, 0.0, 1.0)

    def _churchill_te(self, storage, inflow, q_out):
        L = self.res_params['reservoir_length']
        V_m3 = storage * 1e8

        q_char = max(0.5 * (inflow + q_out), 1e-6)
        SI = (V_m3 ** 2) / (q_char ** 2 * L)

        if SI <= 2.6e4:
            te = 0.0
        elif SI <= 6e4:
            te = -1.1 + 0.25 * np.log10(SI)
        else:
            te = (-20.0 + 0.95 * (SI ** 0.63)) / (7500.0 + SI ** 0.63)

        return np.clip(te, 0.0, 1.0)

    def calculate_step_sediment(self, inflow, sediment_in_conc, level_start, level_end,
                                q_out, days, is_flood_season):
        """Compute outlet concentration, deposition change, export and operating mode."""
        dt = days * 24 * 3600
        mass_in = inflow * sediment_in_conc * dt / 1000.0

        if self.node_type == 'ROR_RES':
            mass_out = mass_in * (1 - self.te_ror)
            delta_mass = mass_in - mass_out
            delta_vol = delta_mass / self.bed_density
            out_conc = (mass_out * 1000) / (q_out * dt + 1e-9) if q_out > 1e-6 else 0.0
            return out_conc, delta_vol, mass_out, 'ror_pass'

        avg_level = (level_start + level_end) / 2.0

        v1 = self.get_effective_capacity(level_start)
        v2 = self.get_effective_capacity(level_end)
        storage_mean = (v1 + v2) / 2.0

        mode = 'normal'
        q_flush_threshold = self.res_params['Q_flush_threshold']

        if is_flood_season and avg_level < self.sluice_limit_level:
            mode = 'sluicing'
        if is_flood_season and avg_level < self.flush_limit_level and q_out >= q_flush_threshold:
            mode = 'flushing'

        if mode == 'flushing':
            q_safe = max(q_out, 1e-6)
            B_width = self.b_flush * (q_safe ** 0.5)
            transport_capacity = self.psi_flush * (q_safe ** 1.6) * (self.energy_slope ** 1.2) / (B_width ** 0.6)
            mass_out = mass_in + transport_capacity * dt
        elif mode == 'sluicing':
            churchill_te = self._churchill_te(storage_mean, inflow, q_out)
            mass_out = mass_in * (1 - churchill_te)
        else:
            brune_te = self._brune_te(storage_mean, inflow)
            mass_out = mass_in * (1 - brune_te)

        delta_mass = mass_in - mass_out
        if delta_mass < 0 and abs(delta_mass) > self.current_sediment_vol * self.bed_density:
            delta_mass = -self.current_sediment_vol * self.bed_density
            mass_out = mass_in - delta_mass

        delta_vol = delta_mass / self.bed_density
        out_conc = (mass_out * 1000) / (q_out * dt + 1e-9) if q_out > 1e-6 else 0.0

        return out_conc, delta_vol, mass_out, mode

    def update_state(self, delta_vol):
        self.current_sediment_vol += delta_vol
