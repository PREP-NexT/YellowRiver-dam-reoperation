import numpy as np
import pandas as pd
from sediment_module.reservoir_sediment_simulator import SedimentOperationSimulator
from sediment_module.channel_routing_simulator import ChannelRoutingSimulator
from config import (ECO_FLOW_BASE_DEFAULT, INTERVALS_PER_YEAR, FLOOD_SEASON_START, FLOOD_SEASON_END,
                    SED_WITHDRAWAL_FACTOR)


def simulate_full_network(topology, cascade_nodes, trajectories, boundaries,
                          res_params, sed_params, sys_params):
    """Simulate monthly operations with explicit sediment updates."""
    T = sys_params['T']
    days = sys_params['days']
    dt = days * 24 * 3600
    eco_flow = ECO_FLOW_BASE_DEFAULT

    reservoirs = {}
    channels = {}
    records = {}

    for node_id in cascade_nodes:
        node_type = topology[node_id]['Type']

        if node_type in ['OPT_RES', 'ROR_RES']:
            initial_sediment_vol = float(res_params[node_id].get('Initial_Sediment_Vol', 0.0))
            if initial_sediment_vol < 0:
                raise ValueError(f"{node_id} Initial_Sediment_Vol must be non-negative.")

            reservoirs[node_id] = SedimentOperationSimulator(
                node_id, node_type, initial_sediment_vol, res_params, sed_params)

            records[node_id] = {
                'Inflow': np.zeros(T),
                'In_Sed_Conc': np.zeros(T),
                'Level': np.zeros(T + 1),
                'Sediment_Vol': np.zeros(T + 1),
                'Effective_Storage': np.zeros(T + 1),
                'Outflow': np.zeros(T),
                'Out_Sed_Conc': np.zeros(T),
                'Mode': []
            }

            z0 = trajectories[node_id][0] if node_id in trajectories else res_params[node_id]['Z_initial']
            records[node_id]['Level'][0] = z0
            records[node_id]['Sediment_Vol'][0] = initial_sediment_vol

            records[node_id]['Effective_Storage'][0] = reservoirs[node_id].get_effective_capacity(z0)

        elif node_type == 'REACH':
            channels[node_id] = ChannelRoutingSimulator(node_id, topology, sed_params)
            records[node_id] = {
                'Inflow': np.zeros(T),
                'In_Sed_Conc': np.zeros(T),
                'Outflow': np.zeros(T),
                'Out_Sed_Conc': np.zeros(T),
                'Out_Sed_Mass': np.zeros(T),
                'S_opt': np.zeros(T),
                'Erosion_Deposition': np.zeros(T)
            }

        elif node_type == 'SINK':
            records[node_id] = {
                'Inflow': np.zeros(T),
                'In_Sed_Mass': np.zeros(T)
            }

    for t in range(T):
        is_flood_season = FLOOD_SEASON_START <= (t % INTERVALS_PER_YEAR) <= FLOOD_SEASON_END

        current_flows = {node: 0.0 for node in topology.keys()}
        current_masses = {node: 0.0 for node in topology.keys()}

        for node_id in cascade_nodes:
            attr = topology[node_id]
            node_type = attr['Type']
            downstream_node = attr.get('Downstream')

            ext_flow = boundaries.get(node_id, {}).get('Flow_m3s', np.zeros(T))[t]
            ext_conc = boundaries.get(node_id, {}).get('Sed_kg_m3', np.zeros(T))[t]
            ext_mass = ext_flow * ext_conc * dt / 1000.0

            node_q_in = current_flows[node_id] + ext_flow
            node_mass_in = current_masses[node_id] + ext_mass
            node_conc_in = (node_mass_in * 1000.0) / (node_q_in * dt + 1e-9) if node_q_in > 1e-6 else 0.0

            q_out = 0.0
            mass_out = 0.0

            if node_type in ['OPT_RES', 'ROR_RES']:
                res = reservoirs[node_id]
                rec = records[node_id]
                rec['Inflow'][t] = node_q_in
                rec['In_Sed_Conc'][t] = node_conc_in

                z_start = rec['Level'][t]
                z_end = trajectories[node_id][t + 1] if node_id in trajectories else z_start

                if node_type == 'OPT_RES':
                    # Reservoir release and sediment release are implicitly coupled, as water release determines sediment transport,
                    # while sediment-induced storage changes affect water release. To avoid solving this implicit coupling within
                    # each time step, the forward simulation adopts an explicit approximation using the beginning-of-period sediment
                    # state for both storage estimates. The sediment state is subsequently updated for the next time step.
                    c_v = res.get_effective_capacity(z_start)
                    n_v = res.get_effective_capacity(z_end)
                    q_out = max(0, (c_v + node_q_in * dt / 1e8 - n_v) * 1e8 / dt)
                else:
                    q_out = node_q_in

                s_out_conc, delta_vol, mass_out, mode = res.calculate_step_sediment(
                    node_q_in, node_conc_in, z_start, z_end, q_out, days, is_flood_season
                )
                res.update_state(delta_vol)
                eff_storage_next = res.get_effective_capacity(z_end)

                rec['Level'][t + 1] = z_end
                rec['Sediment_Vol'][t + 1] = res.current_sediment_vol
                rec['Effective_Storage'][t + 1] = eff_storage_next
                rec['Outflow'][t] = q_out
                rec['Out_Sed_Conc'][t] = s_out_conc
                rec['Mode'].append(mode)

            elif node_type == 'REACH':
                q_withdraw = boundaries.get(node_id, {}).get('Withdraw_m3s', np.zeros(T))[t]
                actual_withdraw = min(q_withdraw, max(0, node_q_in - eco_flow))

                q_out, mass_out, s_out, s_opt, delta_mass = channels[node_id].route_water_and_sediment(
                    q_up_out=current_flows[node_id],
                    mass_up_out=current_masses[node_id],
                    q_zone=ext_flow,
                    q_zone_sed_mass=ext_mass,
                    q_withdraw=actual_withdraw,
                    days=days,
                    is_flood_season=is_flood_season
                )

                rec = records[node_id]
                rec['Inflow'][t] = node_q_in
                rec['In_Sed_Conc'][t] = node_conc_in
                rec['Outflow'][t] = q_out
                rec['Out_Sed_Conc'][t] = s_out
                rec['Out_Sed_Mass'][t] = mass_out
                rec['S_opt'][t] = s_opt
                rec['Erosion_Deposition'][t] = delta_mass

            elif node_type == 'SOURCE':
                q_out = node_q_in
                mass_out = node_mass_in

            elif node_type == 'SINK':
                q_out = node_q_in
                mass_out = node_mass_in
                if node_id in records:
                    records[node_id]['Inflow'][t] = node_q_in
                    records[node_id]['In_Sed_Mass'][t] = node_mass_in

            elif node_type == 'JUNCTION':
                q_withdraw = boundaries.get(node_id, {}).get('Withdraw_m3s', np.zeros(T))[t]
                actual_withdraw = min(q_withdraw, max(0, node_q_in - eco_flow))
                q_out = node_q_in - actual_withdraw
                withdraw_ratio = actual_withdraw / (node_q_in + 1e-9)
                mass_withdraw = node_mass_in * SED_WITHDRAWAL_FACTOR * withdraw_ratio
                mass_out = max(node_mass_in - mass_withdraw, 0.0)

            if downstream_node and downstream_node in current_flows:
                current_flows[downstream_node] += q_out
                current_masses[downstream_node] += mass_out

    pure_sed_vols = {}
    network_dfs = {}

    for node_id, rec in records.items():
        node_type = topology[node_id]['Type']

        if node_type == 'REACH':
            df = pd.DataFrame({
                'Inflow': rec['Inflow'],
                'In_Sed_Conc': rec['In_Sed_Conc'],
                'Outflow': rec['Outflow'],
                'Out_Sed_Conc': rec['Out_Sed_Conc'],
                'Out_Sed_Mass': rec['Out_Sed_Mass'],
                'S_opt': rec['S_opt'],
                'Erosion_Deposition': rec['Erosion_Deposition']
            })
            network_dfs[node_id] = df

            cumulative_erosion = np.zeros(T + 1)
            cumulative_erosion[1:] = np.cumsum(rec['Erosion_Deposition'])

            pure_sed_vols[node_id] = cumulative_erosion

        elif node_type == 'SINK':
            df = pd.DataFrame({
                'Inflow': rec['Inflow'],
                'In_Sed_Mass': rec['In_Sed_Mass']
            })
            network_dfs[node_id] = df

        else:
            inflow_padded = np.append(rec['Inflow'], 0.0)
            in_conc_padded = np.append(rec['In_Sed_Conc'], 0.0)
            outflow_padded = np.append(rec['Outflow'], 0.0)
            out_conc_padded = np.append(rec['Out_Sed_Conc'], 0.0)
            mode_padded = rec['Mode'] + ['End']

            df = pd.DataFrame({
                'Inflow': inflow_padded,
                'In_Sed_Conc': in_conc_padded,
                'Level': rec['Level'],
                'Effective_Storage': rec['Effective_Storage'],
                'Sediment_Vol': rec['Sediment_Vol'],
                'Outflow': outflow_padded,
                'Out_Sed_Conc': out_conc_padded,
                'Mode': mode_padded
            })
            network_dfs[node_id] = df
            pure_sed_vols[node_id] = rec['Sediment_Vol']

    return network_dfs, pure_sed_vols
