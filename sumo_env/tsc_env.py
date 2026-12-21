'''
@Author: WANG Maonan
@Date: 2024-03-22 20:18:08
@Description: Initialize TSC environment from TSHub
@LastEditTime: 2024-03-22 23:19:16
'''
import gymnasium as gym

from typing import List, Dict
from tshub.tshub_env.tshub_env import TshubEnvironment

class TSCEnvironment(gym.Env):
    """Thin Gym adapter around TransSimHub's TshubEnvironment for traffic signal control."""

    def __init__(self, sumo_cfg:str, num_seconds:int, tls_ids:List[str], tls_action_type:str, use_gui:bool=False) -> None:
        """Create a TshubEnvironment configured for vehicle waiting times and traffic lights.

        Requires: sumo_cfg is a path to a .sumocfg file; num_seconds > 0; tls_ids is a non-empty list
                  of signal IDs; tls_action_type is supported by TSHub; SUMO/TSHub is installed.
        Effects: constructs self.tsc_env (uses libsumo when use_gui is False).
        Returns: None.
        Raises: Exception if TshubEnvironment initialization fails.
        """
        super().__init__()

        self.tsc_env = TshubEnvironment(
            sumo_cfg=sumo_cfg,
            is_aircraft_builder_initialized=False, 
            is_vehicle_builder_initialized=True,  # Needed to read vehicle waiting times for reward
            is_traffic_light_builder_initialized=True,
            is_person_builder_initialized=False,  # Pedestrian state not needed
            is_map_builder_initialized=False,  # Map geometry not needed
            tls_ids=tls_ids, 
            num_seconds=num_seconds,
            tls_action_type=tls_action_type,
            use_gui=use_gui,
            is_libsumo=(not use_gui),  # Use libsumo in headless mode
        )

    def reset(self):
        """Reset the underlying TSHub simulation and return raw state infos.

        Requires: self.tsc_env is initialized with valid SUMO config/net/route paths.
        Effects: restarts the SUMO/TSHub simulation.
        Returns: raw state dictionary from TshubEnvironment.reset().
        Raises: Exception if SUMO fails to start or reset.
        """
        state_infos = self.tsc_env.reset()
        return state_infos
        
    def step(self, action:Dict[str, Dict[str, int]]):
        """Advance the simulation by one step using the given traffic-light action dict.

        Requires: reset() has been called; action maps each controlled tls_id to its action.
        Effects: steps self.tsc_env forward with {'tls': action}.
        Returns: (states, rewards, truncated, dones, infos) with truncated equal to dones.
        Raises: Exception if the simulation step fails.
        """
        action = {'tls': action}  # Control traffic lights only
        states, rewards, infos, dones = self.tsc_env.step(action)
        truncated = dones

        return states, rewards, truncated, dones, infos
    
    def close(self) -> None:
        """Close the underlying TSHub/SUMO simulation.

        Requires: nothing.
        Effects: shuts down the active simulation process/connection.
        Returns: None.
        Raises: Exception if closing the simulation fails.
        """
        self.tsc_env._close_simulation()
