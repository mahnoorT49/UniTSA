'''
@Author: WANG Maonan
@Date: 2023-09-14 13:48:19
@Description: Create Traffic Signal Control Environment
@LastEditTime: 2024-03-24 21:34:20
'''
import gymnasium as gym
from typing import Dict, List, Union
from stable_baselines3.common.monitor import Monitor

from .tsc_env import TSCEnvironment
from .base_wrapper import base_wrapper
from .data_augmentation_wrapper import data_augmentation_wrapper

def make_env(
        root_folder:str,
        init_config: Dict[str,str],
        env_dict: Dict[str, List],
        num_seconds:int, use_gui:bool,
        log_file:str, env_index:Union[int, str],
        is_data_aug:bool = False
    ):
    """Build a zero-argument factory creating a monitored TSC Gym environment.

    Requires: root_folder points to sumo_datasets; init_config contains 'tls_id' and 'sumocfg';
              env_dict maps scenario names to config dicts; num_seconds > 0; log_file is a writable dir;
              env_index is an int or str identifier.
    Effects: none until the returned thunk is invoked (calling the thunk creates a Monitor log file
             and starts a TSHub/SUMO wrapper).
    Returns: callable _init() -> gym.Env wrapping TSCEnvironment -> base_wrapper -> optional
             data_augmentation_wrapper -> Monitor.
    Raises: KeyError if init_config lacks 'tls_id' or 'sumocfg' when _init() runs.
    """
    def _init() -> gym.Env:
        init_tls_id, init_sumo_cfg = init_config['tls_id'], init_config['sumocfg']

        # Initialize the underlying SUMO/TSHub environment
        tsc_scenario = TSCEnvironment(
            sumo_cfg=init_sumo_cfg, 
            num_seconds=num_seconds,
            tls_ids=[init_tls_id], 
            tls_action_type='next_or_not',
            use_gui=use_gui,
        )

        # Wrap environment to format observations and rewards
        tsc_wrapper = base_wrapper(
            env=tsc_scenario, 
            root_folder=root_folder,
            env_dict=env_dict
        )

        # State Augmentation Methods
        if is_data_aug:
            tsc_wrapper = data_augmentation_wrapper(tsc_wrapper)
            
        return Monitor(tsc_wrapper, filename=f'{log_file}/{env_index}')
    
    return _init
