'''
@Author: WANG Maonan
@Date: 2024-03-22 20:44:48
@Description: Base wrapper processing observations, actions, and rewards.
Note: unlike the paper, right-turn movements are also included to improve generality.
@LastEditTime: 2024-03-28 00:32:20
'''
import os
import numpy as np
import gymnasium as gym
from typing import Dict
from loguru import logger

from .reward_utils import RewardNormalizer

OBS_STACK_SIZE = 5
MAX_MOVEMENTS = 12
FEATURES_PER_MOVEMENT = 7
OBS_BOX_LOW = 0
OBS_BOX_HIGH = 3
NUM_ACTIONS = 2
OCCUPANCY_PERCENT_SCALE = 100
MAX_LANES = 5
DEFAULT_MAX_WAITING_TIME = 60


class base_wrapper(gym.Wrapper):
    """
    A wrapper for a traffic signal control environment using reinforcement learning.
    """
    def __init__(self, env, root_folder:str, env_dict:Dict[str,str]=None) -> None:
        """
        Initialize the traffic signal control wrapper.

        Requires: env is a gym.Env exposing env.tsc_env; root_folder is a path str;
                  env_dict is a mapping of scenario IDs to configuration dicts (or None until set).
        Effects: sets observation_space to Box(0, 3, (5, 12, 7)), action_space to Discrete(2),
                 and initializes tracking attributes (tls_id, num_phases, num_lanes, movement_ids,
                 reward_normalizer).
        Returns: None.
        Raises: nothing.
        """
        super(base_wrapper, self).__init__(env)
        self.root_folder = root_folder  # Root folder containing SUMO road networks
        self.env_dict = env_dict  # Mapping of scenario configurations
        
        # Initialize traffic signal ID and movement IDs to None; will be set in reset
        self.tls_id = None
        self.num_phases = None  # Number of signal phases (unused in baseline)
        self.num_lanes = None  # Number of non-right-turn incoming lanes
        self.movement_ids = None  # Ordered movement IDs for the active net, [m1, m2, ...]
        self.reward_normalizer = {}  # One RewardNormalizer per (env_id, net_file) pair

        self.observation_space = gym.spaces.Box(
            low=OBS_BOX_LOW,
            high=OBS_BOX_HIGH,
            shape=(OBS_STACK_SIZE, MAX_MOVEMENTS, FEATURES_PER_MOVEMENT)
        )  # Observation space: (stacked frames, movements, features)
        self.action_space = gym.spaces.Discrete(NUM_ACTIONS)  # Action space size 2: Change (0) or Keep (1)


    def reset(self, seed=None):
        """
        Reset the environment and return the initial observation.

        Requires: self.env_dict is a non-empty mapping of scenario IDs to config dicts with
                  'tls_id', 'sumocfg', 'nets', and 'routes'; SUMO files exist under self.root_folder.
        Effects: selects a scenario/net/route, updates wrapped env paths, initializes
                 self.reward_normalizer[self.key] if absent, resets wrapped env, and updates
                 self.env_id, self.net_file, self.tls_id, self.movement_ids, self.num_lanes.
        Returns: (initial_obs, info_dict) where initial_obs is a float32 array of shape (5, 12, 7)
                 and info_dict is an empty dict.
        Raises: KeyError if env_dict entries lack required keys; Exception if wrapped env reset fails.
        """
        # Randomly choose an environment configuration
        self.env_id = np.random.choice(list(self.env_dict.keys()))
        env_config = self.env_dict[self.env_id]
        self.tls_id = env_config['tls_id']  # Set the traffic signal ID

        # Set up paths for the SUMO configuration, network, and route files
        sumo_cfg_path = os.path.join(self.root_folder, self.env_id, 'env', env_config['sumocfg'])
        self.net_file = np.random.choice(env_config['nets'])
        route_file = np.random.choice(env_config['routes'])

        # Log the chosen configuration
        logger.info(f'RL: Net: {self.net_file} || Route: {route_file}.')

        # Update the environment paths
        self.env.tsc_env._sumo_cfg = sumo_cfg_path
        self.env.tsc_env._net = os.path.join(self.root_folder, self.env_id, 'env', self.net_file)
        self.env.tsc_env._route = os.path.join(self.root_folder, self.env_id, 'routes', route_file)

        # Init Reward Normalize
        self.key = f'{self.env_id}__{self.net_file}'
        if self.key not in self.reward_normalizer:
            self.reward_normalizer[self.key] = RewardNormalizer()

        # Reset the environment and process the observation
        observations = self.env.reset()
        tls_state = observations['tls'][env_config['tls_id']]
        self.movement_ids = tls_state['movement_ids']
        self.num_lanes = sum([
            _num if _id.split('--')[1] != 'r' else 0
            for _id, _num in tls_state['movement_lane_numbers'].items()
        ])  # Total non-right-turn lane count
        processed_obs = self._process_obs(tls_state)
        
        return np.array([processed_obs] * OBS_STACK_SIZE, dtype=np.float32), {}


    def step(self, action):
        """
        Execute an action in the environment and return the result.

        Requires: reset() has been called; action is 0 (change) or 1 (keep).
        Effects: steps the wrapped environment until can_perform_action is True, updates
                 self.info_avg_waiting_time and self.reward_normalizer[self.key] statistics,
                 and sets infos['avg_waiting_time'].
        Returns: (total_obs, total_reward, truncated, dones, infos) where total_obs has shape
                 (<=5, 12, 7) float32 and total_reward is the raw mean step reward.
        Raises: KeyError or ValueError if wrapped env state is missing expected keys.
        """
        # Execute the action until it can be performed
        can_perform_action = False
        total_obs = []  # Rolling buffer with max length OBS_STACK_SIZE
        total_rewards = []  # Per-tick rewards averaged at the end of the decision interval
        self.info_avg_waiting_time = []  # Mean waiting time of all vehicles, returned via infos

        while not can_perform_action:
            final_action = {self.tls_id: action}  # Single-intersection action dict
            _observations, rewards, truncated, dones, infos = self.env.step(final_action)  # Ends at max simulation step
            
            tls_state = _observations['tls'][self.tls_id]
            can_perform_action = tls_state['can_perform_action']
            
            # Process the observation and accumulate the reward
            processed_obs = self._process_obs(tls_state)
            total_rewards.append(self._process_normalized_reward(_observations['vehicle']))  # Reward for this tick
            # total_rewards.append(self._process_reward(_observations['vehicle']))

            # Ensure total_obs does not exceed OBS_STACK_SIZE
            if len(total_obs) >= OBS_STACK_SIZE:
                total_obs.pop(0)  # Remove the oldest observation
            total_obs.append(processed_obs)

        total_obs = np.array(total_obs, dtype=np.float32)

        # Update running reward statistics (raw mean reward is returned directly)
        total_reward = sum(total_rewards) / len(total_rewards)  # Mean reward across ticks in this step
        infos['avg_waiting_time'] = np.mean(self.info_avg_waiting_time)  # Record mean waiting time for evaluation
        self.reward_normalizer[self.key].update(total_reward)  # Maintain per-env normalization statistics
        return total_obs, total_reward, truncated, dones, infos
    

    def _process_obs(self, tls_state):
        """
        Process the traffic light state into a structured 12x7 movement matrix.

        Requires: self.movement_ids is set (at most 12 movements); tls_state contains
                  'last_step_occupancy', 'movement_directions', 'movement_lane_numbers',
                  'this_phase', and 'next_phase'.
        Effects: sets self.num_open_lanes_during_green.
        Returns: list of 12 lists of 7 numbers (zero-padded for junctions with fewer than 12 movements).
        Raises: KeyError or IndexError if tls_state is missing movement entries.
        """
        self.num_open_lanes_during_green = 0  # Count of open lanes during the current green phase

        process_obs = []
        for _movement_index, _movement_id in enumerate(self.movement_ids):
            occupancy = tls_state['last_step_occupancy'][_movement_index] / OCCUPANCY_PERCENT_SCALE
            direction_flags = self._direction_to_flags(tls_state['movement_directions'][_movement_id])
            lane_numbers = tls_state['movement_lane_numbers'][_movement_id] / MAX_LANES  # Normalized lane count (assumes <= 5 lanes)
            is_now_phase = int(tls_state['this_phase'][_movement_index])
            is_next_phase = int(tls_state['next_phase'][_movement_index])
            # Append row describing this movement
            process_obs.append([occupancy, *direction_flags, lane_numbers, is_now_phase, is_next_phase])

            if is_now_phase:
                self.num_open_lanes_during_green += tls_state['movement_lane_numbers'][_movement_id]
            
        # Zero-pad junctions with fewer than MAX_MOVEMENTS movements
        for _ in range(MAX_MOVEMENTS - len(process_obs)):
            process_obs.append([0] * FEATURES_PER_MOVEMENT)

        return process_obs
    
    def _process_reward(self, vehicle_state):
        """
        Calculate the negative average waiting time for vehicles at the intersection.

        Requires: vehicle_state is a mapping of vehicle IDs to dicts with 'waiting_time'.
        Effects: appends the mean waiting time (0 if no vehicles) to self.info_avg_waiting_time.
        Returns: negative mean waiting time as a float (0 if vehicle_state is empty).
        Raises: KeyError if a vehicle dict lacks 'waiting_time'.
        """
        waiting_times = [veh['waiting_time'] for veh in vehicle_state.values()]  # Optimize all vehicles, not only stopped ones
        self.info_avg_waiting_time.append(np.mean(waiting_times) if waiting_times else 0)
        
        return -np.mean(waiting_times) if waiting_times else 0

    def _process_normalized_reward(self, vehicle_state, max_waiting_time=DEFAULT_MAX_WAITING_TIME):
        """
        Calculate a clipped inverse-waiting-time reward for one simulation tick.

        Requires: vehicle_state maps vehicle IDs to dicts with numeric 'waiting_time';
                  max_waiting_time > 0.
        Effects: appends the clipped mean waiting time to self.info_avg_waiting_time.
        Returns: 1 / clipped_mean_wait if clipped_mean_wait > 0, else 1.
        Raises: KeyError if a vehicle dict lacks 'waiting_time'.
        """
        # Clip each vehicle's waiting time to max_waiting_time (all vehicles are included)
        waiting_times = [min(veh['waiting_time'], max_waiting_time) for veh in vehicle_state.values()]
        total_waiting_time = sum(waiting_times)
        num_vehicles = len(waiting_times)  # Optimize all vehicles, not only stopped ones
        
        # green_phase_efficiency = self.num_open_lanes_during_green / self.num_lanes  # Ratio of open green lanes
        green_phase_efficiency = 1  # Disabled in favor of fixed scaling factor

        # Normalize by the number of vehicles and the efficiency of green phases
        if num_vehicles > 0 and green_phase_efficiency > 0:
            normalized_waiting_time = total_waiting_time / (num_vehicles * green_phase_efficiency)
        else:
            normalized_waiting_time = 0
        self.info_avg_waiting_time.append(normalized_waiting_time)  # Record waiting time before inversion

        # Invert the normalized waiting time as we want to reward lower waiting times
        # and penalize higher waiting times
        reward = 1 / normalized_waiting_time if normalized_waiting_time > 0 else 1
        
        return reward
    
    def _direction_to_flags(self, direction):
        """
        Convert a direction code to [is_straight, is_left, is_right] flags.

        Requires: direction is a str (typically 's', 'l', 'r', or 't').
        Effects: none.
        Returns: 3-element list of 0/1 ints with at most one 1 ('s' -> [1,0,0], 'l' -> [0,1,0],
                 'r' -> [0,0,1], anything else -> [0,0,0]).
        Raises: nothing.
        """
        return [
            1 if direction == 's' else 0,
            1 if direction == 'l' else 0,
            1 if direction == 'r' else 0
        ]
