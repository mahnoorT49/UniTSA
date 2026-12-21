'''
@Author: WANG Maonan
@Date: 2024-03-23 16:02:41
@Description: Inspect reward distribution across different environments.
- Issue: in practice, a phase with more movements yields smaller waiting times
  because more directions can move simultaneously.
- Here we alternate actions 0 and 1 across each environment to record total reward
  (for comparing raw waiting time vs. phase-normalized reward).
@LastEditTime: 2024-03-24 18:57:16
'''
import json
import sys
from tshub.utils.get_abs_path import get_abs_path

path_convert = get_abs_path(__file__)
sys.path.append(path_convert('../../'))

from sumo_env.make_tsc_env import make_env  # Create environment
from sumo_datasets.TRAIN_CONFIG import TRAIN_SUMO_CONFIG as SUMO_CONFIG

EPISODE_SECONDS = 3600

env_rewards = {}  # Total reward recorded per environment

# Iterate over each configuration in the SUMO_CONFIG dictionary
for config_name, config_data in SUMO_CONFIG.items():
    for net in config_data['nets']:
        for route in config_data['routes']:
            # Initialize a configuration dictionary for the current net and route
            _config = {}
            key = f"{config_name}||{net}||{route}"
            _config[config_name] = {
                'tls_id': config_data['tls_id'],
                'sumocfg': config_data['sumocfg'],
                'nets': [net],
                'routes': [route]
            }

            # Initialize the SUMO environment with the specific configuration
            tsc_env_generate = make_env(
                root_folder=path_convert("../../sumo_datasets/"),
                init_config=_config[config_name],
                env_dict=_config,
                num_seconds=EPISODE_SECONDS,
                use_gui=False,
                log_file=path_convert('./log/'),
                env_index=0,
            )
            tsc_env = tsc_env_generate()

            # Start the simulation and record the total reward
            dones = False
            action = 0
            total_reward = 0  # Cumulative reward
            tsc_env.reset()
            while not dones:
                action = (action + 1) % 2  # Alternate between next (0) and keep (1)
                states, rewards, truncated, dones, infos = tsc_env.step(action=action)
                total_reward += rewards

            tsc_env.close()

            env_rewards[key] = total_reward

# Serialize results dict to JSON
with open(path_convert("./normailze_wt.json"), "w") as f:
    json.dump(env_rewards, f, indent=4)
