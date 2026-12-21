'''
@Author: WANG Maonan
@Date: 2024-03-22 20:24:59
@Description: Check whether the TSC environment initializes and runs properly
@LastEditTime: 2024-03-24 21:35:20
'''
import sys
from tshub.utils.get_abs_path import get_abs_path

path_convert = get_abs_path(__file__)
sys.path.append(path_convert('../../'))

import numpy as np
from loguru import logger
from tshub.utils.init_log import set_logger
from stable_baselines3.common.env_checker import check_env

from sumo_env.make_tsc_env import make_env  # Create environment
from sumo_datasets.TRAIN_CONFIG import TRAIN_SUMO_CONFIG  # SUMO network settings

EPISODE_SECONDS = 3600

set_logger(path_convert('./'))


if __name__ == '__main__':
    FOLDER_NAME = 'train_four_3'  # Intersection scenario folder
    tls_id = TRAIN_SUMO_CONFIG[FOLDER_NAME]['tls_id']  # Traffic signal ID
    sumo_cfg = TRAIN_SUMO_CONFIG[FOLDER_NAME]['sumocfg']  # SUMO config filename

    sumo_cfg = path_convert(f"../../sumo_datasets/{FOLDER_NAME}/env/{sumo_cfg}")  # Full SUMO config path
    log_path = path_convert('./log/')

    init_config = {'tls_id': tls_id, 'sumocfg': sumo_cfg}
    tsc_env_generate = make_env(
        root_folder=path_convert("../../sumo_datasets/"),
        init_config=init_config,
        env_dict=TRAIN_SUMO_CONFIG,
        num_seconds=EPISODE_SECONDS,
        use_gui=False,
        log_file=log_path,
        env_index=0,
        is_data_aug=True  # Enable data augmentation
    )
    tsc_env = tsc_env_generate()

    # Check Env
    print(tsc_env.observation_space.sample())
    print(tsc_env.action_space.n)
    check_env(tsc_env)

    # Simulation with environment
    dones = False
    tsc_env.reset()
    while not dones:
        action = np.random.randint(2)  # Next (0) or keep (1)
        states, rewards, truncated, dones, infos = tsc_env.step(action=action)
        logger.info(f"SIM: {infos['step_time']} \n+State:\n{states}; \n+Reward:{rewards}.")
    tsc_env.close()
