'''
@Author: WANG Maonan
@Date: 2024-03-24 00:35:50
@Description: Evaluate the trained PPO model on SUMO test scenarios
@LastEditTime: 2024-03-26 22:52:33
'''
import torch
from loguru import logger
from tshub.utils.get_abs_path import get_abs_path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from sumo_env.make_tsc_env import make_env
from sumo_datasets.TEST_CONFIG import TEST_SUMO_CONFIG as SUMO_CONFIG
# from sumo_datasets.TRAIN_CONFIG import TRAIN_SUMO_CONFIG as SUMO_CONFIG

EPISODE_SECONDS = 3600
DEFAULT_CLIP_RANGE = 0.2

path_convert = get_abs_path(__file__)
logger.remove()


def initialize_environment(config_name, env_config, model_root):
    """Initialize a vectorized evaluation environment for one scenario config.

    Requires: config_name is a non-empty str; env_config has 'tls_id', 'sumocfg', 'nets', 'routes';
              model_root is accepted for backward compatibility (unused).
    Effects: spawns a SubprocVecEnv wrapping one headless TSC environment and writes monitor logs to ./log/.
    Returns: SubprocVecEnv instance configured for EPISODE_SECONDS seconds.
    Raises: Exception if environment or subprocess creation fails.
    """
    params = {
        'root_folder': path_convert("./sumo_datasets/"),
        'init_config': env_config,
        'env_dict': {config_name: env_config},
        'num_seconds': EPISODE_SECONDS,
        'use_gui': False,
        'log_file': path_convert('./log/')
    }
    env = SubprocVecEnv([make_env(env_index='0', **params)])
    return env


def load_model(env, model_root):
    """Load the saved PPO checkpoint attached to env.

    Requires: env is a VecEnv matching the model's spaces; model_root contains 'last_rl_model.zip'.
    Effects: reads the checkpoint from disk and moves it onto CUDA if available, else CPU.
    Returns: loaded stable_baselines3.PPO model with safe Python-3.14-compatible custom_objects.
    Raises: FileNotFoundError or Exception if the checkpoint cannot be loaded.
    """
    model_path = f"{model_root}/last_rl_model.zip"
    custom_objects = {
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: DEFAULT_CLIP_RANGE,
    }
    return PPO.load(
        model_path,
        env=env,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        custom_objects=custom_objects,
    )


def test_model(env, model):
    """Run one deterministic evaluation episode and close the environment.

    Requires: env is an open VecEnv; model exposes predict(obs, deterministic=True).
    Effects: resets and steps env until done, then closes env.
    Returns: (total_reward, total_waiting_time, actions) where actions counts '0' and '1' choices.
    Raises: KeyError if infos[0] lacks 'avg_waiting_time'; Exception if stepping fails.
    """
    obs = env.reset()
    dones = False
    total_reward = 0
    total_waiting_time = 0
    actions = {'0': 0, '1': 0}  # Count how many times each action is taken
    while not dones:
        action, _states = model.predict(obs, deterministic=True)
        actions[str(action[0])] += 1
        obs, rewards, dones, infos = env.step(action)
        total_reward += rewards[0]
        total_waiting_time += infos[0]['avg_waiting_time']
    env.close()
    return total_reward, total_waiting_time, actions


def main() -> None:
    """Evaluate the saved RL model on every net/route pair in SUMO_CONFIG.

    Requires: SUMO, TSHub, and ./save_models/last_rl_model.zip are available.
    Effects: runs each evaluation episode sequentially and prints formatted metrics to stdout.
    Returns: None.
    Raises: Exception if any environment setup, model load, or simulation step fails.
    """
    model_root = path_convert('./save_models/')
    for config_name, config_data in SUMO_CONFIG.items():
        for net in config_data['nets']:
            for route in config_data['routes']:
                env_config = {
                    'tls_id': config_data['tls_id'],
                    'sumocfg': config_data['sumocfg'],
                    'nets': [net],
                    'routes': [route]
                }
                env = initialize_environment(config_name, env_config, model_root)
                model = load_model(env, model_root)
                total_reward, total_waiting_time, actions = test_model(env, model)
                # Print metrics rounded to two decimal places
                print(
                    f'{config_name}||{net}||{route}||Waiting time: {total_waiting_time:.2f}||Reward: {total_reward:.2f}||Actions: {actions}'
                )


if __name__ == '__main__':
    main()
