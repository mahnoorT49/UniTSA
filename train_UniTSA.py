'''
@Author: WANG Maonan
@Date: 2024-03-23 01:06:18
@Description: Train UniTSA PPO agent (data augmentation controlled by IS_DATA_AUG)
@LastEditTime: 2024-03-26 22:09:48
'''
import os
import torch
from loguru import logger
from tshub.utils.get_abs_path import get_abs_path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from model_structures.eattention import EAttention
from sumo_env.make_tsc_env import make_env
from utils.lr_schedule import linear_schedule
from sumo_datasets.TRAIN_CONFIG import TRAIN_SUMO_CONFIG as SUMO_CONFIG  # Training road-network configs

DEFAULT_CPU_NUMS = 12
FEATURES_DIM = 32
PPO_BATCH_SIZE = 128
PPO_N_STEPS = 500  # Samples per update = PPO_N_STEPS * CPU_NUMS; too small risks local optima
PPO_N_EPOCHS = 5  # Optimization epochs per batch during each update
INITIAL_LR = 1e-3
TOTAL_TIMESTEPS = 2e6
EPISODE_SECONDS = 3600
CHECKPOINT_SAVE_FREQ = 10000

logger.remove()
path_convert = get_abs_path(__file__)
# set_logger(path_convert('./'), log_level="INFO")


def create_env(params, CPU_NUMS=DEFAULT_CPU_NUMS):
    """Create a reward-normalized vectorized training environment.

    Requires: params is a dict of keyword arguments accepted by make_env; CPU_NUMS >= 1.
    Effects: spawns CPU_NUMS subprocess environments wrapped in VecNormalize(norm_obs=False, norm_reward=True).
    Returns: VecNormalize-wrapped SubprocVecEnv instance.
    Raises: Exception if environment creation fails.
    """
    env = SubprocVecEnv([make_env(env_index=f'{i}', **params) for i in range(CPU_NUMS)])
    env = VecNormalize(env, norm_obs=False, norm_reward=True)
    return env


def train_model(env, tensorboard_path, callback_list):
    """Train a PPO agent with the EAttention feature extractor.

    Requires: env is a VecEnv matching EAttention's input shape; tensorboard_path is a writable dir;
              callback_list is a Stable-Baselines3 callback or CallbackList.
    Effects: runs PPO training for TOTAL_TIMESTEPS steps, writing TensorBoard logs and invoking callbacks.
    Returns: the trained stable_baselines3.PPO model.
    Raises: Exception if model initialization or training fails.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    policy_kwargs = dict(
        features_extractor_class=EAttention,
        features_extractor_kwargs=dict(features_dim=FEATURES_DIM),
    )
    model = PPO(
        "MlpPolicy",
        env,
        batch_size=PPO_BATCH_SIZE,
        n_steps=PPO_N_STEPS,
        n_epochs=PPO_N_EPOCHS,
        learning_rate=linear_schedule(INITIAL_LR),
        verbose=True,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_path,
        device=device,
    )
    model.learn(total_timesteps=TOTAL_TIMESTEPS, tb_log_name='J1', callback=callback_list)
    return model


if __name__ == '__main__':
    IS_DATA_AUG = True  # Enable traffic-state data augmentation

    log_path = path_convert('./log/')
    model_path = path_convert('./save_models/')
    tensorboard_path = path_convert('./tensorboard/')
    if not os.path.exists(log_path):
        os.makedirs(log_path)
    if not os.path.exists(model_path):
        os.makedirs(model_path)
    if not os.path.exists(tensorboard_path):
        os.makedirs(tensorboard_path)

    # Define the parameters for the environment creation
    FOLDER_NAME = 'train_four_3'
    params = {
        'root_folder': path_convert("./sumo_datasets/"),
        'init_config': {
            'tls_id': SUMO_CONFIG[FOLDER_NAME]['tls_id'],
            'sumocfg': path_convert(f"./sumo_datasets/{FOLDER_NAME}/env/{SUMO_CONFIG[FOLDER_NAME]['sumocfg']}")
        },
        'env_dict': SUMO_CONFIG,
        'num_seconds': EPISODE_SECONDS,
        'use_gui': False,
        'log_file': log_path,
        'is_data_aug': IS_DATA_AUG
    }

    env = create_env(params)

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_SAVE_FREQ,
        save_path=model_path
    )
    callback_list = CallbackList([checkpoint_callback])

    model = train_model(env, tensorboard_path, callback_list)

    # Save model and environment
    model.save(os.path.join(model_path, 'last_rl_model.zip'))
    logger.info('Training complete, reached maximum steps.')

    env.close()
