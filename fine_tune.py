'''
@Author: WANG Maonan
@Date: 2022-06-17 16:15:04
@Description: Fine-tune a generalized pretrained model on a specific scenario and compare against training from scratch.
Note: Legacy script importing external modules not present in this repo (aiolos, create_params, makeENV).
@LastEditTime: 2022-07-11 20:37:16
'''
import argparse
import os

import torch
from aiolos.trafficLog.initLog import init_logging
from aiolos.utils.get_abs_path import getAbsPath
from create_params import create_singleEnv_params
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (CallbackList,
                                                CheckpointCallback,
                                                EvalCallback)
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from sumo_env import makeENV
from utils.env_normalize import VecBestNormalizeCallback, VecNormalizeCallback
from utils.lr_schedule import linear_schedule

EVAL_FREQ = 2000  # Roughly ~700 steps per episode
SAVE_FREQ = EVAL_FREQ * 2  # Checkpoint save interval
INITIAL_LR = 3e-4
TOTAL_TIMESTEPS = 2e5
DEFAULT_STACK = 4
DEFAULT_DELAY = 0
DEFAULT_CPUS = 8


def fine_tune(
        net_name,
        is_shuffle, is_change_lane, is_flow_scale,
        is_noise, is_mask,
        n_stack, n_delay, num_cpus
    ):
    """Fine-tune a pretrained model with all data augmentations disabled.

    Supports loading pretrained models trained either with or without data augmentation.

    Requires: legacy modules (aiolos, create_params, sumo_env.makeENV) and pretrained checkpoint
              files exist under ./results/exp3/models/.
    Effects: creates output directories, loads pretrained PPO and VecNormalize state,
             trains for TOTAL_TIMESTEPS steps, and saves checkpoints and TensorBoard logs.
    Returns: None.
    Raises: FileNotFoundError or ImportError if legacy modules or pretrained checkpoints are missing.
    """
    SHFFLE = is_shuffle  # Whether data augmentation shuffle was used in pretraining
    CHANGE_LANE = is_change_lane
    FLOW_SCALE = is_flow_scale
    NOISE = is_noise
    MASK = is_mask
    N_STACK = n_stack  # Stacked observation frames
    N_DELAY = n_delay  # Observation delay

    NUM_CPUS = num_cpus
    MODEL_PATH = pathConvert(f'./results/models/{net_name}_fineTune_{N_STACK}_{N_DELAY}_{SHFFLE}_{CHANGE_LANE}_{FLOW_SCALE}_{MASK}_{NOISE}/')
    LOG_PATH = pathConvert(f'./results/log/{net_name}_fineTune_{N_STACK}_{N_DELAY}_{SHFFLE}_{CHANGE_LANE}_{FLOW_SCALE}_{MASK}_{NOISE}/')  # Simulation logs
    TENSORBOARD_LOG_DIR = pathConvert(f'./results/tensorboard_logs/{net_name}_fineTune/')
    if not os.path.exists(MODEL_PATH):
        os.makedirs(MODEL_PATH)
    if not os.path.exists(TENSORBOARD_LOG_DIR):
        os.makedirs(TENSORBOARD_LOG_DIR)
    if not os.path.exists(LOG_PATH):
        os.makedirs(LOG_PATH)

    # Disable all data augmentation during fine-tuning
    train_params = create_singleEnv_params(
        net_name=net_name,
        is_shuffle=False, is_change_lane=False, is_flow_scale=False,
        is_mask=False, is_noise=False,
        N_DELAY=N_DELAY, N_STACK=N_STACK,
        LOG_PATH=LOG_PATH
    )
    eval_params = create_singleEnv_params(
        net_name=net_name,
        is_shuffle=False, is_change_lane=False, is_flow_scale=False,
        is_mask=False, is_noise=False,
        N_DELAY=N_DELAY, N_STACK=N_STACK,
        LOG_PATH=LOG_PATH
    )

    # The environment for training
    env = SubprocVecEnv([makeENV.make_env(env_index=f'{N_STACK}_{N_DELAY}_{SHFFLE}_{CHANGE_LANE}_{FLOW_SCALE}_{MASK}_{NOISE}_{i}', **train_params) for i in range(NUM_CPUS)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True)  # Normalize observations and rewards
    # The environment for evaluating
    eval_env = SubprocVecEnv([makeENV.make_env(env_index=f'evaluate_{N_STACK}_{N_DELAY}_{SHFFLE}_{CHANGE_LANE}_{FLOW_SCALE}_{MASK}_{NOISE}', **eval_params) for i in range(1)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=True)  # Normalize observations and rewards
    eval_env.training = False  # Do not update running stats during evaluation
    eval_env.norm_reward = False

    # Load pretrained model and normalization parameters
    PRETRAIN_MODEL_FOLDER = pathConvert(f'./results/exp3/models/6_0_{SHFFLE}_{CHANGE_LANE}_{FLOW_SCALE}_{MASK}_{NOISE}/')
    PRETRAIN_MODEL_PATH = os.path.join(PRETRAIN_MODEL_FOLDER, 'best_model.zip')
    PRETRAIN_VEC_NORM = os.path.join(PRETRAIN_MODEL_FOLDER, 'best_vec_normalize.pkl')

    # Load VecNormalize statistics
    env = VecNormalize.load(load_path=PRETRAIN_VEC_NORM, venv=env)
    eval_env = VecNormalize.load(load_path=PRETRAIN_VEC_NORM, venv=eval_env)

    # Load PPO model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PPO.load(PRETRAIN_MODEL_PATH, env=env, learning_rate=linear_schedule(INITIAL_LR), device=device)

    # ########
    # callback
    # ########
    save_vec_normalize = VecBestNormalizeCallback(save_freq=1, save_path=MODEL_PATH)
    eval_callback = EvalCallback(
        eval_env,  # Separate eval env gives more stable evaluation
        eval_freq=EVAL_FREQ,
        best_model_save_path=MODEL_PATH,
        callback_on_new_best=save_vec_normalize,
        verbose=1
    )  # Save best model checkpoint
    checkpoint_callback = CheckpointCallback(
        save_freq=SAVE_FREQ,
        save_path=MODEL_PATH,
    )  # Save periodic checkpoints
    vec_normalize_callback = VecNormalizeCallback(
        save_freq=SAVE_FREQ,
        save_path=MODEL_PATH,
    )  # Save periodic VecNormalize statistics
    callback_list = CallbackList([eval_callback, checkpoint_callback, vec_normalize_callback])

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        tensorboard_log=TENSORBOARD_LOG_DIR,
        tb_log_name=f'fineTune_{net_name}_{N_STACK}_{N_DELAY}_{SHFFLE}_{CHANGE_LANE}_{FLOW_SCALE}_{MASK}_{NOISE}',
        callback=callback_list
    )  # TensorBoard run name


if __name__ == '__main__':
    pathConvert = getAbsPath(__file__)
    init_logging(log_path=pathConvert('./'), log_level=0)
    parser = argparse.ArgumentParser()
    parser.add_argument('--net_name', type=str, default='test_four_34')
    parser.add_argument('--shuffle', default=False, action='store_true')
    parser.add_argument('--laneNums', default=False, action='store_true')
    parser.add_argument('--flowScale', default=False, action='store_true')
    parser.add_argument('--noise', default=False, action='store_true')
    parser.add_argument('--mask', default=False, action='store_true')
    parser.add_argument('--stack', type=int, default=DEFAULT_STACK)
    parser.add_argument('--delay', type=int, default=DEFAULT_DELAY)
    parser.add_argument('--cpus', type=int, default=DEFAULT_CPUS)  # Number of parallel simulation workers
    args = parser.parse_args()

    fine_tune(
        net_name=args.net_name,
        is_shuffle=args.shuffle, is_change_lane=args.laneNums, is_flow_scale=args.flowScale,
        is_mask=args.mask, is_noise=args.noise,
        n_stack=args.stack, n_delay=args.delay,
        num_cpus=args.cpus
    )
