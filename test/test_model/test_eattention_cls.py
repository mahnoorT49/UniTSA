'''
@Author: WANG Maonan
@Date: 2022-03-15 12:02:58
@Description: Test output shape of EAttentionCLS (adds a CLS token to reduce final projection parameters)
@LastEditTime: 2024-03-26 22:08:31
'''
import sys
from tshub.utils.get_abs_path import get_abs_path
path_convert = get_abs_path(__file__)
sys.path.append(path_convert('../../'))

import torch
import numpy as np
import gymnasium as gym

from model_structures.eattention_cls import EAttentionCLS

if __name__ == '__main__':
    # Input is a (4, 8, 8) stacked junction matrix
    observation_space = gym.spaces.Box(
        low=0,
        high=5,
        shape=(4, 8, 8)
    )  # Observation space
    net = EAttentionCLS(observation_space, features_dim=32)

    movement_info = np.array([
        0.3 * np.ones((4, 8, 8)),
        0.5 * np.ones((4, 8, 8)),
        0.7 * np.ones((4, 8, 8)),
    ])  # Shape: (3, 4, 8, 8)

    movement_info = torch.from_numpy(movement_info).to(torch.float32)  # (batch_size, N, M, K)
    result = net(movement_info)
    print(result.shape)  # Extracted feature shape
