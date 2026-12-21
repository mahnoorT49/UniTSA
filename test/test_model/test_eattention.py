'''
@Author: WANG Maonan
@Date: 2022-03-15 12:02:58
@Description: Test output shape of the EAttention model
@LastEditTime: 2024-03-26 22:08:33
'''
import sys
from tshub.utils.get_abs_path import get_abs_path
path_convert = get_abs_path(__file__)
sys.path.append(path_convert('../../'))

import torch
import numpy as np
import gymnasium as gym

from model_structures.eattention import EAttention

if __name__ == '__main__':
    # Input is a (5, 12, 7) stacked junction matrix
    observation_space = gym.spaces.Box(
        low=0,
        high=3,
        shape=(5, 12, 7)
    )  # Observation space
    net = EAttention(observation_space, features_dim=32)

    movement_info = np.array([
        0.3 * np.ones((5, 12, 7)),
        0.5 * np.ones((5, 12, 7)),
        0.7 * np.ones((5, 12, 7)),
    ])  # Shape: (3, 5, 12, 7)

    movement_info = torch.from_numpy(movement_info).to(torch.float32)  # (batch_size, N, M, K)
    result = net(movement_info)
    print(result.shape)  # Extracted feature shape
