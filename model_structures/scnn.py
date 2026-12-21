'''
@Author: WANG Maonan
@Date: 2022-04-12 12:02:58
@Description: SCNN, use multi-channel convolutions to extract features
@LastEditTime: 2022-06-17 14:47:22
'''
import numpy as np
import gymnasium as gym

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

CONV1_CHANNELS = 128
CONV2_CHANNELS = 256
# Preserved as 8 (legacy 8-movement model) rather than net_shape[1] so existing
# input/output shapes for SCNN remain unchanged. Note: with 12-movement inputs
# (e.g. (5, 12, 7)), the second conv slides over 8 rows instead of collapsing all 12.
LEGACY_MOVEMENT_KERNEL_HEIGHT = 8
FC1_DIM = 128
FC2_DIM = 64


class SCNN(BaseFeaturesExtractor):
    """Stacked-frame 2D CNN feature extractor mapping multi-frame junction matrices to vectors."""

    def __init__(self, observation_space: gym.Space, features_dim: int = 64):
        """Initialize the stacked-channel CNN feature extractor.

        Requires: observation_space.shape is a 3-tuple (num_frames, num_movements, num_features)
                  with num_movements >= LEGACY_MOVEMENT_KERNEL_HEIGHT (8); features_dim is a positive int.
        Effects: constructs convolutional and fully-connected layers.
        Returns: None.
        Raises: ValueError if observation_space.shape does not have 3 dimensions.
        """
        super().__init__(observation_space, features_dim)
        net_shape = observation_space.shape  # (N stacked frames, M movements, K features per movement)

        self.view_conv = nn.Sequential(
            nn.Conv2d(net_shape[0], CONV1_CHANNELS, kernel_size=(1, net_shape[-1]), padding=0),  # (N, M, K) -> (128, M, 1)
            nn.ReLU(),
            nn.Conv2d(CONV1_CHANNELS, CONV2_CHANNELS, kernel_size=(LEGACY_MOVEMENT_KERNEL_HEIGHT, 1), padding=0),
            nn.ReLU(),
        )
        view_out_size = self._get_conv_out(net_shape)

        self.fc = nn.Sequential(
            nn.Linear(view_out_size, FC1_DIM),
            nn.ReLU(),
            nn.Linear(FC1_DIM, FC2_DIM),
            nn.ReLU(),
            nn.Linear(FC2_DIM, features_dim),
        )

    def _get_conv_out(self, shape):
        o = self.view_conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, observations):
        """Extract a fixed-size feature vector from a batch of stacked junction matrices.

        Requires: observations is a float Tensor of shape (batch_size, N, M, K) matching observation_space.
        Effects: none (standard PyTorch forward pass).
        Returns: float Tensor of shape (batch_size, features_dim).
        Raises: RuntimeError if tensor shapes do not match the configured observation_space.
        """
        batch_size = observations.size()[0]  # (BatchSize, N, M, K)
        conv_out = self.view_conv(observations).view(batch_size, -1)
        return self.fc(conv_out)
