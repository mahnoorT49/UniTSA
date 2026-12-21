'''
@Author: WANG Maonan
@Date: 2022-04-12 12:02:58
@Description: Use CNN to extract features and then use RNN (LSTM)
@LastEditTime: 2022-06-17 14:47:22
'''
import numpy as np
import gymnasium as gym

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

CONV1_CHANNELS = 64
CONV2_CHANNELS = 128
LSTM_NUM_LAYERS = 2


class ERNN(BaseFeaturesExtractor):
    """Feature extractor applying a per-frame 2D CNN followed by a multi-layer LSTM."""

    def __init__(self, observation_space: gym.Space, features_dim: int = 64):
        """Initialize the CNN + LSTM feature extractor.

        Requires: observation_space.shape is a 3-tuple (num_frames, num_movements, num_features);
                  features_dim is a positive int.
        Effects: constructs convolutional layers and a 2-layer LSTM.
        Returns: None.
        Raises: ValueError if observation_space.shape does not have 3 dimensions.
        """
        super().__init__(observation_space, features_dim)
        self.net_shape = observation_space.shape  # (N stacked frames, M movements, K features per movement)
        _, num_movements, num_features = self.net_shape
        self.num_movements = num_movements

        self.view_conv = nn.Sequential(
            nn.Conv2d(1, CONV1_CHANNELS, kernel_size=(1, num_features), padding=0),  # (B*N, 1, M, K) -> (B*N, 64, M, 1)
            nn.ReLU(),
            nn.Conv2d(CONV1_CHANNELS, CONV2_CHANNELS, kernel_size=(num_movements, 1), padding=0),  # -> (B*N, 128, 1, 1)
            nn.ReLU(),
        )  # Features extracted per junction matrix frame
        view_out_size = self._get_conv_out(self.net_shape)

        self.extract_time_info = nn.LSTM(
            input_size=view_out_size,
            hidden_size=features_dim,
            num_layers=LSTM_NUM_LAYERS,
            batch_first=True,
        )

    def _get_conv_out(self, shape):
        o = self.view_conv(torch.zeros(1, 1, *shape[1:]))
        return int(np.prod(o.size()))

    def forward(self, observations):
        """Extract features from the final LSTM time step for each observation sequence.

        Requires: observations is a float Tensor of shape (batch_size, N, M, K) matching observation_space.
        Effects: none (standard PyTorch forward pass).
        Returns: float Tensor of shape (batch_size, features_dim).
        Raises: RuntimeError if tensor shapes do not match the configured observation_space.
        """
        batch_size = observations.size()[0]  # (BatchSize, N, M, K)
        observations = observations.view(-1, 1, self.num_movements, self.net_shape[-1])  # (BatchSize*N, 1, M, K)
        conv_out = self.view_conv(observations).view(batch_size, self.net_shape[0], -1)  # (BatchSize, N, 128)
        lstm_out, _ = self.extract_time_info(conv_out)
        return lstm_out[:, -1]
