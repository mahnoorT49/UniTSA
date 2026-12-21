'''
@Author: WANG Maonan
@Date: 2022-04-12 12:02:58
@Description: Use CNN to extract features and then use Transformer rather than LSTM
@LastEditTime: 2024-03-24 22:17:06
'''
import numpy as np
import gymnasium as gym

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

CONV1_CHANNELS = 64
CONV2_CHANNELS = 128
EMBED_DIM = 64
NUM_HEADS = 8
FEEDFORWARD_DIM = 32
DROPOUT_RATE = 0.2
NUM_ENCODER_LAYERS = 2
LAYERNORM_EPS = 1e-6


class EAttention(BaseFeaturesExtractor):
    """Feature extractor applying per-frame 2D CNN followed by a Transformer encoder."""

    def __init__(self, observation_space: gym.Space, features_dim: int = 64):
        """Initialize the CNN + Transformer feature extractor.

        Requires: observation_space.shape is a 3-tuple (num_frames, num_movements, num_features);
                  features_dim is a positive int.
        Effects: constructs convolutional layers, positional embedding, Transformer encoder,
                 layer norms, and projection head.
        Returns: None.
        Raises: ValueError if observation_space.shape does not have 3 dimensions.
        """
        super().__init__(observation_space, features_dim)
        self.net_shape = observation_space.shape  # (N stacked frames, M movements, K features per movement)
        num_frames, num_movements, num_features = self.net_shape
        self.num_movements = num_movements

        self.view_conv = nn.Sequential(
            nn.Conv2d(1, CONV1_CHANNELS, kernel_size=(1, num_features), padding=0),  # (B*N, 1, M, K) -> (B*N, 64, M, 1)
            nn.ReLU(),
            nn.Conv2d(CONV1_CHANNELS, CONV2_CHANNELS, kernel_size=(num_movements, 1), padding=0),  # -> (B*N, 128, 1, 1)
            nn.ReLU(),
        )  # Features extracted per junction matrix frame
        view_out_size = self._get_conv_out(self.net_shape)

        self.junction_embedding = nn.Linear(view_out_size, EMBED_DIM)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_frames, EMBED_DIM)
        )  # Learnable positional embedding
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM,  # Expected feature dimension in the input
            nhead=NUM_HEADS,
            dim_feedforward=FEEDFORWARD_DIM,  # Dimension of the feedforward network model
            activation='gelu',
            dropout=DROPOUT_RATE,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=NUM_ENCODER_LAYERS,
        )
        self.layernorm1 = nn.LayerNorm(EMBED_DIM, eps=LAYERNORM_EPS)
        self.map_feature = nn.Linear(EMBED_DIM * num_frames, features_dim)
        self.layernorm2 = nn.LayerNorm(features_dim, eps=LAYERNORM_EPS)

    def _get_conv_out(self, shape):
        o = self.view_conv(torch.zeros(1, 1, *shape[1:]))
        return int(np.prod(o.size()))

    def forward(self, observations):
        """Extract a fixed-size feature vector from a batch of stacked junction matrices.

        Requires: observations is a float Tensor of shape (batch_size, N, M, K) matching observation_space.
        Effects: none (standard PyTorch forward pass).
        Returns: float Tensor of shape (batch_size, features_dim).
        Raises: RuntimeError if tensor shapes do not match the configured observation_space.
        """
        batch_size = observations.size()[0]  # (BatchSize, N, M, K)
        observations = observations.view(-1, 1, self.num_movements, self.net_shape[-1])  # (BatchSize*N, 1, M, K)
        conv_out = self.view_conv(observations).view(batch_size, self.net_shape[0], -1)  # (BatchSize, N, 128)
        # Embedding
        x = self.junction_embedding(conv_out)  # (BatchSize, N, 128) -> (BatchSize, N, 64)
        x = x + self.pos_embed  # Add learnable positional embedding
        x = self.layernorm1(self.encoder(x)).view(batch_size, -1)  # (BatchSize, N*64)
        x = self.layernorm2(self.map_feature(x))  # (BatchSize, features_dim)
        return x
