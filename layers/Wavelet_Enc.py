import torch
from torch import nn
from pytorch_wavelets import DWT1D
import numpy as np


class WaveletEncoder(nn.Module):
    """
    Encoder block that uses Discrete Wavelet Transform (DWT) instead of STFT.
    """

    def __init__(self, enc_in, seq_len, level, wavelet='db4', dropout=0.1, individual=False, mode='cat'):
        super(WaveletEncoder, self).__init__()
        self.seq_len = seq_len
        self.level = level
        self.mode = mode
        self.individual = individual

        # Initialize the 1D DWT module
        # J is the number of decomposition levels
        self.dwt = DWT1D(wave=wavelet, J=self.level, mode='symmetric')

        # --- Calculate the length of concatenated wavelet coefficients ---
        # This is a bit tricky but crucial for defining the linear layer.
        # We perform a dummy transform to get the shape.
        with torch.no_grad():
            dummy_input = torch.randn(1, 1, self.seq_len)
            coeffs_low, coeffs_high = self.dwt(dummy_input)

            # coeffs_high is a list of tensors for each level
            concatenated_coeffs = torch.cat([coeffs_low.flatten(1)] + [c.flatten(1) for c in coeffs_high], dim=1)
            self.wavelet_coeff_len = concatenated_coeffs.shape[1]

        # --- Define the network branches ---

        # 1. Wavelet domain branch
        self.wavelet_linear = nn.Linear(self.wavelet_coeff_len, self.seq_len)

        # 2. Time domain branch (kept similar to the original for local context)
        # Using Conv1d for temporal feature extraction
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=1, kernel_size=1)

        self.dropout = nn.Dropout(p=dropout)

        # Linear layers for combining branches for seasonal and trend parts
        if self.individual:
            self.Linear_Seasonal = nn.Linear(self.seq_len, self.seq_len)
            self.Linear_Trend = nn.Linear(self.seq_len, self.seq_len)
        else:
            self.Linear_Seasonal = nn.Linear(self.seq_len, self.seq_len)
            self.Linear_Trend = self.Linear_Seasonal

    def forward(self, seasonal_input, trend_input):
        # Both inputs have shape [B * V, L]
        # We process them separately and then combine

        # --- Seasonal Part ---
        seasonal_output_wavelet = self.process_branch(seasonal_input)
        seasonal_output = self.Linear_Seasonal(seasonal_output_wavelet)

        # --- Trend Part ---
        trend_output_wavelet = self.process_branch(trend_input)
        trend_output = self.Linear_Trend(trend_output_wavelet)

        return seasonal_output, trend_output

    def process_branch(self, x):
        # x shape: [Batch, Length]
        batch_size = x.shape[0]

        # --- Time Domain Branch ---
        # Reshape for Conv1d: [Batch, Channels, Length]
        time_out = x.unsqueeze(1)
        time_out = self.conv1(time_out)
        time_out = self.relu(time_out)
        time_out = self.conv2(time_out)
        time_out = time_out.squeeze(1)  # Back to [Batch, Length]

        # --- Wavelet Domain Branch ---
        # Reshape for DWT: [Batch, Channels, Length]
        dwt_input = x.unsqueeze(1)

        # Apply DWT
        coeffs_low, coeffs_high = self.dwt(dwt_input)

        # Concatenate all coefficient tensors into a single feature vector
        wavelet_coeffs = torch.cat([coeffs_low.flatten(1)] + [c.flatten(1) for c in coeffs_high], dim=1)

        # Pass through linear layer to map back to sequence length
        wavelet_out = self.wavelet_linear(wavelet_coeffs)

        # --- Fusion ---
        if self.mode == 'cat':
            # This mode needs a final linear layer to merge, for simplicity we'll stick to 'add'
            raise NotImplementedError("cat mode not implemented for WaveletEncoder, please use 'add'")
        elif self.mode == 'add':
            # Add the outputs from the two branches
            output = time_out + wavelet_out
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        return self.dropout(output)