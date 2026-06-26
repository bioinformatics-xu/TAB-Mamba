import torch
import torch.nn as nn
import torch.nn.functional as F

class TimeStepImportance(nn.Module):
    """
    Input: Two tensors of shape [batch_size, seq_len, dim]
    Output: [batch_size, seq_len, dim], the fused tensor
    """
    def __init__(self, dim):
        super().__init__()
        # Predict importance score for each time step
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),  # Input concatenation of two tensors, output a score
            nn.ReLU(),
            nn.Linear(dim, 1)         # Output [batch_size, seq_len, 1]
        )
        self.project = nn.Linear(dim, dim)  # Used for projecting the other tensor

    def forward(self, x1, x2):
        # Check input shapes
        assert x1.shape == x2.shape, "Input tensor shapes are inconsistent"
        batch_size, seq_len, dim = x1.shape

        # Concatenate two tensors
        z = torch.cat([x1, x2], dim=-1)  # [batch_size, seq_len, 2*dim]

        # Predict importance score for each time step
        importance_scores = self.gate(z).squeeze(-1)  # [batch_size, seq_len]

        # If a time step is an all-zero vector, force its importance score to -inf
        is_zero = (x1 == 0).all(dim=-1) | (x2 == 0).all(dim=-1)  # [batch_size, seq_len]
        importance_scores[is_zero] = float('-inf')

        # Normalize importance scores to probabilities
        importance_probs = F.softmax(importance_scores, dim=-1)  # [batch_size, seq_len]

        # Project the other tensor
        projected_x2 = self.project(x2)  # [batch_size, seq_len, dim]

        # Fusion: select x1 or projected x2 based on importance probabilities
        fused = x1 * importance_probs.unsqueeze(-1) + projected_x2 * (1 - importance_probs.unsqueeze(-1))

        return fused