import torch
import torch.nn as nn
import torch.nn.functional as F


# Self-attention mechanism with dynamic input feature dimensions
class DynamicSelfAttention(nn.Module):
    def __init__(self, output_dim):
        """
        :param output_dim: Fixed dimension of output features
        """
        super(DynamicSelfAttention, self).__init__()
        self.output_dim = output_dim
        self.query = nn.Linear(output_dim, output_dim)
        self.key = nn.Linear(output_dim, output_dim)
        self.value = nn.Linear(output_dim, output_dim)
        self.scale = torch.sqrt(torch.tensor(output_dim, dtype=torch.float32))

    def forward(self, x):
        """
        :param x: Input features, shape (B, T, input_dim)
        :return: Output features, shape (B, T, output_dim)
        """
        # Dynamically adjust input feature dimensions to output dimensions
        x = self._project_to_output_dim(x)

        Q = self.query(x)  # Query (B, T, output_dim)
        K = self.key(x)    # Key (B, T, output_dim)
        V = self.value(x)  # Value (B, T, output_dim)

        # Compute attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, T, T)
        attention_weights = F.softmax(attention_scores, dim=-1)  # (B, T, T)

        # Weighted sum
        output = torch.matmul(attention_weights, V)  # (B, T, output_dim)
        return output

    def _project_to_output_dim(self, x):
        """
        Dynamically project input features to output dimensions
        :param x: Input features, shape (B, T, input_dim)
        :return: Projected features, shape (B, T, output_dim)
        """
        input_dim = x.shape[-1]
        if input_dim != self.output_dim:
            # If input dimension does not match output dimension, use linear transformation for projection
            projection = nn.Linear(input_dim, self.output_dim).to(x.device)
            x = projection(x)
        return x