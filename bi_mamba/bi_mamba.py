from typing import Optional, Tuple, Union

from mamba_ssm.modules.mamba_simple import Mamba
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from model.TimeStepImportance import TimeStepImportance

# Try to import Block class, compatible with mambav1 and mambav2 file structures
try:
    from mamba_ssm.modules.mamba_simple import Block  # Legacy mambav1 file structure
except ImportError:
    try:
        from mamba_ssm.modules.block import Block  # mambav2 file structure
    except ImportError:
        raise ImportError("Failed to import Block from either mambav1 or mambav2 structure.")

# Try to import RMSNorm, layer_norm_fn and rms_norm_fn, compatible with mambav1 and mambav2 file structures
try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn  # Legacy mambav1 file structure
except ImportError:
    try:
        from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn  # mambav2 file structure
    except ImportError:
        RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None  # If both imports fail, set these variables to None


class BiMambaWrapper(nn.Module):
    """Thin wrapper around Mamba to support bi-directionality and variable-length sequences."""

    def __init__(
            self,
            d_model: int,
            bidirectional: bool = True,
            bidirectional_strategy: Optional[str] = "add",
            bidirectional_weight_tie: bool = True,
            **mamba_kwargs,
    ):
        super().__init__()
        if bidirectional and bidirectional_strategy is None:
            bidirectional_strategy = "add"  # Default strategy: `add`
        if bidirectional and bidirectional_strategy not in ["add", "ew_multiply", "timestepfusion","fwd"]:
            raise NotImplementedError(f"`{bidirectional_strategy}` strategy for bi-directionality is not implemented!")
        self.bidirectional = bidirectional
        self.bidirectional_strategy = bidirectional_strategy

        self.mamba_fwd = Mamba(
            d_model=d_model,
            **mamba_kwargs
        )
        if bidirectional:
            self.mamba_rev = Mamba(
                d_model=d_model,
                **mamba_kwargs
            )
            if bidirectional_weight_tie:  # Tie in and out projections (where most of param count lies)
                self.mamba_rev.in_proj.weight = self.mamba_fwd.in_proj.weight
                self.mamba_rev.in_proj.bias = self.mamba_fwd.in_proj.bias
                self.mamba_rev.out_proj.weight = self.mamba_fwd.out_proj.weight
                self.mamba_rev.out_proj.bias = self.mamba_fwd.out_proj.bias
        else:
            self.mamba_rev = None

        self.timestepfusion = TimeStepImportance(64)

    def forward(self, hidden_states, lengths, inference_params=None):
        """
        Bidirectional-enabled forward pass with support for variable-length sequences.

        Args:
            hidden_states: (B, L, D) - Input tensor where B is batch size, L is sequence length, and D is feature dimension.
            lengths: (B,) - Tensor containing the actual lengths of each sequence in the batch.
            inference_params: Optional parameters for inference (if any).

        Returns:
            (B, L, D) - Output tensor with the same shape as hidden_states.
        """
        # Compress variable-length sequences into PackedSequence
        packed_sequence = pack_padded_sequence(hidden_states, lengths.cpu(), batch_first=True, enforce_sorted=False)

        # Unpack PackedSequence into tensor
        unpacked_sequence, _ = pad_packed_sequence(packed_sequence, batch_first=True)

        # Pass the unpacked tensor to the forward Mamba model
        out_fwd = self.mamba_fwd(unpacked_sequence, inference_params=inference_params)

        if self.bidirectional:
            # Reverse model processing
            reversed_hidden_states = []
            for seq, length in zip(hidden_states, lengths):
                reversed_hidden_states.append(seq[:length].flip(dims=(0,)))
            packed_reversed_sequence = pack_padded_sequence(
                torch.nn.utils.rnn.pad_sequence(reversed_hidden_states, batch_first=True),
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False
            )
            unpacked_reversed_sequence, _ = pad_packed_sequence(packed_reversed_sequence, batch_first=True)
            out_rev = self.mamba_rev(unpacked_reversed_sequence, inference_params=inference_params)

            # Flip back to original order
            out_rev = torch.stack([seq.flip(dims=(0,)) for seq in out_rev])

            # Merge forward and reverse outputs according to strategy
            if self.bidirectional_strategy == "add":
                out = out_fwd + out_rev
            elif self.bidirectional_strategy == "ew_multiply":
                out = out_fwd * out_rev
            elif self.bidirectional_strategy == "timestepfusion":
                out = self.timestepfusion(out_fwd, out_rev)
            elif self.bidirectional_strategy == "fwd":
                out = out_fwd
            else:
                raise NotImplementedError(f"`{self.bidirectional_strategy}` for bi-directionality not implemented!")
        else:
            out = out_fwd

        return out