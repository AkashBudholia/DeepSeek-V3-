import torch
from torch import nn
from .linear import ColumnParallelLinear, RowParallelLinear, Linear
from .deepseek import ModelArgs
import torch.nn.functional as F

class  MLP(nn.Module):
    '''
        Multilayer perceptron used as a FeedForward Network in the Transformer architecture.
    '''

    def __init__(self, dim: int, inter_dim: int, args: ModelArgs):
        '''
        Args:
            dim: int, the dimension of the input and output tensors
            inter_dim: int, the dimension of the intermediate tensor in the MLP
        '''
        super().__init__()
        self.w1 = ColumnParallelLinear(dim, inter_dim)
        self.w2 = RowParallelLinear(inter_dim, dim)
        self.w3 = ColumnParallelLinear(dim, inter_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Args:
            x: torch.Tensor, the input tensor of shape (batch_size, seq_length, dim)
        Returns:
            torch.Tensor, the output tensor of shape (batch_size, seq_length, dim)
        '''
        return self.w2(F.silu(self.w1(x))) * self.w3(x)