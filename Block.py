import MLA
import MLP
import MoE
from .normalization import RMSNorm



class Block(nn.Module):
    '''
        A single block in the Transformer architecture.
    '''

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.attention = MLA(args)
        self.ffn = MLP(args.dim, args.inter_dim, args) if layer_id < args.n_dense_layers else MoE(args)
        self.moe = MoE(args)
        self.norm1 = RMSNorm(args.dim)
        self.norm2 = RMSNorm(args.dim)
    
    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        '''
        Args:
            x: torch.Tensor, the input tensor of shape (batch_size, seq_length, dim)
            mask: torch.Tensor, the attention mask of shape (batch_size, seq_length)
        Returns:
            torch.Tensor, the output tensor of shape (batch_size, seq_length, dim)
        '''
        x = x + self.attention(self.norm1(x), start_pos, freqs_cis, mask)
        x = x + self.ffn(self.norm2(x))
        return x
    