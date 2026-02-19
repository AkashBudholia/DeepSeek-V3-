import Experts
from MLP import MLP

class MoE(nn.Module):
    '''
        Mixture of Experts module for the Transformer architecture.
    '''

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        assert args.m_routed_experts % args.n_groups == 0, "The number of routed experts must be divisible by the number of groups."
        self.n_routed_experts = args.m_routed_experts
        self.n_groups = args.n_groups // world_size
        self.n_activated_experts = args.n_activated_experts
        self.experts_start_index = rank * args.n_local_index
        self.experts_end_index = self.experts_start_index + args.n_local_experts
        self.Gate = Gate(args)
        self.Experts = nn.ModuleList([Experts(args.dim, args.moe_inter_dim) if self.experts_start_index <= i < self.experts_end_index else None for i in range(args.n_routed_experts)])
        self.shared_expert = MLP(args.dim, args.n_shared_experts * args.moe_inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        '''
        Args:
            x: torch.Tensor, the input tensor of shape (batch_size, seq_length, dim)
        '''
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = self.Gate(x)
        y = torch.zeros_like(x)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(self.experts_start_index, self.experts_end_index):
            if counts[i] > 0:
                expert = self.experts[i]
                idx, top = torch.where(indices == i)
                y[idx] += expert(x[idx]) * weights[idx, top, None]
        
        z = self.shared_experts(x)
        if world_size > 1:
            dist.all_reduce(y)
        return (y + z).view(shape)