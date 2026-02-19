import torch
from torch import nn
from .deepseek import ModelArgs
from typing import Tuple


class Gate(nn.Module):
    '''
    
    Attributes:
        d_model: int, the dimension of the model
        topk: int, the number of experts to route to
        n_groups: int, the number of groups to divide the experts into for routing
        topk_groups: int, the number of groups to route to
        score_func: str, the function to use for calculating the routing scores ("dot_product" or "l2_distance")
        qk_nope_head_dim: int, the dimension of the
    '''
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.d_model = args.d_model
        self.topk = args.n_activated_experts
        self.n_routing_experts = args.n_routing_experts
        self.n_groups = args.n_groups
        self.topk_groups = args.topk_groups
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        self.weight = nn.Parameter(torch.empty(args.n_routing_experts, args.d_model))
        self.bias = nn.Parameter(torch.empty(args.n_routing_experts)) if self.d_model == 7168 else None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        '''
        Args:
            x: torch.Tensor, the input tensor of shape (batch_size, seq_length, d_model)
        Returns:
            topk_indices: torch.Tensor, the indices of the top-k experts for each token of shape (batch_size, seq_length, topk)
            topk_scores: torch.Tensor, the routing scores for the top-k experts of shape (batch_size, seq_length, topk)
        '''
        scores = torch.nn.functional.linear(x, self.weight)

        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1, dtype=torch.float32)
        else:
            scores = scores.sigmoid()
        
        original_scores = scores
        if self.bias is not None:
            scores = scores + self.bias
        
        if self.n_groups > 1:
            scores = scores.view(x.size(0), self.n_groups, -1)
            if self.bias is None:
                group_scores = scores.amax(dim=-1)
            else:
                group_scores = scores.topk(2, dim=-1).sum(dim=-1)

            indices = group_scores.topk(self.topk_groups, dim=-1)[1]
            mask = scores.new_zeros(x.size(0), self.n_groups, dtype=bool).scatter_(1, indices, False)
            scores = scores.masked_fill_(mask.unsqueeze(-1), float("-inf")).flatten(1)
        indices = torch.topk(scores, self.topk, dim=-1)[1]
        weights = original_scores.gather(1, indices)
        if self.score_func == "sigmoid":
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights *= self.route_scale
        return weights.astype(x), indices
        