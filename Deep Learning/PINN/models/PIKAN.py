import torch as torch
import torch.nn.functional as F
from typing import Iterable, Callable
from KANLinear import KANLinear
import math

class PIKAN(torch.nn.Module):
    def __init__(self, 
               num_layers: int = 3, 
               input_size: int = 1, 
               output_size: int =1,
               hidden_nodes: int  = 5,
               grid_size=10, 
               spline_order=4):
        
        super(PIKAN, self).__init__()
        self.layers = torch.nn.ModuleList()

        ##Input to Hidden
        self.layers.append(
            KANLinear(
                in_features=input_size,
                out_features=hidden_nodes,
                grid_size=grid_size,
                spline_order=spline_order,
            )
        )
        ##Hidden to Hidden
        for _ in range(num_layers - 2):
            self.layers.append(
                KANLinear(
                    in_features=hidden_nodes,
                    out_features=hidden_nodes,
                    grid_size=grid_size,
                    spline_order=spline_order,
                )
            )
        ##Hidden to Output
        self.layers.append(
            KANLinear(
                in_features=hidden_nodes,
                out_features=output_size,
                grid_size=grid_size,
                spline_order=spline_order,
            )
        )

    def forward(self, x: torch.Tensor):
        for layer in self.layers:
            x = layer(x)
        return x