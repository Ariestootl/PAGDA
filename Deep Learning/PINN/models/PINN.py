import torch as torch
import torch.nn.functional as F
from typing import Iterable, Callable

class PINN(torch.nn.Module) :
    def __init__(self,
                 activation: Callable,
                 input_size: int = 1, 
                 output_size: int = 1, 
                 hidden_nodes: int = 100, 
                 num_layers: int = 4,
                 ff_map:bool = False,
                 sigma: int = 10) :                   
        super(PINN, self).__init__()

        self.layers = torch.nn.ModuleList()
        self.activation = activation
        self.ff_map = ff_map
        self.sigma = sigma

        if self.ff_map:
            ##Fourier Basis Matrix
            half_dim = hidden_nodes // 2
            self.B = torch.nn.Parameter(
                torch.randn(input_size, half_dim) * self.sigma, 
                requires_grad=False
            )
            first_layer_input_size = half_dim * 2
        else:
            first_layer_input_size = input_size

        ##Input to Hidden
        self.layers.append(
            torch.nn.Linear(
                in_features=first_layer_input_size,
                out_features=hidden_nodes,
            )
        )
        ##Hidden to Hidden
        for _ in range(num_layers - 2):
            self.layers.append(
                torch.nn.Linear(
                    in_features=hidden_nodes,
                    out_features=hidden_nodes,
                )
            )
        ##Hidden to Output
        self.layers.append(
            torch.nn.Linear(
                in_features=hidden_nodes,
                out_features=output_size,
            )
        )
        self.initialize_weights()
    
    def initialize_weights(self):
        "Apply Glorot initialization to all layers"
        for layer in self.layers:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)

    def forward(self, x: torch.Tensor):
        if self.ff_map:
        ##Apply Fourier Feature Mapping
            x_proj = 2 * torch.pi * x @ self.B
            x = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        ##Standard Forward Pass
        for i in range(len(self.layers) - 1):
            x = self.activation(self.layers[i](x))  
        x = self.layers[-1](x)
        return x
