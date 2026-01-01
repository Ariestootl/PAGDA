from __future__ import annotations
from typing import Iterable, Callable, Union
import random
import torch
import numpy as np

class PLion(torch.optim.Optimizer):
    """
    Name: Perturbated evoLved sIgned mOmeNtum (PLion)
    Coded by: Jose Aries E. De Los Santos
    """

    def __init__(
        self,
        params:  Iterable[torch.Tensor] | Iterable[dict],
        lr: float = 0.0001,
        betas: tuple[Union[float, torch.Tensor], Union[float, torch.Tensor]] = (0.9, 0.99),
        t_thres: int = 10,
        g_thres: float = 0.1,
        pert_norm: float = 0.002,
        rseed: int = 42,
        weight_decay: float = 0.0,
    ) -> None:
        
        self.lr = lr
        self.betas = betas
        self.weight_decay = weight_decay
        self.rseed = rseed
        self.t_thres = t_thres
        self.g_thres = g_thres
        self.pert_norm = pert_norm
        defaults = {}
        super(PLion, self).__init__(params, defaults)
        if len(self.param_groups) > 1:
            raise ValueError("PLION accepts only 1 parameter group.")
        self.params_numel = []
        for p in self.param_groups[0]["params"]:
            self.params_numel.append(torch.numel(p))
        self.d = sum(self.params_numel)
        self.device = self.param_groups[0]["params"][0].device
        random.seed(rseed)
        np.random.seed(rseed)
        torch.manual_seed(rseed)
    
    def perturbation_ball(self, d, r):
      '''
      Perturbation Ball
      Reference: https://blogs.sas.com/content/iml/2016/04/06/generate-points-uniformly-in-ball.html
      If Y is drawn from the uncorrelated multivariate normal distribution, then S = Y / ||Y||
      has the uniform distribution on the unit d-sphere. Multiplying S by U^{1/d}, where U has the uniform distribution on the unit interval (0,1),
      creates the uniform distribution in the unit d-dimensional ball. [Harman and Lacko (2010)]
      '''
      N = 1
      Y = np.random.normal(0,1,size=(N, d))
      u = np.random.uniform(0,1,1)
      r_scaled = r * (u ** (1 / d))
      Y_norm = np.linalg.norm(Y, axis=1, keepdims=True)
      points = (r_scaled.reshape(-1,1) * Y) / Y_norm
      return points

    def step(self, closure: Callable | None = None) -> None:
        """ Performing one step of the algorithm.

        Args
        ____
        closure
            A closure that reevaluates the model
            and returns the loss.
        """
        loss = None;
        if closure is not None:
            with torch.enable_grad():
                loss = closure();
        
        # Initial state
        if not self.state:
          self.state["step"] = 0
          self.state["t_noise"] = -self.t_thres - 1
          self.state["m"] = []

          for p in self.param_groups[0]["params"]:
              self.state["m"].append(torch.zeros_like(p, device=self.device))
        
        for idx, p in enumerate(self.param_groups[0]["params"]):
            if p.grad is None:
                continue

            m = self.state["m"][idx]
            t_noise = self.state["t_noise"]

            ##Perturbation Mechanism
            if self.pert_norm != 0:
              if torch.norm(p.grad.data) < self.g_thres and self.state["step"] - t_noise > self.t_thres:
                t_noise = self.state["step"]; self.state["t_noise"] = t_noise;
                pert = torch.tensor(self.perturbation_ball(torch.numel(p.data), self.pert_norm)).to(device=self.device)
                p.data.add_(pert.reshape(p.data.shape))
            
            ##LION update
            # with torch.no_grad():
            p.data.mul_(1. - self.lr * self.weight_decay)
            update = m.clone().mul_(self.betas[0]).add(p.grad.data, alpha=1. - self.betas[0]).sign_()
            p.data.add_(update, alpha=-self.lr)
            m.mul_(self.betas[1]).add_(p.grad.data, alpha=1. - self.betas[1])

            self.state["m"][idx] = m
            self.state["t_noise"] = t_noise
            
        self.state["step"] += 1
        return loss