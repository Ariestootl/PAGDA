from __future__ import annotations
from typing import Iterable, Callable, Union
import random
import torch
import numpy as np

class PADAM(torch.optim.Optimizer):
    """
    Name: Perturbed Accelerated Gradient Descent Method with Adaptive Learning Rate (PAGDA)
    algorithm

    Notes
    _________

    See [...] for algorithm details.

    De Los Santos, J. A. E., Mendoza, R. G., & Mohammad, R. Z. (2024). Perturbed Accelerated Gradient Descent Method with Adaptive Learning Rate (PAGDA) 
    Insitute of Mathematics, College of Science
    University of the Philippines Diliman
    """

    def __init__(
            self,
            params:  Iterable[torch.Tensor] | Iterable[dict],
            lr: float = 0.0001,
            betas: tuple[Union[float, torch.Tensor], Union[float, torch.Tensor]] = (0.9, 0.999),
            eps: float = 1e-05,
            t_thres: int = 10,
            t_count: int = 100,
            g_thres: float = 0.1,
            pert_norm: float = 0.02,
            rseed: int = 42,
            weight_decay: float = 0.0,
            asme: bool = False,
            bias_correction_decay: bool = True,
            bias_correction_momentum: bool = True,
            nesterov: bool = False,
            warming_schedule: bool = False,
            momentum_decay: float = 4e-3
    ) -> None:
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.t_thres = t_thres
        self.t_count = t_count
        self.g_thres = g_thres
        self.pert_norm = pert_norm
        self.weight_decay = weight_decay
        self.asme = asme
        self.bias_correction_decay = bias_correction_decay
        self.bias_correction_momentum = bias_correction_momentum
        self.nesterov = nesterov
        self.warming_schedule = warming_schedule
        self.momentum_decay = momentum_decay
        defaults = {}
        super(PADAM, self).__init__(params, defaults)
        if len(self.param_groups) > 1:
            raise ValueError("PADAM accepts only 1 parameter group.")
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
        loss_value = None
        if closure is not None:
            with torch.enable_grad():
                loss_value = closure()

        # Initial state
        if not self.state:
          self.state["step"] = 0
          self.state["t_noise"] = -self.t_thres - 1
          self.state["m"] = []
          self.state["v_max"] = []
          self.state["v"] = []
          for p in self.param_groups[0]["params"]:
            self.state["m"].append(torch.zeros_like(p, device=self.device))
            self.state["v_max"].append(torch.zeros_like(p, device=self.device))
            self.state["v"].append(torch.zeros_like(p, device=self.device))

        ##Bias Corrector for Momentum
        if self.bias_correction_momentum:
          bias_corr_m = 1.0 - self.betas[0] ** (self.state["step"] + 1.0)
        else:
          bias_corr_m = 1.0
        
        ##Bias Corrector for Adaptive Learning Rat
        if self.bias_correction_decay:
           bias_corr_v = (1.0 - self.betas[1] ** (self.state["step"] + 1.0))
        else:
           bias_corr_v = 1.0

        for idx, p in enumerate(self.param_groups[0]["params"]):
            if p.grad is None:
                continue

            weight_decay = self.param_groups[0].get('weight_decay', 0)

            # Apply weight decay
            if weight_decay != 0.0:
                p.grad.data = p.grad.data.add(weight_decay, p.data)

            m = self.state["m"][idx]
            v_max = self.state["v_max"][idx]
            v = self.state["v"][idx]
            t_noise = self.state["t_noise"]

            # Perturbation Jin et al. (2017) approach
            if self.pert_norm != 0.0:
              if torch.norm(p.grad.data) < self.g_thres and self.state["step"] - t_noise > self.t_thres:
                t_noise = self.state["step"]; self.state["t_noise"] = t_noise;
                pert = torch.tensor(self.perturbation_ball(torch.numel(p.data), self.pert_norm)).to(device=self.device)
                p.data.add_(pert.reshape(p.data.shape))

            ## Exponential Moving Average for Momentum
            m.mul_(self.betas[0]).add_(p.grad.data, alpha=(1 - self.betas[0]))

            v.mul_(self.betas[1]).addcmul_(p.grad.data, p.grad.data, value=(1 - self.betas[1]))
            v_max = torch.maximum(v_max,v)

            if self.asme:
              denom = (v_max / bias_corr_v).sqrt().add_(self.eps)
            else:
              denom = (v / bias_corr_v).sqrt().add_(self.eps)

            step_size = (self.lr / denom)
            mhat = m / bias_corr_m
               
            ## Nesterov approach for ALR method follows from Dozat (2015)
            if self.nesterov:
              ghat = p.grad.data / bias_corr_m
              nesterov_momentum = torch.mul(self.betas[0], mhat).add_(ghat, alpha = (1 - self.betas[0]))
              update_vector_nesterov = torch.mul(nesterov_momentum, -step_size)
              p.data.add_(update_vector_nesterov)
            else:
               update_vector_classic = torch.mul(mhat, -step_size)
               p.data.add_(update_vector_classic)

            self.state["m"][idx] = m
            self.state["t_noise"] = t_noise
            self.state["v_max"][idx] = v_max
            self.state["v"][idx] = v

        self.state["step"] += 1

        return loss_value