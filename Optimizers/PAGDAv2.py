from __future__ import annotations
from typing import Iterable, Callable, Union
import random
import torch
import numpy as np

class PAGDAv2(torch.optim.Optimizer):
    """
    Name: Perturbed Accelerated Gradient Descent Method with Adaptive Learning Rate (PAGDA)
    Coded by: Jose Aries E. De Los Santos
    Master of Science in Applied Mathematics
    Insitute of Mathematics, College of Science
    University of the Philippines Diliman

    Thesis Supervisors:
    1.) Renier G. Mendoza, Dr.rer.nat.
    2.) Rhudaina Z. Mohammad, Ph.D.
    """

    def __init__(
            self,
            params:  Iterable[torch.Tensor] | Iterable[dict],
            lr: float = 0.0001,
            betas: tuple[Union[float, torch.Tensor], Union[float, torch.Tensor]] = (0.9, 0.999),
            eps: float = 1e-08,
            gamma: float = 5,
            s: float = 1e-4,
            t_thres: int = 10,
            g_thres: float = 0.1,
            t_count: int = 100,
            h: float = 0.04,
            alpha: float = 5.0,
            pert_norm: float = 0.02,
            rseed: int = 42,
            weight_decay: float = 0.0,
            asme: bool = True,
            nce: bool = True,
            alr: bool = True,
            bias_correction_decay: bool = False,
            bias_correction_momentum: bool = False,
            pert_uniform_author: bool = False,
            ot: bool = False
    ) -> None:
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.gamma = gamma
        self.s = s
        self.t_thres = t_thres
        self.g_thres = g_thres
        self.t_count = t_count
        self.h = h
        self.alpha = alpha
        self.pert_norm = pert_norm
        self.weight_decay = weight_decay
        self.asme = asme
        self.nce = nce
        self.alr = alr
        self.bias_correction_decay = bias_correction_decay
        self.bias_correction_momentum = bias_correction_momentum
        self.pert_uniform_author = pert_uniform_author
        self.ot = ot
        defaults = {}
        super(PAGDAv2, self).__init__(params, defaults)
        if len(self.param_groups) > 1:
            raise ValueError("PAGDA accepts only 1 parameter group.")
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

    def NCE(self, xt_prev: torch.tensor ,xt: torch.tensor, vt, closure, s):
      """
      Negative Curvature Exploitation Algorithm

      Reference:
      
      """
      xt1 = xt.clone()
      if torch.norm(vt) >= s:
        xt1 = xt_prev
      else:
        # Perturbation vector
        delta = s * vt / torch.norm(vt)
        choices = [xt + delta, xt - delta]
        # Save the current state of parameters since we need to revert back later
        old_params = [p.clone().detach() for p in self.param_groups[0]['params']]

        # # Compute loss for each perturbed choice
        loss_values = [];
        try:
          for choice in choices:
            for p in self.param_groups[0]['params']:
              p.data.copy_(choice)

              # Compute the loss for the perturbed parameters
              with torch.enable_grad():
                  loss = closure()
                  loss_values.append(loss.item())

              # Restore original parameters
              for p, old_param in zip(self.param_groups[0]['params'], old_params):
                  p.data.copy_(old_param)

          # Select the choice with the minimal loss
          best_choice_idx = torch.argmin(torch.tensor(loss_values, device=self.device))
          xt1 = choices[best_choice_idx]
        except Exception:
          return xt1, torch.zeros_like(vt)           
      return xt1, torch.zeros_like(vt)

    def step(self, closure: Callable | None = None) -> None:
        """ Performing one step of the algorithm.

        Args
        ____
        closure
            A closure that reevaluates the model
            and returns the loss.
        """

        y_loss = None;
        loss_value = None;
        if closure is not None:
            with torch.enable_grad():
                loss_value = closure();

        # Initial state
        if not self.state:
          self.state["step"] = 0
          self.state["t_noise"] = -self.t_thres - 1
          self.state["m"] = []
          self.state["v_max"] = []
          self.state["v"] = []
          self.state["buffer"] = []
          for p in self.param_groups[0]["params"]:
            self.state["m"].append(torch.zeros_like(p, device=self.device))
            self.state["v_max"].append(torch.zeros_like(p, device=self.device))
            self.state["v"].append(torch.zeros_like(p, device=self.device))
            self.state["buffer"].append(p.clone().detach().reshape(-1).unsqueeze(0))
        
        if self.bias_correction_decay:
           bias_corr_v = (1 - self.betas[1] ** (self.state["step"] + 1))
        else:
           bias_corr_v = 1.0
        
        if self.bias_correction_momentum:
          bias_corr = ((1-self.betas[0]) / (1-self.betas[0] ** (self.state["step"] + 1)))
        else:
          bias_corr = 1.0
          
        for idx, p in enumerate(self.param_groups[0]["params"]):
            if p.grad is None:
                continue

            weight_decay = self.param_groups[0].get('weight_decay', 0)
            # Apply weight decay
            if weight_decay != 0:
                p.grad.data = p.grad.data.add(weight_decay, p.data)

            m = self.state["m"][idx]
            v_max = self.state["v_max"][idx]
            v = self.state["v"][idx]
            t_noise = self.state["t_noise"]

            if self.pert_norm != 0:
              if torch.norm(p.grad.data) < self.g_thres and self.state["step"] -  t_noise > self.t_thres:
                t_noise = self.state["step"]; self.state["t_noise"] = t_noise;

                ### ==== Non uniform Perturbation ==== ###
                if self.ot:
                    if self.state["step"] == 0:
                        probs = 0.5 * torch.ones_like(p)
                        signs = 2 * torch.bernoulli(probs) - 1.0
                    else:
                        p_flat = p.reshape(-1)
                        buffer = self.state["buffer"][idx][:-1]
                        n_l = torch.sum((p_flat - self.h <= buffer) & (buffer <= p_flat), dim=0)
                        n_r = torch.sum((p_flat + self.h >= buffer) & (buffer > p_flat), dim=0)
                        probs = (n_l ** self.alpha + 1.0) / (n_l ** self.alpha + 1.0 + n_r ** self.alpha + 1.0)
                        signs = 2 * torch.bernoulli(probs.reshape(p.shape)) - 1.0
                        pert = self.pert_norm / (self.d ** 0.5) * torch.rand(p.shape, device=self.device) * signs
                        p.data.add_(pert.reshape(p.data.shape))
                else:
                  ### ==== Uniform Perturbation ==== ###
                  if self.pert_uniform_author:
                    pert = torch.tensor(self.perturbation_ball(torch.numel(p.data), self.pert_norm)).to(self.device)
                  else:
                     pert = self.pert_norm * (torch.rand(1, device=self.device) ** (1 / self.d)) * torch.randn(self.d).to(device=self.device)
                  p.data.add_(pert.reshape(p.data.shape))
                   

            if self.bias_correction_momentum:
              updated_m = m * bias_corr
            else:
              updated_m = m
            y = p.data + torch.mul(self.betas[0], updated_m) #lookahead term
            #Clone the original data so we can revert back later for updating
            original_data = p.data.clone()
            #temporarily store look ahead term in p.data to we can take the gradient at the look ahead term
            p.data.copy_(y)

            if closure is not None:
              with torch.enable_grad():
                y_loss = closure()

            ygrad = p.grad.data.clone()

            ## Use Adaptive Learning Rate
            if self.alr:
                v.mul_(self.betas[1]).addcmul_(p.grad.data, p.grad.data, value=(1 - self.betas[1]))
                v_max = torch.maximum(v_max,v)
                if self.asme:
                  denom = (v_max / bias_corr_v).sqrt().add_(self.eps)
                else:
                  denom = (v / bias_corr_v).sqrt().add_(self.eps)
                step_size = self.lr / denom
            else:
               step_size = self.lr

            x = y + torch.mul(-step_size, p.grad.data)
            p.data.copy_(original_data)  # revert back to the original data
            m = x - p.data  # update the momentum buffer
            p.data.copy_(x)  # Update parameters
            
            if self.nce:
              if y_loss is not None and loss_value is not None:
                ygrad_1d = ygrad.view(-1)  # Reshape ygrad and (p.data - y) to 1D tensors
                diff_1d = (p.data - y).view(-1)
                if loss_value <= y_loss + torch.dot(ygrad_1d, diff_1d).item() - (self.gamma * torch.norm(p.data - y).item() ** 2) / 2:
                  print("NCE condition holds, thus triggered")
                  print(f"{loss_value} and {y_loss + torch.dot(ygrad_1d, diff_1d).item() - (self.gamma * torch.norm(p.data - y).item() ** 2) / 2}")
                  p.data, m = self.NCE(original_data, p.data, m, closure, self.s)

            self.state["m"][idx] = m
            self.state["t_noise"] = t_noise
            self.state["v_max"][idx] = v_max
            self.state["v"][idx] = v

        self.state["step"] += 1
        for idx, p in enumerate(self.param_groups[0]["params"]):
            self.state["buffer"][idx] = torch.cat(
                (self.state["buffer"][idx], p.clone().detach().reshape(-1).unsqueeze(0)), dim=0)[-self.t_count-1:]
            
        return y_loss, loss_value, step_size, torch.norm(m).item()
        # return loss_value