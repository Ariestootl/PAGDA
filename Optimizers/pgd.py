# Perturbed Gradient Descent Jin et. al.(2017)

from __future__ import annotations
from typing import Iterable, Callable
import random
import torch

class PGD(torch.optim.Optimizer):
    """ Perturbed Gradient Descent algorithm.

    Notes
    _____

    See [1] for algorithm details.

    .. [1] Jin, Chi, et al. "How to escape saddle points efficiently."
    International conference on machine learning. PMLR, 2017.
    """

    def __init__(
            self,
            params: Iterable[torch.Tensor] | Iterable[dict],
            lr: float = 0.01,
            momentum: float = 0.0,
            g_thres: float = 0.1,
            t_thres: int = 10,
            pert_norm: float = 0.01,
            rseed: int = 42,
    ) -> None:
        """
        Attributes
        __________
        params
            Iterable of parameters to optimize or dicts defining
            parameter groups.
        lr
            Learning rate.
        g_thres
            Gradient norm threshold.
        t_thres
            Minimum number of iterations between two
            consequitive perturbation steps.
        pert_norm
            Norm of the perturbation.
        """
        self.lr = lr
        self.momentum = momentum
        self.g_thres = g_thres
        self.t_thres = t_thres
        self.pert_norm = pert_norm
        defaults = {}
        super(PGD, self).__init__(params, defaults)
        if len(self.param_groups) > 1:
            raise ValueError("PGD accepts only 1 parameter group.")
        self.params_numel = []
        for p in self.param_groups[0]["params"]:
            self.params_numel.append(torch.numel(p))
        self.d = sum(self.params_numel)
        self.device = self.param_groups[0]["params"][0].device
        random.seed(0)
        torch.manual_seed(rseed)

    def step(self, closure: Callable | None = None) -> None:
        """ Performing one step of the algorithm.

        Args
        ____
        closure
            A closure that reevaluates the model
            and returns the loss.
        """

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Initial state
        if not self.state:
            self.state["step"] = 0
            self.state["last_pert"] = None
            self.state["y"] = []
            for p in self.param_groups[0]["params"]:
                self.state["y"].append(torch.zeros_like(p, device=self.device))

        # Perturbation condition
        g_norm = 0
        for p in self.param_groups[0]["params"]:
            try:
                g_norm += p.grad.data.pow(2).sum()
            except:
                raise ValueError("Gradient is required for all parameters.")
        g_norm = g_norm ** 0.5
        pert_gap = self.t_thres + 1 if not self.state["last_pert"] else self.state["step"] - self.state["last_pert"]
        pert_cond = g_norm <= self.g_thres and pert_gap > self.t_thres

        # Apply perturbation or skip
        if pert_cond:
            pert = self.pert_norm * (torch.rand(1, device=self.device) ** (1 / self.d)) * \
                   torch.randn(self.d).to(device=self.device)
            c = 0
            for p, numel in zip(self.param_groups[0]["params"], self.params_numel):
                p.data.add_(pert[c: c + numel].reshape(p.shape))
                c += numel
            self.state["last_pert"] = self.state["step"]
        else:
            for i, p in enumerate(self.param_groups[0]["params"]):
                self.state["y"][i].mul_(self.momentum).add_(p.grad.data)
                p.data.add_(p.grad.data + self.momentum * self.state["y"][i], alpha=-self.lr)

        # Update state
        self.state["step"] += 1

        return loss