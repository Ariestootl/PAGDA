
import torch
import numpy as np
import optuna
import os
import json

### Import State of the Art Optimizers
from PAGDA import PAGDA
from PAGDAv2 import PAGDAv2 
from PGD import PGD 
from PGDOT import PGDOT 
from Adan import Adan 
from Lion import Lion 
from PLion import PLion
from PADAM import PADAM

from optimize import optimize1, optimize2, optimize3, optimize_nonlinear2, optimize4

class OptimizerTuner:
    def __init__(self, 
                 optimizer_name, 
                 fun, 
                 x_init,
                 max_iter=2000, 
                 loss_steps=100, 
                 n_trials=50,
                 seed = 25, 
                 save_path="best_params", 
                 save_name=None):
        self.optimizer_name = optimizer_name
        self.fun = fun
        self.x_init = x_init
        self.max_iter = max_iter
        self.loss_steps = loss_steps
        self.n_trials = n_trials
        self.seed = seed
        self.save_path = save_path
        self.save_name = save_name or self.optimizer_name
        os.makedirs(save_path, exist_ok=True)
    
    def get_objective(self):
        def objective(trial):
            x = self.x_init.clone().detach().requires_grad_(True)

            # Hyperparameter Search Space (General Parameters)
            lr = trial.suggest_float("lr", 0.0001, 0.01)

        
            # Optimizer-specific parameters
            if self.optimizer_name == "PAGDA":
                beta1 = trial.suggest_float("beta1", 0.1, 0.9)
                beta2 = trial.suggest_float("beta2", 0.5, 0.999)
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.5)
                g_thres = trial.suggest_float("g_thres", 0.0001, 0.1)
                t_thres = trial.suggest_int("t_thres", 2, 50, step=2)
                gamma = trial.suggest_float("gamma", 1e-5, 0.1)
                s = trial.suggest_float("s", 1e-5, 0.01)

                # optimizer = PAGDA([x], 
                #                 lr=lr,
                #                 pert_norm=pert_norm,
                #                 g_thres=g_thres,
                #                 t_thres=t_thres,
                #                 betas=(beta1, beta2),
                #                 gamma=gamma,
                #                 s=s,
                #                 weight_decay=1e-2,
                #                 asme=True,
                #                 nce=True,
                #                 rseed=self.seed)

                optimizer = PAGDA([x], 
                                lr=lr,
                                pert_norm=pert_norm,
                                g_thres=g_thres,
                                t_thres=t_thres,
                                betas=(beta1, beta2),
                                gamma=gamma,
                                s=s,
                                weight_decay=1e-2,
                                asme=False,
                                nce=False,
                                bias_correction_decay=True,
                                bias_correction_momentum=True,
                                rseed=self.seed)
                
            elif self.optimizer_name == "PGD":
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.5)
                t_thres = trial.suggest_int("t_thres", 2, 50, step=2)
                g_thres = trial.suggest_float("g_thres", 0.0001, 0.1)
                optimizer = PGD([x], 
                                lr=lr, 
                                pert_norm=pert_norm, 
                                t_thres=t_thres, 
                                g_thres=g_thres,
                                rseed=self.seed)
            

            ###=================PADAM Experiments====================####
            elif self.optimizer_name == "PADAM":
                momentum = trial.suggest_float("momentum", 0.5, 0.9, step=0.1)
                decay = trial.suggest_float("decay", 0.55, 0.999)
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.5)
                t_thres = trial.suggest_int("t_thres", 2, 50, step=2)
                g_thres = trial.suggest_float("g_thres", 0.0001, 0.1)
                optimizer = PADAM([x],
                                  lr=lr,
                                  nesterov=True,
                                  asme=True,
                                  pert_norm=pert_norm,
                                  g_thres = g_thres,
                                  t_thres = t_thres,
                                  betas = (momentum, decay),
                                  rseed=self.seed
                )
            elif self.optimizer_name == "PADAM1":
                momentum = trial.suggest_float("momentum", 0.5, 0.9, step=0.1)
                decay = trial.suggest_float("decay", 0.55, 0.999)
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.5)
                t_thres = trial.suggest_int("t_thres", 2, 50, step=2)
                g_thres = trial.suggest_float("g_thres", 0.0001, 0.1)
                optimizer = PADAM([x],
                                  lr=lr,
                                  nesterov=True,
                                  pert_norm=pert_norm,
                                  asme=False,
                                  g_thres = g_thres,
                                  t_thres = t_thres,
                                  betas = (momentum, decay),
                                  rseed=self.seed
                )
            elif self.optimizer_name == "PADAM2":
                momentum = trial.suggest_float("momentum", 0.5, 0.9, step=0.1)
                decay = trial.suggest_float("decay", 0.55, 0.999)
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.5)
                t_thres = trial.suggest_int("t_thres", 2, 50, step=2)
                g_thres = trial.suggest_float("g_thres", 0.0001, 0.1)
                optimizer = PADAM([x],
                                  lr=lr,
                                  nesterov=False,
                                  pert_norm=pert_norm,
                                  asme=True,
                                  g_thres = g_thres,
                                  t_thres = t_thres,
                                  betas = (momentum, decay),
                                  rseed=self.seed
                )
            elif self.optimizer_name == "PADAM3":
                momentum = trial.suggest_float("momentum", 0.5, 0.9, step=0.1)
                decay = trial.suggest_float("decay", 0.55, 0.999)
                pert_norm = trial.suggest_float("pert_norm", 0.0001, 0.5)
                t_thres = trial.suggest_float("t_thres", 2, 50, step=2)
                g_thres = trial.suggest_float("g_thres", 0.0001, 0.1)
                optimizer = PADAM([x],
                                  lr=lr,
                                  nesterov=False,
                                  asme=False,
                                  g_thres=g_thres,
                                  pert_norm=pert_norm,
                                  t_thres=t_thres,
                                  betas=(momentum,decay),
                                  rseed=self.seed
                )
            ###=================PADAM Experiments====================####
            
            elif self.optimizer_name == "PAGD":
                momentum = trial.suggest_float("momentum", 0.1, 0.9)
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.5)
                t_thres = trial.suggest_int("t_thres", 2, 50, step=2)
                g_thres = trial.suggest_float("g_thres", 0.0001, 0.1)
                optimizer = PGD([x], 
                                lr=lr,
                                momentum=momentum,
                                pert_norm=pert_norm, 
                                t_thres=t_thres, 
                                g_thres=g_thres,
                                rseed=self.seed)
                
            elif self.optimizer_name == "PGDOT":
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.5)
                t_thres = trial.suggest_int("t_thres", 2, 50, step=2)
                g_thres = trial.suggest_float("g_thres", 0.0001, 0.1)
                h = trial.suggest_int("h", 5, 1e12, step=5)
                t_count = trial.suggest_int("t_count", 5, 100, step=5)
                optimizer = PGDOT([x], 
                                lr=lr, 
                                pert_norm=pert_norm, 
                                t_thres=t_thres, 
                                g_thres=g_thres,
                                h=h, 
                                t_count=t_count,
                                rseed=self.seed)
                
            elif self.optimizer_name == "PAGDOT":
                momentum = trial.suggest_float("momentum", 0.1, 0.9)
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.5)
                t_thres = trial.suggest_int("t_thres", 2, 50, step=2)
                g_thres = trial.suggest_float("g_thres", 0.0001, 0.1)
                h = trial.suggest_int("h", 5, 1e12, step=5)
                t_count = trial.suggest_int("t_count", 5, 100, step=5)
                optimizer = PGDOT([x], 
                                lr=lr, 
                                pert_norm=pert_norm, 
                                t_thres=t_thres, 
                                g_thres=g_thres,
                                momentum=momentum,
                                h=h, 
                                t_count=t_count,
                                rseed=self.seed)

            # Perform optimization and return the loss
            if self.optimizer_name == "PAGDA":
                results = optimize2(self.fun, x, optimizer, max_iter=self.max_iter, loss_steps=self.loss_steps)
            else:
                results = optimize1(self.fun, x, optimizer, max_iter=self.max_iter, loss_steps=self.loss_steps)
            
            trial.report(min(results["loss"]), step=trial.number)

            if trial.should_prune():
                raise optuna.TrialPruned()

            return min(results["loss"])
        return objective
    
    def run(self):
        study = optuna.create_study(direction='minimize',
                                    sampler=optuna.samplers.TPESampler(seed=self.seed),
                                    pruner=optuna.pruners.MedianPruner(n_warmup_steps=100))
        
        study.optimize(self.get_objective(), n_trials=self.n_trials)
        best_params = study.best_params
        filename = f"{self.optimizer_name.lower()}_best_params.json"
        path = os.path.join(self.save_path, filename)
        with open(path, "w") as f:
            json.dump(best_params, f, indent=4)

        return best_params
                