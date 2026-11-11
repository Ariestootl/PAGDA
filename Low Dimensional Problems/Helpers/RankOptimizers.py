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

class RankOptimizers:
    def __init__(self,
                 optimizers_list,
                 fun, 
                 x_init,
                 max_iter=3000, 
                 loss_steps=100, 
                 n_trials=50,
                 seed = 25, 
                 save_path="best_params", 
                 save_name=None):
        self.optimizers_list = optimizers_list
        self.fun = fun
        self.x_init = x_init
        self.max_iter = max_iter
        self.loss_steps = loss_steps
        self.n_trials = n_trials
        self.seed = seed
        self.save_path = save_path
        self.save_name = save_name 
        os.makedirs(save_path, exist_ok=True)
    
    def get_objective(self):
        def objective(trial):
            x = self.x_init.clone().detach().requires_grad_(True)

            # Choose an optimizer randomly from the list for each trial
            optimizer_name = trial.suggest_categorical("optimizer_type", self.optimizers_list)

            # optimizer_name = trial.suggest_categorical("optimizer_type", ["PAGDA", 
            #                                                       "Adam", 
            #                                                       "RMSprop", 
            #                                                       "GD",
            #                                                       "NAGD",
            #                                                       "AMSGrad",
            #                                                       "LION",
            #                                                       "PGD",
            #                                                       "PAGD",
            #                                                       "PGDOT",
            #                                                       "PAGDOT",
            #                                                       "Adan"])

            # Hyperparameter Search Space (General Parameters) for all optimizers
            lr = trial.suggest_float("lr", 0.0001, 0.001)
            weight_decay = trial.suggest_float("weight_decay", 0.001, 0.1)

        
            # Optimizer-specific parameters
            ## ========> PAGDA <========
            if  optimizer_name == "PAGDA":
                beta = trial.suggest_float("beta", 0.5, 0.9)
                beta2 = trial.suggest_float("beta2", 0.85, 0.999)
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.1)
                g_thres = trial.suggest_float("g_thres", 0.001, 0.1)
                t_thres = trial.suggest_int("t_thres", 10, 50, step=5)
                gamma = trial.suggest_float("gamma", 1e-5, 0.1)
                s = trial.suggest_float("s", 1e-5, 0.01)
                optimizer = PAGDA([x], 
                                lr=lr,
                                pert_norm=pert_norm,
                                g_thres=g_thres,
                                t_thres=t_thres,
                                betas=(beta, beta2),
                                gamma=gamma,
                                s=s,
                                weight_decay=1e-2,
                                asme=True,
                                nce=True)
            ## ========> Adan <========
            elif optimizer_name == "Adan":
                beta = trial.suggest_float("beta", 0.5, 0.9)
                beta2 = trial.suggest_float("beta2", 0.85, 0.999)
                optimizer = Adan([x], 
                                lr=lr,
                                weight_decay=weight_decay,
                                betas=(beta, beta, beta2))
            ## ========> Lion <========
            elif optimizer_name == "Lion":
                beta = trial.suggest_float("beta", 0.5, 0.9)
                beta2 = trial.suggest_float("beta2", 0.85, 0.999)
                optimizer = Lion([x], 
                                lr=lr, 
                                weight_decay=weight_decay, 
                                betas=(beta, beta2))
            ## ========> PGD <========
            elif optimizer_name == "PGD":
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.1)
                t_thres = trial.suggest_int("t_thres", 10, 50, step=5)
                g_thres = trial.suggest_float("g_thres", 0.001, 0.1)
                optimizer = PGD([x], 
                                lr=lr, 
                                pert_norm=pert_norm, 
                                t_thres=t_thres, 
                                g_thres=g_thres)
            ## ========> PAGD <========
            elif optimizer_name == "PAGD":
                momentum = trial.suggest_float("momentum", 0.5, 0.9)
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.1)
                t_thres = trial.suggest_int("t_thres", 10, 50, step=5)
                g_thres = trial.suggest_float("g_thres", 0.001, 0.1)
                optimizer = PGD([x], 
                                lr=lr,
                                momentum=momentum,
                                pert_norm=pert_norm, 
                                t_thres=t_thres, 
                                g_thres=g_thres)
            ## ========> PGDOT <========
            elif optimizer_name == "PGDOT":
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.1)
                t_thres = trial.suggest_int("t_thres", 10, 50, step=5)
                g_thres = trial.suggest_float("g_thres", 0.001, 0.1)
                h = trial.suggest_int("h", 5, 100, step=5)
                t_count = trial.suggest_int("t_count", 2, 50, step=2)
                optimizer = PGDOT([x], 
                                lr=lr, 
                                pert_norm=pert_norm, 
                                t_thres=t_thres, 
                                g_thres=g_thres,
                                h=h, 
                                t_count=t_count)
            ## ========> PAGDOT <========
            elif optimizer_name == "PAGDOT":
                momentum = trial.suggest_float("momentum", 0.5, 0.9)
                pert_norm = trial.suggest_float("pert_norm", 0.001, 0.1)
                t_thres = trial.suggest_int("t_thres", 10, 50, step=5)
                g_thres = trial.suggest_float("g_thres", 0.001, 0.1)
                h = trial.suggest_int("h", 5, 100, step=5)
                t_count = trial.suggest_int("t_count", 2, 20, step=2)
                optimizer = PGDOT([x], 
                                lr=lr, 
                                pert_norm=pert_norm, 
                                t_thres=t_thres, 
                                g_thres=g_thres,
                                momentum=momentum,
                                h=h, 
                                t_count=t_count)
            else:
                ## ========> RMSProp <========
                if optimizer_name == "RMSprop":
                        alpha = trial.suggest_float("alpha", 0.85, 0.999)
                        optimizer = torch.optim.RMSprop([x], 
                                                        lr=lr, 
                                                        alpha = alpha, 
                                                        eps=1e-08)
                ## ========> Adam <========
                elif optimizer_name == "Adam":
                    beta = trial.suggest_float("beta", 0.5, 0.9)
                    beta2 = trial.suggest_float("beta2", 0.85, 0.999)
                    optimizer = torch.optim.Adam([x], 
                                                 lr=lr, 
                                                 betas=(beta, beta2), 
                                                 weight_decay=weight_decay)
                ## ========> GD <========
                elif optimizer_name == "GD":
                    optimizer = torch.optim.SGD([x], 
                                                lr=lr)
                ## ========> NAGD <========
                elif optimizer_name == "NAGD":
                    momentum = trial.suggest_float("momentum", 0.5, 0.9)
                    optimizer = torch.optim.SGD([x], 
                                                lr=lr, 
                                                momentum=momentum, 
                                                weight_decay=weight_decay, 
                                                nesterov=True)
                ## ========> AMSGrad <========
                elif optimizer_name == "AMSGrad":
                    beta = trial.suggest_float("beta", 0.5, 0.9)
                    beta2 = trial.suggest_float("beta2", 0.85, 0.999)
                    optimizer = torch.optim.Adam([x], 
                                                 lr=lr, 
                                                 betas=(beta, beta2), 
                                                 weight_decay=weight_decay, 
                                                 amsgrad=True)
            
            # Perform optimization and return the loss
            if optimizer_name == "PAGDA":
                results = optimize2(self.fun, x, optimizer, max_iter=self.max_iter, loss_steps=self.loss_steps)
            else:
                results = optimize1(self.fun, x, optimizer, max_iter=self.max_iter, loss_steps=self.loss_steps)
            
            trial.report(min(results["loss"]), step=trial.number)

            if trial.should_prune():
                raise optuna.TrialPruned()

            return min(results["loss"])
        return objective
    
    def run(self):
        # Create an Optuna study
        study = optuna.create_study(direction='minimize',
                                    sampler=optuna.samplers.TPESampler(seed=self.seed),
                                    pruner=optuna.pruners.MedianPruner(n_warmup_steps=100))
        
        # Start the optimization process
        study.optimize(self.get_objective(), n_trials=self.n_trials)

        # Rank optimizers based on the best trials
        best_trials = []
        for trial in study.trials:
            optimizer_name = trial.params["optimizer_type"]  # Fetch optimizer name from trial parameters
            best_trials.append((optimizer_name, trial))

        # Sort trials by loss value (minimizing the loss)
        sorted_trials = sorted(best_trials, key=lambda x: x[1].value)

        # Output the results
        for i, (optimizer_name, trial) in enumerate(sorted_trials):
            print(f"Optimizer: {optimizer_name}")
            print(f"Rank {i + 1}:")
            print(f"Best Loss: {trial.value}")
            print("Hyperparameters:")
            for key, value in trial.params.items():
                print(f" {key}: {value}")
            print("--" * 20)
            