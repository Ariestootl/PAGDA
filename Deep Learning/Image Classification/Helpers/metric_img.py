import os
import torch
import math
import numpy as np
from tqdm.auto import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score

def make_predictions(
    model: torch.nn.Module,
    data: list,
    device: torch.device
    ):
  pred_probs = [];
  model.eval()
  with torch.inference_mode():
    for sample in data:
      sample = torch.unsqueeze(sample, dim=0).to(device)
      pred_logit = model(sample)
      pred_prob = torch.softmax(pred_logit.squeeze(), dim=0)
      pred_probs.append(pred_prob.cpu())
  return torch.stack(pred_probs)
