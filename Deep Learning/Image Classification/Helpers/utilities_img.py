import os
import torch
import math
import numpy as np
from tqdm.auto import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score

def load_checkpoint(checkpoint_path, model, device: torch.device, inc_scores: bool = False):
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        print("Checkpoint loaded successfully.")
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        # Using .get() prevents KeyError if metrics weren't saved directly at root
        results = checkpoint.get("results", {})
        if inc_scores:
            f1 = checkpoint.get("f1", None)
            precision = checkpoint.get("precision", None)
            recall = checkpoint.get("recall", None)
            return model, results, f1, precision, recall
        else:
            return model, results, None, None, None
    else:
        print(f"Checkpoint not found at {checkpoint_path}")
        return model, None, None, None, None

#Define Accuracy Metric for image classification
def calculate_accuracy(y_true, y_pred):
  correct = torch.eq(y_true, y_pred).sum().item()
  accuracy = (correct / len(y_pred)) * 100
  return accuracy


def initials(data: dict,
             add: bool,
             initial_train_loss: float,
             initial_test_loss: float,
             initial_train_accu: float,
             initial_test_accu: float):
    for i in range(1,13):
        results_dict = data["results"]
        if add == True:
            results_dict["train_loss"].insert(0, initial_train_loss)
            results_dict["test_loss"].insert(0, initial_test_loss)
            results_dict["train_accu"].insert(0, initial_train_accu)
            results_dict["test_accu"].insert(0, initial_test_accu)
        else:
            if "train_loss" in results_dict and results_dict["train_loss"]:
                del results_dict["train_loss"][0]
            elif "test_loss" in results_dict and results_dict["test_loss"]:
                del results_dict["test_loss"][0]
        # print(list(results_dict.values())[0])
        first_key = list(results_dict.keys())[0]
        print(f"Key: {first_key}, Value: {results_dict[first_key]}")


def calculate_metric(y_true, y_pred, average="weighted"): ##--> Choose 'micro', 'macro', or 'weighted'
    # Convert logits to predicted class labels if necessary
    if y_pred.dim() > 1:
        y_pred = torch.argmax(y_pred, dim=1)

    # Move to CPU and convert to numpy arrays if necessary
    y_true = y_true.cpu().numpy()
    y_pred = y_pred.cpu().numpy()

    # Calculate F1 score
    f1 = f1_score(y_true, y_pred, average=average)  
    precision = precision_score(y_true, y_pred, average=average)
    recall = recall_score(y_true, y_pred, average=average)
    
    return f1, precision, recall



import torch

def infer(data_loader: torch.utils.data.DataLoader,
          model: torch.nn.Module,
          test_data,
          device: torch.device):
    
    model = model.to(device)
    model.eval()

    y_preds = []
    y_probs = []

    with torch.inference_mode():
        for X, _ in data_loader:
            X = X.to(device)
            y_logit = model(X)
            y_prob = torch.softmax(y_logit, dim=1)
            y_pred = y_prob.argmax(dim=1)

            # Keep tensors on CPU to keep VRAM clean
            y_preds.append(y_pred.cpu())
            y_probs.append(y_prob.cpu())

    y_preds = torch.cat(y_preds)
    y_probs = torch.cat(y_probs)

    if hasattr(test_data, "targets"):
        targets = test_data.targets
        test_targets_tensor = targets if isinstance(targets, torch.Tensor) else torch.tensor(targets)
    else:
        test_targets_tensor = torch.tensor([y for _, y in test_data])


    model.cpu()
    return test_targets_tensor, y_preds, y_probs


# def infer(data_loader, model, device):
#     y_targets = []
#     y_preds = []
#     model.eval()
    
#     with torch.inference_mode():
#         for X, y in data_loader:
#             X = X.to(device)
#             y_logit = model(X)
#             y_pred = torch.softmax(y_logit, dim=1).argmax(dim=1)
            
#             # Store targets and predictions on CPU
#             y_targets.append(y.cpu())
#             y_preds.append(y_pred.cpu())

#     # Concatenate all batches into single Tensors
#     y_targets = torch.cat(y_targets)
#     y_preds = torch.cat(y_preds)
    
#     return y_targets, y_preds