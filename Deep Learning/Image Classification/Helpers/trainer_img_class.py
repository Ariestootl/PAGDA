import torch
import numpy as np

def train(data_loader:torch.utils.data.DataLoader,
               model:torch.nn.Module,
               loss_fn:torch.nn.Module,
               optimizer:torch.optim.Optimizer,
               calculate_accuracy,
               device: torch.device,
               loss_steps: int = 100,
               epoch = None):

  #Training
  train_loss, train_acc = 0, 0
  #Put Data into training Mode
  model.train()
  for batch, (X, y) in enumerate(data_loader):
    X, y = X.to(device), y.to(device)
    y_pred = model(X)
    loss = loss_fn(y_pred, y)
    train_loss += loss.item()
    train_acc += calculate_accuracy(y_true=y,
                             y_pred=y_pred.argmax(dim=1)) #from logits -> prediction labels
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

  train_loss = train_loss / len(data_loader)
  train_acc = train_acc / len(data_loader)
  if epoch is not None and epoch % loss_steps == 0:
    print(f"Training Loss: {train_loss:.5f} | Training Accuracy: {train_acc:.4f}%")
  return train_loss, train_acc

def test(data_loader: torch.utils.data.DataLoader,
              model: torch.nn.Module,
              loss_fn: torch.nn.Module,
              calculate_accuracy,
              device: torch.device,
              loss_steps: int = 100,
              epoch = None):

  #Testing
  test_loss, test_acc = 0, 0
  model.to(device)
  #Put Data into evaluation Mode
  model.eval()
  with torch.inference_mode():
    for X, y in data_loader:
      X,y = X.to(device), y.to(device)
      test_pred = model(X)
      loss = loss_fn(test_pred, y)
      test_loss += loss.item()
      test_acc += calculate_accuracy(y_true=y, y_pred=test_pred.argmax(dim=1))

    test_loss = test_loss / len(data_loader)
    test_acc = test_acc / len(data_loader)
    if epoch is not None and epoch % loss_steps == 0:
      print(f"Test Loss {test_loss:.5f} | Test Accuracy {test_acc:5f}%")
    return test_loss, test_acc

  #Functionizing training and testing loops Part 2

def train2(data_loader:torch.utils.data.DataLoader,
               model:torch.nn.Module,
               loss_fn:torch.nn.Module,
               optimizer:torch.optim.Optimizer,
               calculate_accuracy,
               device: torch.device,
               loss_steps: int = 100,
               epoch = None):

  #Training
  train_loss, train_acc = 0, 0
  #Put Data into training Mode
  model.train()
  for batch, (X, y) in enumerate(data_loader):
    X, y = X.to(device), y.to(device)
    y_pred = model(X)
    loss = loss_fn(y_pred, y)
    train_loss += loss.item()
    train_acc += calculate_accuracy(y_true=y,
                             y_pred=y_pred.argmax(dim=1)) #from logits -> prediction labels
    optimizer.zero_grad()
    loss.backward()
    _, _, step_size, _ = optimizer.step()

  train_loss = train_loss / len(data_loader)
  train_acc = train_acc / len(data_loader)
  if epoch is not None and epoch % loss_steps == 0:
    print(f"Training Loss: {train_loss:.5f} | Training Accuracy: {train_acc:.4f}%")
  return train_loss, train_acc, step_size


#Functionizing training and testing loops Part 2

def train3(data_loader:torch.utils.data.DataLoader,
               model:torch.nn.Module,
               loss_fn:torch.nn.Module,
               optimizer:torch.optim.Optimizer,
               calculate_accuracy,
               device: torch.device,
               loss_steps: int = 100,
               epoch = None):

  #Training
  train_loss, train_acc = 0, 0
  #Put Data into training Mode
  model.train()
  for batch, (X, y) in enumerate(data_loader):
    X, y = X.to(device), y.to(device)
    y_pred = None;
    def closure():
      nonlocal y_pred
      optimizer.zero_grad()
      y_pred = model(X)
      loss = loss_fn(y_pred,y)
      loss.backward()
      return loss

    _, loss_value, step_size, denom, _ = optimizer.step(closure)

    train_loss += loss_value.item()
    train_acc += calculate_accuracy(y_true=y,
                             y_pred=y_pred.argmax(dim=1)) #from logits -> prediction labels

  train_loss = train_loss / len(data_loader)
  train_acc = train_acc / len(data_loader)
  if epoch is not None and epoch % loss_steps == 0:
    print(f"Training Loss: {train_loss:.5f} | Training Accuracy: {train_acc:.4f}%")
  return train_loss, train_acc, step_size, denom