import torch
from tqdm.auto import tqdm

#Functionize the optimization process loop 1

def optimize1(fun, x, optimizer: torch.optim.Optimizer, max_iter = 2000, loss_steps=100):
  results = {"loss" : []}
  for i in tqdm(range(max_iter)):
    optimizer.zero_grad()
    loss = fun(x)
    loss.backward()
    optimizer.step()

    if i % loss_steps == 0:
        print(f"Step {i}, Loss: {loss.item()}")
    results["loss"].append(loss.item())
  return results

#Functionize optimization process loop 2
def optimize2(fun, x, 
              optimizer: torch.optim.Optimizer, 
              max_iter=100,
              max_grad_norm=None, 
              loss_steps=100,
              print_x_values=False,
              stopping_criterion=False,
              stopping_criterion_tol=1e-6,
              true_solution_criterion=False):

    results = {"loss": [],
               "x_vals": [],
               "step_size": [],
               "norm_m": []}
    
    grad_norm = None  # Initialize gradient norm

    def closure():  # Define closure without any arguments
        nonlocal grad_norm  # Use the outer variable grad_norm
        optimizer.zero_grad()
        results["x_vals"].append(x.clone().detach())
        loss = fun(x)
        loss.backward()
        # Clip gradients right after computing them
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_([x], max_norm=max_grad_norm)

        grad_norm = torch.norm(x.grad).item()
        return loss
    
    true_solution = torch.tensor([0.0, torch.sqrt(torch.tensor(5.0))], dtype=torch.float32, device=x.device)
    for i in tqdm(range(max_iter)):
      y_loss, loss_value, step_size, _ = optimizer.step(closure);

      if torch.isnan(y_loss):
        raise ValueError("NaN detected in loss_at_y")
      if torch.isnan(loss_value):
          raise ValueError("NaN detected in loss_value")

      if i % loss_steps == 0:
        if print_x_values:
            print(f"Iteration {i}, x: {x.detach().numpy()}, Loss: {loss_value.item():.8f}")
        else:
           print(f"Iteration: {i}, Current Loss: {loss_value.item()}, Look Ahead Loss {y_loss.item()}")
      results["loss"].append(loss_value.item())
      results["step_size"].append(step_size)

      ## If we want to trigger a stopping criterion
      if stopping_criterion:
          if grad_norm < stopping_criterion_tol:
              print(f"Stopping criterion met at iteration {i} with gradient norm {grad_norm:.8f}")
              break
      if true_solution_criterion:
          if torch.norm(x - true_solution) < stopping_criterion_tol:
              print(f"True solution criterion met at iteration {i} with x: {x.detach().numpy()}")
              break
      
    return results

# Perform the optimization
def optimize3(fun, x, optimizer: torch.optim.Optimizer, max_iter = 2000, loss_steps=100):
  results = {"loss": [],
             "x_vals": []}
  for i in range(max_iter):
    optimizer.zero_grad()
    results["x_vals"].append(x.clone().detach())
    loss = fun(x)
    loss.backward()
    optimizer.step()

    if i % loss_steps == 0:
        print(f"Iteration {i}: loss = {loss.item()}, x = {x.data.numpy()}")
    results["loss"].append(loss.item())
  return results


def optimize4(fun, x, 
              optimizer: torch.optim.Optimizer, 
              max_iter=100, 
              loss_steps=100,
              print_x_values=False,
              stopping_criterion=False,
              stopping_criterion_tol=1e-6,
              true_solution_criterion=False):

    results = {"loss": [],
               "x_vals": [],
               "step_size": [],
               "norm_m": []}
    
    true_solution = torch.tensor([0.0, torch.sqrt(torch.tensor(5.0))], dtype=torch.float32, device=x.device)
    grad_norm = None  # Initialize gradient norm
    for i in tqdm(range(max_iter)):
      optimizer.zero_grad()
      results["x_vals"].append(x.clone().detach())
      loss = fun(x)
      loss.backward()
      grad_norm = torch.norm(x.grad).item()
      optimizer.step()

      if i % loss_steps == 0:
        if print_x_values:
            print(f"Iteration {i}, x: {x.detach().numpy()}, Loss: {loss.item():.8f}")
        else:
           print(f"Iteration: {i}, Current Loss: {loss.item()}, Look Ahead Loss {y_loss.item()}")
      results["loss"].append(loss.item())

      ## If we want to trigger a stopping criterion
      if stopping_criterion:
          if grad_norm < stopping_criterion_tol:
              print(f"Stopping criterion met at iteration {i} with gradient norm {grad_norm:.8f}")
              break
      if true_solution_criterion:
          if torch.norm(x - true_solution) < stopping_criterion_tol:
              print(f"True solution criterion met at iteration {i} with x: {x.detach().numpy()}")
              break
      
    return results


#Functionize the optimization process loop 1

def optimize_nonlinear1(fun, a, b, w, l, s,
                       optimizer: torch.optim.Optimizer,
                       max_iter=14000,
                       loss_steps=1000):
    
    results = {
        "loss": [],
        "step_size": [],
    }
    
    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        loss = fun(a, b, w, l, s)
        loss.backward()
        optimizer.step()
            
        if i % loss_steps == 0:
            print(f"Step {i}, Loss: {loss.item():.8f}")
            
        results["loss"].append(loss.item())
        
    a_opt = a.detach().cpu().numpy()  
    b_opt = b.detach().cpu().numpy()
    w_opt = w.detach().cpu().numpy()
    l_opt = l.detach().cpu().numpy()
    
    return a_opt, b_opt, w_opt, l_opt, results

def optimize_nonlinear2(fun, a, b, w, l, s,
                       optimizer: torch.optim.Optimizer,
                       max_iter = 14000,
                       loss_steps = 1000):
    
    results = {"loss": [],
               "step_size": []}

    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        loss = fun(a, b, w, l, s)
        loss.backward()
        _, _, step_size, _ = optimizer.step()

        if i % loss_steps == 0:
            print(f"Step {i}, Loss: {loss.item():.8f}")
            
        results["loss"].append(loss.item())
        if torch.is_tensor(step_size):
            results["step_size"].append(step_size.detach().cpu().tolist())
        else:
            results["step_size"].append(step_size)

    a_opt = a.detach().cpu().numpy()
    b_opt = b.detach().cpu().numpy()
    w_opt = w.detach().cpu().numpy()
    l_opt = l.detach().cpu().numpy()
    
    return a_opt, b_opt, w_opt, l_opt, results