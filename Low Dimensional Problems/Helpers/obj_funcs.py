import torch
import numpy as np
import math
from scipy import special

#Staircase or Stair Function [Guo et. al., (2022 or 2024)]
def f(r, L=1, N=4):
  if r >= 0 and r < 0.5 * L:
    return r**3
  elif 0.5 * L <= r < N*L + 0.5*L:
    for n in range(1, N+1):
      if r >= n*L - 0.5*L and r < n*L + 0.5*L:
        return (r - n*L)**3 + 0.25 * n * L**3
  elif r >= N*L + 0.5*L:
      return (r - N*L)**3 + 0.25 * N * L**3
  else:
      raise ValueError(f"Input {r} is out of range [0, {N*L + 0.5*L})")

def staircase(x):
  """
  Defining an Objective Function
  """
  sum = 0
  d = x.shape[0]
  for i in range(d):
    sum = sum + x[i]**2
  out = sum/d
  fin = f(out)
  return fin


### Airy Function

#Define the Objective Function
from scipy import special

# Define the true y function using Airy function
def ytrue(x, omega=3.2, s0=3):
    ai, _, _, _ = special.airy((omega * (x - s0)).detach().numpy())
    return torch.tensor(ai, dtype=torch.float32)

def ystar(x, omega=3.2, s0=3):
    N = len(x)
    y = torch.zeros(N, dtype=torch.float32)
    for i in range(N):
        y[i] = ytrue(x[i], omega, s0)
    return y

def yhat(a, b, w, l, s):
    N = len(s)
    M = len(a)
    y = torch.zeros(N, dtype=torch.float32)
    for i in range(N):
        inner_sum = 0
        for m in range(M):
            inner_sum += (a[m] * torch.cos(l[m] * s[i]) + b[m] * torch.sin(l[m] * s[i])) * torch.exp(w[m] * s[i])
        y[i] = inner_sum
    return y

# Define the objective function
def obj(a, b, w, l, s, omega=3.2, s0=3):
    y_hat = yhat(a, b, w, l, s)
    y_star = ystar(s)
    return torch.mean((y_hat - y_star) ** 2)


##Regularized Quadratic Function
# Define function to minimize (including N and power for L10 norm)
def f1(x : torch.tensor,
       b_list = torch.tensor(np.random.multivariate_normal(mean=np.zeros(2), cov=np.diag([0.1, 0.001]), size=10), dtype=torch.float32),
       H = torch.tensor(np.diag([1, -0.1]), dtype=torch.float32),
       N=10,
       p=10):
  #Calculate the quadratic term
  quadratic_term = 0.5 * torch.matmul(x.T, torch.matmul(H, x))
  # Calculate linear term
  linear_term = torch.sum(torch.matmul(b_list, x))
  #Calculate normed term
  normed_term = torch.sum(torch.abs(x).pow(p))
  value = quadratic_term  + (1 / N) * linear_term + normed_term
  return value

def f1_plot(x : torch.tensor,
       b_list = torch.tensor(np.random.multivariate_normal(mean=np.zeros(2), cov=np.diag([0.1, 0.001]), size=10), dtype=torch.float32),
       H = torch.tensor(np.diag([1, -0.1]), dtype=torch.float32),
       N=10,
       p=10):
  # Reshape x to ensure it's a 2D tensor
  x = x.view(-1, 1)
  #Calculate the quadratic term
  quadratic_term = 0.5 * torch.matmul(x.T, torch.matmul(H, x))
  # Calculate linear term
  linear_term = torch.sum(torch.matmul(b_list, x))
  #Calculate normed term
  normed_term = torch.sum(torch.abs(x).pow(p))
  value = quadratic_term  + (1 / N) * linear_term 
  return value

###Phase Retrieval
# Set parameters
d = 10
N = 200

# Generate x* from N(0, I_d/d)
x_star = np.random.multivariate_normal(mean=np.zeros(d), cov=np.eye(d) / d, size=1).reshape(-1,1)
x_star = torch.tensor(x_star, dtype=torch.float32)

# Generate a_i's from N(0, I_d)
a_list = np.random.multivariate_normal(mean=np.zeros(d), cov=np.eye(d), size=N)
a_list = torch.tensor(a_list, dtype=torch.float32)

def f2(x,
       a_list = a_list,
       x_star = x_star,
       N = N):
  sum =  torch.sum((torch.matmul(a_list, x).pow(2) - torch.matmul(a_list, x_star).pow(2)).pow(2))
  value = (1/N) * sum
  return value


### For Demonstration of Escape from Saddle points
def nonconf(t, saddle_only=False):
    x, y = t[0], t[1]
    if saddle_only:
       return x**2 - y**2 
    else:
        return x**2 - y**2 + 0.1 * (x**4 + y**4)