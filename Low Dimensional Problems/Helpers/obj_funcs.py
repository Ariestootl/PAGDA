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


def f1(x: torch.Tensor, 
       b_list=None, 
       H=None, 
       with_normed_term: bool = True, 
       N=10, p=10):
    '''
    Objective function for regularized quadratic problem.
    Define function to minimize (including N and power for L10 norm)
    '''
    np.random.seed(62)
    # Generate random defaults after the seed is set
    if b_list is None:
        b_list = torch.tensor(
            np.random.multivariate_normal(mean=np.zeros(2), cov=np.diag([0.1, 0.001]), size=10), 
            dtype=torch.float32
        )
        
    if H is None:
        H = torch.tensor(np.diag([1, -0.1]), dtype=torch.float32)
        
    quadratic_term = 0.5 * (x @ H @ x)
    linear_term = torch.sum(torch.matmul(b_list, x))
    normed_term = torch.sum(torch.abs(x).pow(p))
    if with_normed_term:
        value = quadratic_term + (1 / N) * linear_term + normed_term
    else:
        value = quadratic_term + (1 / N) * linear_term
    return value

def f1_plot(x : torch.tensor,
       b_list = torch.tensor(np.random.multivariate_normal(mean=np.zeros(2), cov=np.diag([0.1, 0.001]), size=10), dtype=torch.float32),
       H = torch.tensor(np.diag([1, -0.1]), dtype=torch.float32),
       N=10,
       p=10):
  # Reshape x to ensure it's a 2D tensor
  np.random.seed(62)
  x = x.view(-1, 1)
  #Calculate the quadratic term
  quadratic_term = 0.5 * torch.matmul(x, torch.matmul(H, x))
  # Calculate linear term
  linear_term = torch.sum(torch.matmul(b_list, x))
  #Calculate normed term
  normed_term = torch.sum(torch.abs(x).pow(p))
  value = quadratic_term  + (1 / N) * linear_term 
  return value

###Phase Retrieval

def f2(x,
       a_list=None,
       x_star=None,
       d=10,  
       N=200):
    '''
    Objective function for phase retrieval problem.
    '''
    np.random.seed(23)
    torch.manual_seed(23)
    torch.cuda.manual_seed(23)
    if x_star is None:
        x_star = np.random.multivariate_normal(mean=np.zeros(d), cov=np.eye(d) / d, size=1).reshape(-1,1)
        x_star = torch.tensor(x_star, dtype=torch.float32)

    if a_list is None:
        a_list = np.random.multivariate_normal(mean=np.zeros(d), cov=np.eye(d), size=N)
        a_list = torch.tensor(a_list, dtype=torch.float32)
        
    total = torch.sum((torch.matmul(a_list, x).pow(2) - torch.matmul(a_list, x_star).pow(2)).pow(2))
    value = (1 / N) * total
    return value


### For Demonstration of Escape from Saddle points
def nonconf(t, saddle_only=False):
    x, y = t[0], t[1]
    if saddle_only:
       return x**2 - y**2 
    else:
        return x**2 - y**2 + 0.1 * (x**4 + y**4)


### Octopus Function

'''
Objective Function code from: https://github.com/rafflesintown/escape-saddle-points-2pt/blob/main/my_f_utils.py
Ren, Z., Tang, Y., & Li, N. (2022). Escaping saddle points in zeroth-order optimization: the power of two-point estimators.
In arXiv [math.OC]. http://arxiv.org/abs/2209.13555
'''

# Define constants
tau = np.exp(1)
L = np.exp(1)
# L = 1
k = 1  # Example value for k
# nu = -4 * L * tau**2 + 4 * L * tau**2  # Example value for nu

# Anti-derivative of p
def anti_der_p(xi):
    c0 = -2. * k * tau
    c1 = -2. * k
    S = (-4. * L * tau - (-2.*k * tau))/ (tau)
    c2 = (3 * S - 2. * L - 2. *(-2. * k))/(tau)
    c3 = - (2. * S - 2. * L - (-2. * k))/(tau)**2
    delta_x = (xi - tau)
    return c0*delta_x + c1 * delta_x**2/2. + c2 * delta_x**3/3. + c3 * delta_x**4/4.

# Functions g1, g2, and g
def g1(xi):
    return anti_der_p(xi) - anti_der_p(tau) - k * tau**2

def g2(xi):
    ratio1 = (10. * (L + k) *(xi - 2. * tau)**3)/tau**3
    ratio2 = (15. * (L + k) * (xi - 2*tau)**4)/tau**4
    ratio3 = (6. * (L + k) * (xi - 2*tau)**5)/tau**5
    return -k - ratio1 - ratio2 - ratio3

def g(xi1, xi2):
    return g1(xi1) + g2(xi1) * xi2**2

# Objective function
# def du(x):
#     x_abs = torch.abs(x)
#     i_first = len(x)
#     f_x = torch.tensor(0.0)
#     nu = -g1(2 * tau) + 4*L * tau**2

#     for i in range(len(x)):
#         if x_abs[i] <= 2 * tau:
#             i_first = i
#             break

#     for j in range(i_first):  # this is done in all cases
#         if x[j] >= 0:
#             f_x += L * (x[j] - 4.0 * tau)**2
#         else:
#             f_x += L * (x[j] + 4.0 * tau)**2

#     if i_first < len(x):
#         if x_abs[i_first] <= tau:  # case 1
#             f_x -= k * x[i_first]**2
#             for j in range(i_first+1, len(x)):
#                 f_x += L * x[j]**2
#         elif tau <= x_abs[i_first] <= 2*tau:  # case 2
#             if x[i_first] >= 0:
#                 if i_first + 1 < len(x):
#                     f_x += g(x[i_first], x[i_first+1])
#                 else:
#                     f_x += g(x[i_first], torch.tensor(0.0))
#             else:
#                 if i_first + 1 < len(x):
#                     f_x += g(-x[i_first], x[i_first + 1])
#                 else:
#                     f_x += g(-x[i_first], torch.tensor(0.0))
#             for j in range(i_first+2, len(x)):
#                 f_x += L * x[j]**2
#     elif i_first == len(x)-1:
#         if x_abs[i_first] <= tau:  # case 1
#             f_x -= k * x[i_first]**2
#         elif tau <= x_abs[i_first] <= 2*tau:  # case 2
#             if x[i_first] >= 0:
#                 f_x += g1(x[i_first])
#             else:
#                 f_x += g1(-x[i_first])
#     f_x -= i_first * nu
#     return f_x

def du(x):
    x_abs = torch.abs(x)
    d = len(x)
    f_x = torch.tensor(0.0, device=x.device)
    nu = -g1(2 * tau) + 4 * L * tau**2

    # Find the first i such that |x[i]| <= 2τ
    for i_first in range(d):
        if x_abs[i_first] <= 2 * tau:
            break
    else:
        i_first = d  # all entries are in the funnel region

    # Funnel region before i_first
    for j in range(i_first):
        sign = 1.0 if x[j] >= 0 else -1.0
        f_x += L * (x[j] - 4.0 * tau * sign)**2

    # Handle the transition region (i_first)
    if i_first < d:
        xi = x[i_first]
        xi_abs = x_abs[i_first]

        if xi_abs <= tau:
            # Case 1: saddle region
            f_x -= k * xi**2
            for j in range(i_first + 1, d):
                f_x += L * x[j]**2

        elif tau < xi_abs <= 2 * tau:
            # Case 2: transition region
            x_next = x[i_first + 1] if i_first + 1 < d else torch.tensor(0.0, device=x.device)
            if xi >= 0:
                f_x += g(xi, x_next)
            else:
                f_x += g(-xi, x_next)

            for j in range(i_first + 2, d):
                f_x += L * x[j]**2

    # Case: i_first == d-1 and xi_abs <= 2τ
    elif i_first == d:
        pass  # all in the funnel region — no transition or saddle
    elif i_first == d - 1:
        xi = x[i_first]
        xi_abs = x_abs[i_first]
        if xi_abs <= tau:
            f_x -= k * xi**2
        elif tau < xi_abs <= 2 * tau:
            f_x += g1(xi.abs())

    # Final offset
    f_x -= i_first * nu
    return f_x