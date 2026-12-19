<p align="center">
<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=25&duration=2500&pause=500&color=EBF700&width=435&lines=Welcome+to+PAGDA's+repository+%F0%9F%91%8B" alt="Typing SVG" /></a>
</p>

# 💻 Tech Stack & Work Environment

### ⚛️ Core Frameworks & Language
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)

### 📊 Benchmarking, Analytics & Scientific Computing
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-%230C55A5.svg?style=for-the-badge&logo=scipy&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-%235C3EE8.svg?style=for-the-badge&logo=opencv&logoColor=white)

### 🖥️ Development & OS Environments
![VS Code](https://img.shields.io/badge/VS%20Code-007ACC?style=for-the-badge&logo=visual-studio-code&logoColor=white)
![Ubuntu](https://img.shields.io/badge/Ubuntu-E95420?style=for-the-badge&logo=ubuntu&logoColor=white)
![Linux](https://img.shields.io/badge/Linux-FCC624?style=for-the-badge&logo=linux&logoColor=black)

# 👨‍🔬 About the Authors
This research is being developed and conducted by:

*   **[De Los Santos, Jose Aries E.](https://github.com/Ariestootl)**
*   **[Mendoza, Renier G.](https://math.upd.edu.ph/faculty/mendoza-renier)**
*   **[Mohammad, Rhudaina Z.](https://math.upd.edu.ph/faculty/mohammad-rhudaina)**


## 🏫 **Academic Affiliation**
**[Numerical Analysis Scientific Computing (NASC) Group](https://math.upd.edu.ph/research/numerical-analysis-and-scientific-computing)** | [Institute of Mathematics](), College of Science, University of the Philippines Diliman

# ✨PAGDA: Perturbed Accelerated Gradient Descent with Adaptive Learning Rate✨


>[!NOTE]
> ⚡ **PAGDA** is a first-order gradient-based optimization algorithm designed to navigate non-convex landscapes efficiently. It extends the **Perturbed Accelerated Gradient Descent (PAGD)** algorithm proposed by [Jin et al. (2018)](https://proceedings.mlr.press/v75/jin18a/jin18a.pdf) by integrating the RMSProp-style adaptive learning rate mechanism of AMSGrad by [Reddi et al. (2019)](https://arxiv.org/pdf/1904.09237).
>
>
>📝 **Author's Note:** The motivation behind PAGDA is straightforward: we wanted to combine the best of all worlds (acceleration, adaptive learning rate, and saddle-point escape) into a single optimizer. We want to make this accessible as soon as possible so everyone can try training great models with it.
>
>
> ⚠️ **A Note on Complexity:** While the concept is simple, the implementation is not. The algorithm introduces several new hyperparameters compared to standard optimizers. Tuning these parameters is non-trivial and may require careful experimentation.

## 💡 Key Innovations
While PAGD relies on a fixed scalar step size, PAGDA incorporates the adaptive learning rate properties of **RMSprop** and **AMSGrad**. Specifically, it utilizes:
* The **adaptive learning rate mechanism** characteristic of RMSprop.
* An **auxiliary second moment estimate** (inspired by AMSGrad) to stabilize convergence and ensure the step size does not increase drastically in volatile landscapes.

This combination allows PAGDA to escape saddle points efficiently (via perturbation) while maintaining robust convergence rates on ill-conditioned curvature (via adaptivity).

## Comparison
| Feature | PAGD (Jin et al. 2018) | PAGDA (Ours) |
| :--- | :---: | :---: |
| **Momentum** | Nesterov | Nesterov |
| **Escaping Saddle Points** | Uniform Perturbation | Uniform Perturbation |
| **Learning Rate** | Fixed / Manual Decay | **Adaptive (RMSprop/AMSGrad style)** |


## ⚙️ Hyperparameters & Configuration

> [!NOTE]
> `PAGDA` has several hyperparameters to control the interaction between Nesterov acceleration, adaptive learning rate, and the saddle-point escape mechanism. [[source]](https://github.com/Ariestootl/PAGDA/blob/main/Optimizers/PAGDA.py)

**Example Usage:**
```python
import torch
from Optimizers.PAGDA import PAGDA


class MLP(torch.nn.Module):
    """
    A simple MLP in PyTorch
    Input size: 28 x 28 = 784
    One hidden layer: 100 neurons
    Output size: 10 neurons
    """

    def __init__(
        self,
        input_shape: int = 28 * 28,
        output_shape: int = 10,
        hidden_units: int = 100,
    ):
        super().__init__()
        self.LinearStack = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(input_shape, hidden_units),
            torch.nn.ReLU(inplace=False),
            torch.nn.Linear(hidden_units, output_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.LinearStack(x)


torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP(input_shape=28 * 28, output_shape=10).to(device)

optimizer = PAGDA(
    params=model.parameters(),
    lr=1e-4,
    betas=(0.9, 0.999),
    s=1e-4,
    eps=1e-05,
    gamma=5,
    t_thres=10,
    g_thres=0.1,
    pert_norm=0.02,
    rseed=42,
    weight_decay=0.0,
    asme=True,
    nce=True,
)
```

### 1. Standard Optimization Parameters
Behave similarly to standard adaptive optimizers such as `Adam` or `RMSprop`.

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `lr` | `float` | `1e-4` | **Learning Rate.** Step size for parameter updates. |
| `betas` | `tuple[float, float]` | `(0.9, 0.999)` | **Moment Coefficients.** Decay rates for the running averages of the first and second moments (same as Adam). |
| `eps` | `float` | `1e-8` | **Epsilon.** Small constant added to the denominator for numerical stability. |
| `weight_decay` | `float` | `1e-2` | **Weight Decay.** Penalty applied to discourage overfitting. |

---

### 2. Perturbation & Saddle-Point Escape
Controls **when** and **how** weights are perturbed to escape saddle points (based on [Jin et al., 2017](https://proceedings.mlr.press/v70/jin17a/jin17a.pdf)).

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `g_thres` | `float` | `0.1` | **Gradient Threshold.** Triggers the "stuck" condition when the gradient norm drops below this value. |
| `t_thres` | `int` | `10` | **Time Threshold.** Consecutive iterations the gradient must remain below `g_thres` before perturbing. |
| `pert_norm` | `float` | `0.02` | **Perturbation Radius.** Magnitude of the random noise added to the weights. |
| `rseed` | `int` | `42` | **Random Seed.** Fixes noise generation for reproducible runs. |

#### Negative Curvature Exploitation (NCE)
> Only active when `nce=True`.

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `gamma` | `float` | `5` | **Curvature Threshold.** Controls when NCE triggers. |
| `s` | `float` | `1e-4` | **Momentum Threshold.** Momentum-norm cutoff used inside NCE. |

---

### 3. Feature Flags
Boolean switches to toggle individual components of the hybrid algorithm.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `asme` | `True` | **Auxiliary Second Moment Estimate.** Enables AMSGrad-style max memory for non-increasing effective learning rates. |
| `nce` | `True` | **Negative Curvature Exploitation.** Enables the NCE escape step (uses `gamma` and `s`). |
| `alr` | `True` | **Adaptive Learning Rate.** Toggles RMSprop-style elementwise scaling. |

# 📄 License & Citation
This project and its computational source code are licensed under the **[MIT License](https://github.com/Ariestootl/PAGDA/blob/main/LICENSE)**.

If you find this repository or algorithm useful in your research, please cite our paper:

```sh
@article{PAGDA,
  title={Perturbed Accelerated Gradient Descent with Adaptive learning rate (PAGDA): Formulation and applications in deep learning},
  author={De Los Santos, Jose Aries E. and Mendoza, Renier G. and Mohammad, Rhudaina Z.},
  journal={},
  year={2026},
  note={}
}
``
