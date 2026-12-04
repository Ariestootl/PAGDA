<p align="center">
<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=25&duration=2500&pause=500&color=EBF700&width=435&lines=Welcome+to+PAGDA's+repository+%F0%9F%91%8B" alt="Typing SVG" /></a>
</p>

# ✨Perturbed Accelerated Gradient Descent with Adaptive learning rate (PAGDA): Formulation and applications in deep learning✨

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

⚡ **PAGDA** is a novel optimization algorithm designed to navigate non-convex landscapes efficiently. It extends the **Perturbed Accelerated Gradient Descent (PAGD)** algorithm proposed by [Jin et al. (2018)](https://proceedings.mlr.press/v75/jin18a/jin18a.pdf) by integrating an adaptive learning rate mechanism.

📝 **Author's Note:** The motivation behind PAGDA is straightforward: we wanted to combine the best of all worlds (acceleration, adaptive learning rate, and saddle-point escape) into a single optimizer. We want to make this accessible as soon as possible so everyone can try training great models with it.

⚠️ **A Note on Complexity:** While the concept is simple, the implementation is not. The algorithm introduces several new hyperparameters compared to standard optimizers. Tuning these parameters is non-trivial and may require careful experimentation.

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


## 📦 Implemented Variants
This repository contains two versions of the PAGDA optimizer, distinguished by their saddle-point escaping strategies:

1.  **PAGDA**
    * Integrates the adaptive learning rate with the standard **uniform perturbation** mechanism.
    * Follows the perturbation strategy proposed by [Jin et al. (2017)](http://proceedings.mlr.press/v70/jin17a/jin17a.pdf).

2.  **PAGDAv2**
    * An extended version that provides a user-configurable option for the perturbation type.
    * **Option A:** Uniform perturbation (Jin et al., 2017).
    * **Option B:** **Non-uniform perturbation**, proposed by [Guo et al. (2024)](https://doi.org/10.1016/j.jcmds.2024.100090).

## ⚙️ Hyperparameters & Configuration

`PAGDA` has several hyperparameters to control the interaction between Nesterov acceleration, adaptive learning rate, and the saddle-point escape mechanism. [[source]](https://github.com/Ariestootl/PAGDA/blob/main/Optimizers/PAGDA.py)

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
    bias_correction_decay=False,
    bias_correction_momentum=False,
    nce=True,
)
```
### 1. Standard Optimization Parameters
These parameters behave similarly to standard optimizers like `Adam` or `RMSprop`.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `lr` | `1e-4` | **Learning Rate.** The step size for the optimization updates. |
| `betas` | `(0.9, 0.999)` | **Coefficients.** Used for computing running averages of first and second order moments respectively (same as Adam). |
| `eps` | `1e-8` | **Epsilon.** A small term added to the denominator to improve numerical stability. |
| `weight_decay` | `1e-2` | **L2 Penalty.** Adds a weight decay term to the loss function which might help with overfitting issues. |

### 2. Perturbation & Saddle Escape Mechanism
These parameters control **when** and **how** the optimizer perturbs the weights to escape saddle points (based on *Jin et al., 2018* and *Guo et al. (2024)*).

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `g_thres` | `0.1` | **Gradient Threshold.** If the gradient norm drops below this value, the optimizer considers itself "stuck" and prepares to perturb. |
| `t_thres` | `10` | **Time Threshold.** The number of iterations the gradient must remain small before a perturbation is triggered. |
| `pert_norm` | `0.02` | **Perturbation Radius.** Controls the magnitude/radius of the noise added to the weights. |
| `rseed` | `42` | **Random Seed.** Fixes the seed for noise generation to ensure reproducibility. |

For these following parameters:
#### Negative Curvature Exploitation (NCE) parameters:
| Parameter | Default | Description |
| :--- | :--- | :--- | 
| `gamma` | `5` | *refer to [Jin et al. (2018)](https://proceedings.mlr.press/v75/jin18a/jin18a.pdf)* |
| `s` | `1e-4` | *refer to [Jin et al. (2018)](https://proceedings.mlr.press/v75/jin18a/jin18a.pdf)* |

#### Non uniform perturbation parameters (for PAGDAv2)
| Parameter | Default | Description |
| :--- | :--- | :--- |
| `t_count` | `100` | *refer to [Guo et al. (2024)](https://doi.org/10.1016/j.jcmds.2024.100090)* |
| `h` | `0.04` | *refer to [Guo et al. (2024)](https://doi.org/10.1016/j.jcmds.2024.100090)* |
| `alpha` | `5.0` | *refer to [Guo et al. (2024)](https://doi.org/10.1016/j.jcmds.2024.100090)* |

### 3. Algorithm Feature Flags (Booleans)
These flags enable or disable specific components of the hybrid algorithm.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `asme` | `True` | **Auxiliary Second Moment Estimate.** Enables the AMSGrad-style "max" memory to ensure non-increasing learning rates. |
| `nce` | `True` | **Negative Curvature Exploitation.** Enables NCE feature. |
| `alr` | `True` | **Adaptive Learning Rate.** Toggles the RMSprop-style adaptive elementwise scaling. |
| `bias_correction_decay` | `False` | Enables bias correction for the second moment estimate (similar to Adam). |
| `bias_correction_momentum`| `False` | Enables bias correction for the first moment estimate. |
| `ot` | `False` | **Optimization Type.** Specifies if the type of perturbation to be used is non-uniform. |

---

# 📄 License & Citation
This project and its computational source code are licensed under the **[MIT License](https://github.com/Ariestootl/PAGDA/blob/main/LICENSE)**.

If you find this repository or algorithm useful in your research, please cite our paper:

```sh
@article{PAGDA_2026,
  title={Perturbed Accelerated Gradient Descent with Adaptive Learning Rate},
  author={De Los Santos, Jose Aries E. and Mendoza, Renier G. and Mohammad, Rhudaina Z.},
  journal={Applied Soft Computing},
  year={2026},
  note={Under Peer Review}
}
``