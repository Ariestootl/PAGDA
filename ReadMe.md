# PAGDA: Perturbed Accelerated Gradient Descent with Adaptive Learning Rate

**PAGDA** is a novel optimization algorithm designed to navigate non-convex landscapes efficiently. It extends the **Perturbed Accelerated Gradient Descent (PAGD)** algorithm proposed by [Jin et al. (2018)](https://proceedings.mlr.press/v75/jin18a/jin18a.pdf) by integrating an adaptive learning rate mechanism.

**Author's Note:** The motivation behind PAGDA is straightforward: we wanted to combine the best of all worlds (acceleration, adaptivity, and saddle-point escape) into a single optimizer. I want to make this accessible ASAP so everyone can try training great models with it (if it really works! 🤞).

⚠️ **A Note on Complexity:** While the concept is simple, the implementation is not. The algorithm introduces several new hyperparameters compared to standard optimizers. Tuning these parameters is non-trivial and may require careful experimentation.

### Key Innovations
While PAGD relies on a fixed scalar step size, PAGDA incorporates the adaptive learning rate properties of **RMSprop** and **AMSGrad**. Specifically, it utilizes:
* The **adaptive learning rate mechanism** characteristic of RMSprop.
* An **auxiliary second moment estimate** (inspired by AMSGrad) to stabilize convergence and ensure the step size does not increase drastically in volatile landscapes.

This combination allows PAGDA to escape saddle points efficiently (via perturbation) while maintaining robust convergence rates on ill-conditioned curvature (via adaptivity).

### Comparison
| Feature | PAGD (Jin et al. 2018) | PAGDA (Ours) |
| :--- | :---: | :---: |
| **Momentum** | Nesterov | Nesterov |
| **Escaping Saddle Points** | Uniform Perturbation | Uniform Perturbation |
| **Learning Rate** | Fixed / Manual Decay | **Adaptive (RMSprop/AMSGrad style)** |


## Implemented Variants
This repository contains two versions of the PAGDA optimizer, distinguished by their saddle-point escaping strategies:

1.  **PAGDA**
    * Integrates the adaptive learning rate with the standard **uniform perturbation** mechanism.
    * Follows the perturbation strategy proposed by [Jin et al. (2017)](http://proceedings.mlr.press/v70/jin17a/jin17a.pdf).

2.  **PAGDAv2**
    * An extended version that provides a user-configurable option for the perturbation type.
    * **Option A:** Uniform perturbation (Jin et al., 2017).
    * **Option B:** **Non-uniform perturbation**, based on the anisotropic noise addition strategies proposed by [Guo et al. (2024)](https://doi.org/10.1016/j.jcmds.2024.100090).