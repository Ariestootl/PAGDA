# PAGDA: Perturbed Accelerated Gradient Descent with Adaptive Learning Rate

**PAGDA** is a novel optimization algorithm designed to navigate non-convex landscapes efficiently. It extends the **Perturbed Accelerated Gradient Descent (PAGD)** algorithm proposed by [Jin et al. (2018)](https://proceedings.mlr.press/v75/jin18a/jin18a.pdf) by integrating an adaptive learning rate mechanism.

### Key Innovations
While PAGD relies on a fixed scalar step size, PAGDA incorporates the adaptive learning rate properties of **RMSprop** and **AMSGrad**. Specifically, it utilizes:
* The **adaptive learning rate mechanism** characteristic of RMSprop.
* An **auxiliary second moment estimate** (inspired by AMSGrad) to stabilize convergence and ensure the step size does not increase drastically in volatile landscapes.

This combination allows PAGDA to escape saddle points efficiently (via perturbation) while maintaining robust convergence rates on ill-conditioned curvature (via adaptivity).