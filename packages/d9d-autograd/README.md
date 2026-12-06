# d9d-autograd

![PyPI - Version](https://img.shields.io/pypi/v/d9d-autograd)
![PyPI - License](https://img.shields.io/pypi/l/d9d-autograd)

**d9d-autograd** extends the PyTorch autograd engine. It splits a backward pass into the gradients of the inputs and the gradients of the weights, as split-backward pipeline schedules such as Zero Bubble need. It comes from the [d9d](https://github.com/d9d-project/d9d) training framework, but does not depend on it.

> [!WARNING]
> d9d-autograd is in alpha, so public APIs can change between minor releases. It is released together with d9d, under the same version. Read the [changelog](https://github.com/d9d-project/d9d/blob/main/CHANGELOG.md) before you upgrade.

## Install

```bash
pip install d9d-autograd
```
