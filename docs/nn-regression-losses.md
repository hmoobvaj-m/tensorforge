# Regression losses

TensorForge provides differentiable squared and absolute error
objectives through functional and module APIs.

## Public API

- `Tensor.abs()`
- `abs(tensor)`
- `nn.functional.mse_loss(prediction, target, reduction="mean")`
- `nn.functional.l1_loss(prediction, target, reduction="mean")`
- `nn.MSELoss(reduction="mean")`
- `nn.L1Loss(reduction="mean")`

## Mathematical definitions

Let the residual be the difference between a prediction and its target.

$$
r_i = \hat{y}_i - y_i
$$

### Mean squared error

$$
L = \frac{1}{N}\sum_{i=1}^{N}r_i^2
$$

The prediction gradient is

$$
\frac{\partial L}{\partial \hat{y}_i}
= \frac{2r_i}{N}
$$

Squared error gives larger residuals proportionally larger gradients.

### Mean absolute error

$$
L = \frac{1}{N}\sum_{i=1}^{N}|r_i|
$$

TensorForge selects the zero subgradient at zero.

$$
\frac{\partial L}{\partial \hat{y}_i}
= \frac{\operatorname{sign}(r_i)}{N}
$$

The target gradient is the negative of the prediction gradient
for both objectives.

## Reduction semantics

| Reduction | Result |
|---|---|
| none | Element-wise losses retaining input shape |
| sum | Scalar sum over all elements |
| mean | Scalar arithmetic mean over all elements |

Mean is the default reduction.

Mean reduction divides by the total element count, including
batch and feature dimensions.

Unreduced outputs support explicit upstream gradients through
the existing backward interface.

## Input contract

Predictions and targets must be TensorForge tensors with identical
shapes and matching floating-point dtypes.

Loss operations reject implicit broadcasting. This prevents
accidental pairwise comparisons between shapes such as `(B, 1)`
and `(B,)`.

Empty inputs support sum and unreduced loss calculations.
Mean reduction rejects empty inputs because the arithmetic
mean is undefined.

## Architecture

The functional API owns validation, residual calculation,
element-wise loss construction and reduction.

The module API stores the reduction configuration and delegates
computation to the functional API.

Both objectives compose existing differentiable tensor operations.

MSE reuses subtraction, multiplication and reduction.

L1 introduces a differentiable absolute value primitive with
an analytical sign-based pullback.

Neither objective requires a dedicated autograd engine or
a manually constructed Jacobian.

## Gradient ownership

Both predictions and targets participate in automatic
differentiation when gradient tracking is enabled.

Callers can detach targets when target gradients are unnecessary.

Loss modules contain no trainable parameters or registered buffers.

Training and evaluation modes produce identical loss calculations.

## Complexity

Each objective takes O(N) time for N elements.

Intermediate residuals and element-wise losses require O(N)
storage under the current eager execution model.

The absolute value pullback stores the sign of each input
when gradient tracking is active.

## Numerical considerations

Squared error can overflow when residuals exceed the representable
range of the selected floating-point dtype.

Absolute error is nondifferentiable at zero. Numerical gradient
checks use nonzero residuals, while dedicated unit tests verify
the selected subgradient convention.

## Applications

- Image reconstruction
- Coordinate regression
- Depth estimation
- Image denoising
- Keypoint localization
- Bounding box regression

## Verification

The regression loss test suite covers analytical examples,
invalid inputs, empty tensors, gradient accumulation, numerical
gradient checking and PyTorch forward and backward comparisons.

PyTorch remains an optional reference dependency.
