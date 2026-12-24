# Robust regression losses

TensorForge implements Smooth L1 and Huber loss for regression
problems that benefit from bounded local gradients.

Both objectives transition from a quadratic region near zero
to a linear region for larger residuals.

## Public API

- `nn.SmoothL1Loss(reduction="mean", beta=1.0)`
- `nn.HuberLoss(reduction="mean", delta=1.0)`
- `nn.functional.smooth_l1_loss(prediction, target, reduction="mean", beta=1.0)`
- `nn.functional.huber_loss(prediction, target, reduction="mean", delta=1.0)`

Threshold arguments are keyword-only.

## Residuals

The residual is the signed prediction error.

$$
r = \hat{y} - y
$$

## Smooth L1

For a positive threshold beta, the element-wise loss is

$$
L_\beta(r) =
\begin{cases}
\frac{r^2}{2\beta} & |r| < \beta \\
|r| - \frac{\beta}{2} & |r| \geq \beta
\end{cases}
$$

The local derivative is

$$
L'_\beta(r) =
\begin{cases}
r / \beta & |r| < \beta \\
\operatorname{sign}(r) & |r| \geq \beta
\end{cases}
$$

A zero beta delegates directly to L1 loss.

## Huber loss

For a positive threshold delta, the element-wise loss is

$$
L_\delta(r) =
\begin{cases}
\frac{1}{2}r^2 & |r| \leq \delta \\
\delta(|r|-\frac{\delta}{2}) & |r| > \delta
\end{cases}
$$

The local derivative is

$$
L'_\delta(r) =
\begin{cases}
r & |r| \leq \delta \\
\delta\operatorname{sign}(r) & |r| > \delta
\end{cases}
$$

## Relationship

For a common positive threshold t,

$$
\operatorname{Huber}_t(r)
=
t\operatorname{SmoothL1}_t(r)
$$

Both objectives are equivalent when t equals one.

## Continuity

Both functions and their first derivatives are continuous at
the transition points for positive thresholds.

Their second derivatives change discontinuously at those points.

## Shared implementation

Let a be the absolute residual and q be its clipped magnitude.

$$
a = |r|
$$

$$
q = \min(a,t)
$$

Huber loss can be expressed as

$$
(a-q/2)q
$$

Smooth L1 can be expressed as

$$
(a-q/2)(q/t)
$$

This formulation avoids evaluating a squared residual in the
linear region.

The implementation uses float64 intermediate calculations and
converts results back to the input dtype.

This favors numerical robustness at the cost of additional
temporary storage for lower precision inputs.

The final output and gradient remain subject to the numerical
limits of their respective dtypes.

## Autograd

The internal tensor operation records an analytical pullback
when gradient tracking is enabled.

The pullback stores the signed local slope and multiplies it
by the upstream gradient.

Prediction and target gradients propagate through the existing
subtraction operation.

The implementation supports differentiation through both inputs.

## Validation

- Beta must be finite and nonnegative.
- Delta must be finite and strictly positive.
- Boolean thresholds are rejected.
- Predictions and targets must have identical shapes.
- Predictions and targets must have matching floating-point dtypes.

The existing regression loss validation and reduction helpers
are reused.

## Reduction behavior

| Reduction | Behavior |
|---|---|
| none | Preserve element-wise losses |
| sum | Sum all elements |
| mean | Average all elements |

Empty inputs support none and sum reductions.

Mean reduction rejects empty inputs.

## Complexity

Forward execution requires O(N) time.

Backward execution requires O(N) time.

Gradient tracking stores O(N) local derivative information.

## Applications

- Bounding box regression
- Object localization
- Landmark prediction
- Depth estimation
- Robotic grasp coordinate prediction
- Regression with imperfect annotations

Thresholds should be selected in the units of the residuals.

## Verification

The test suite covers analytical gradients, transition boundaries,
invalid thresholds, numerical gradient checking, empty inputs,
large residuals, and PyTorch forward and backward comparisons.
