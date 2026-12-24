# Binary cross-entropy

TensorForge provides binary classification objectives for both
probabilities and raw logits.

## Public API

- `nn.BCELoss(reduction="mean")`
- `nn.BCEWithLogitsLoss(reduction="mean")`
- `nn.functional.binary_cross_entropy(prediction, target, reduction="mean")`
- `nn.functional.binary_cross_entropy_with_logits(prediction, target, reduction="mean")`

## Statistical foundation

The Bernoulli probability mass function is

$$
P(y \mid p) = p^y(1-p)^{1-y}
$$

Taking the negative logarithm produces binary cross-entropy.

$$
L(p,y) = -y\log(p)-(1-y)\log(1-p)
$$

Minimizing this objective corresponds to maximum likelihood
estimation for independent Bernoulli observations.

Fractional targets represent soft labels.

## Probability-based BCE

Predictions must be finite probabilities in the closed interval
from zero to one.

The interior prediction derivative is

$$
\frac{\partial L}{\partial p}
=
\frac{p-y}{p(1-p)}
$$

The interior target derivative is

$$
\frac{\partial L}{\partial y}
=
\log(1-p)-\log(p)
$$

## Numerical safeguards

Probability BCE clamps each logarithm to a minimum of -100.

The prediction pullback uses a minimum denominator of 1e-12.

These safeguards provide a stabilized backward convention near
probability boundaries.

The target pullback uses the clamped logarithms, including at
exactly zero and one.

This endpoint convention can differ from other frameworks.

The stabilized prediction gradient is not the exact derivative
of the clamped forward expression in every boundary region.

## Logit-based BCE

A logit is an unrestricted finite real-valued score.

The sigmoid transformation converts a logit into a probability.

$$
\sigma(z) = \frac{1}{1+e^{-z}}
$$

The combined objective uses a stable formulation.

$$
L(z,y) = \max(z,0)-zy+\log(1+e^{-|z|})
$$

The exponential argument is nonpositive, avoiding overflow
for finite input logits.

The implementation uses log1p to improve precision for small
exponential terms.

## Logit gradients

The prediction derivative simplifies to

$$
\frac{\partial L}{\partial z} = \sigma(z)-y
$$

The target derivative is

$$
\frac{\partial L}{\partial y} = -z
$$

The implementation evaluates the local prediction derivative
using the smaller sigmoid tail to reduce cancellation.

## Architecture

Shared pair validation checks tensor types, shapes, dtypes,
reduction configuration and empty mean reductions.

Regression losses reuse this validator before computing residuals.

Binary classification losses additionally validate target
probabilities and the appropriate prediction domain.

Tensor operations compute element-wise losses and register
analytical pullbacks independently for predictions and targets.

Module wrappers retain reduction configuration.

## Input contract

- Predictions and targets must have matching shapes.
- Predictions and targets must have matching floating-point dtypes.
- Target values must lie within [0, 1].
- Probability predictions must lie within [0, 1].
- Logit predictions must be finite.
- Soft targets are supported.
- Implicit broadcasting is rejected.

## Reduction semantics

| Reduction | Behavior |
|---|---|
| none | Preserve element-wise losses |
| sum | Sum all elements |
| mean | Average all elements |

Mean reduction rejects empty inputs.

## Training and inference

Binary classifiers should normally produce raw logits during
training and use BCEWithLogitsLoss.

A sigmoid transformation can be applied during inference when
probabilities are required.

A logit of zero corresponds to a probability of 0.5.

## Precision

Intermediate calculations use float64 arithmetic.

Outputs preserve the input dtype.

Final results and gradients remain subject to the representational
limits of the input dtype.

## Complexity

Forward and backward execution require O(N) time.

Gradient tracking stores O(N) local derivative information.

## Applications

- Binary image classification
- Object presence prediction
- Defect detection
- Binary image segmentation
- Independent multilabel classification
- Robotic grasp success estimation

## Current scope

The initial implementation provides unweighted binary objectives.

Element weights and positive-class weighting are reserved for
future extensions.

## Verification

The test suite covers numerical gradients, extreme logits,
probability boundaries, invalid inputs, soft targets, empty
inputs and PyTorch forward and backward comparisons.
