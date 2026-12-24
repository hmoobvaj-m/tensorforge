# Negative log-likelihood loss

TensorForge provides a negative log-likelihood objective for
multiclass classification using integer class indices.

## Public API

- `nn.NLLLoss(reduction="mean", ignore_index=-100)`
- `nn.functional.nll_loss(prediction, target, reduction="mean", ignore_index=-100)`

The ignore_index argument is keyword-only.

## Mathematical definition

Given class log probabilities x and integer targets y,
the element-wise objective is

$$
L_i = -x_{i,y_i}
$$

For a batch of N valid observations, the mean objective is

$$
L = -\frac{1}{N}\sum_{i=1}^{N}x_{i,y_i}
$$

The objective corresponds to negative log-likelihood under
a categorical distribution.

## Input contract

Predictions must contain floating-point log probabilities.

Callers are responsible for supplying normalized log probabilities.
NLLLoss does not normalize raw logits automatically.

Targets must contain signed or unsigned integer class indices.

Boolean and floating-point targets are rejected.

Every nonignored target must lie within the class dimension.

## Supported layouts

| Prediction | Target | Class axis |
|---|---|---|
| (C,) | () | 0 |
| (N, C) | (N,) | 1 |
| (N, C, L) | (N, L) | 1 |
| (N, C, H, W) | (N, H, W) | 1 |
| (N, C, D, H, W) | (N, D, H, W) | 1 |

The target shape is obtained by removing the class dimension
from the prediction shape.

Empty class dimensions are rejected.

## Ignored targets

The default ignored class index is -100.

Ignored positions contribute zero loss and zero gradient.

Mean reduction divides by the number of valid target positions.

An ignored index may lie outside the normal class range.

Ignored indices are replaced with a safe index before gathering.
The associated loss values and gradients are subsequently masked.

## Reduction behavior

| Reduction | Result |
|---|---|
| none | Losses retaining the target shape |
| sum | Scalar sum over valid targets |
| mean | Scalar average over valid targets |

Empty and fully ignored targets support none and sum reductions.

Mean reduction raises ValueError when no valid target remains.

This is a deliberate fail-fast convention for undefined means.

## Forward implementation

The internal tensor operation uses indexed selection along
the class dimension.

NumPy take_along_axis gathers the selected log probabilities.

An explicit dense one-hot target representation is unnecessary.

Nonignored indices are validated before conversion to NumPy's
native indexing dtype.

## Analytical gradient

The local derivative with respect to a log probability is

$$
\frac{\partial L_i}{\partial x_{i,c}}
=
-\mathbb{1}[c=y_i]
$$

Mean reduction additionally divides the gradient by the number
of valid positions.

The backward operation initializes a zero gradient tensor and
places the negative upstream gradient into selected coordinates.

NumPy put_along_axis performs the indexed placement.

Each target position corresponds to one unique destination.

Repeated labels across different observations remain independent.

## Composition with LogSoftmax

When the input is produced by LogSoftmax, the combined objective
is equivalent to multiclass cross-entropy.

$$
L(z,y) = \operatorname{NLLLoss}(\operatorname{LogSoftmax}(z),y)
$$

For mean reduction over M valid targets, the gradient with respect
to logits is

$$
\frac{\partial L}{\partial z_{i,c}}
=
\frac{p_{i,c}-\mathbb{1}[c=y_i]}{M}
$$

Ignored observations receive zero gradients.

## Gradient ownership

The prediction tensor can participate in automatic differentiation.

Integer target indices are discrete and do not receive gradients.

The analytical pullback retains the selected indices, validity
mask, input shape, class axis and reduction divisor.

## Numerical precision

Reduced losses accumulate in float64 arithmetic.

Gradient scaling also uses float64 intermediate arithmetic.

Outputs preserve the prediction dtype.

Final results and gradients remain subject to the representational
limits of their destination dtype.

## Complexity

Let P be the number of target positions and C the class count.

Indexed selection requires O(P) work.

Saved index and mask information requires O(P) storage.

The dense input gradient requires O(P*C) storage and initialization.

Dense one-hot target allocation is avoided.

## Applications

- Multiclass image classification
- Semantic segmentation
- Sequence classification
- Volumetric segmentation
- Object category classification

## Current scope

This implementation supports unweighted integer class targets.

Class weighting and soft categorical target support remain
separate extensions.

## Verification

The test suite covers indexed gradient placement, ignored labels,
empty inputs, invalid class indices, numerical gradients, float16
reduction stability and PyTorch forward and backward comparisons.
