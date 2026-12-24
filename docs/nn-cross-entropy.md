# Cross-entropy loss

TensorForge provides multiclass cross-entropy through functional
and module APIs.

## Public API

- `nn.CrossEntropyLoss(reduction="mean", ignore_index=-100)`
- `nn.functional.cross_entropy(prediction, target, reduction="mean", ignore_index=-100)`

The ignore_index argument is keyword-only.

## Mathematical definition

Cross-entropy between target distribution p and predicted
distribution q is

$$
H(p,q)=-\sum_c p_c\log(q_c)
$$

For integer class targets, the objective reduces to the negative
log probability assigned to the correct class.

$$
L=-\log(q_y)
$$

## Relationship to negative log-likelihood

Given raw classification logits z,

$$
L(z,y)=\operatorname{NLLLoss}(\operatorname{LogSoftmax}(z),y)
$$

TensorForge implements cross-entropy by composing these existing
differentiable operations.

## Log-sum-exp formulation

The equivalent mathematical objective is

$$
L(z,y)=\log\left(\sum_c e^{z_c}\right)-z_y
$$

For numerical stability, let m be the maximum logit.

$$
L(z,y)=\log\left(\sum_c e^{z_c-m}\right)-(z_y-m)
$$

The existing LogSoftmax implementation evaluates the shifted
form directly.

## Gradient

Let p be the softmax probability distribution.

The unreduced gradient with respect to each logit is

$$
\frac{\partial L}{\partial z_c}=p_c-\mathbb{1}[c=y]
$$

Mean reduction divides valid gradients by the number of
nonignored target positions.

Ignored observations receive zero gradients.

## Shift invariance

Adding a common constant to all logits at one observation
leaves its mathematical loss and gradients unchanged.

$$
L(z+k,y)=L(z,y)
$$

The corresponding gradients sum to zero across classes.

These properties provide independent verification of the
classification objective.

## Information-theoretic interpretation

Cross-entropy can be decomposed into target entropy and
Kullback-Leibler divergence.

$$
H(p,q)=H(p)+D_{KL}(p\parallel q)
$$

For fixed targets, minimizing cross-entropy also minimizes
the divergence from the target distribution.

## Architecture decision

The initial implementation uses composition of the existing
LogSoftmax and indexed negative log-likelihood operations.

This approach reuses established numerical safeguards,
gradient rules, target masking and reduction behavior.

A specialized fused operation remains a future optimization
candidate if representative performance measurements justify
the additional implementation and maintenance cost.

The composed implementation can serve as a correctness
reference for future optimized kernels.

## Shared validation

The functional API shares class-index validation between
negative log-likelihood and cross-entropy.

The validator checks reduction configuration, ignored index
configuration, tensor types, dtypes, ranks and target layouts.

The resolved class axis is reused by the underlying operations.

## Module configuration

A private class-index loss base class owns reduction and
ignore_index configuration.

NLLLoss and CrossEntropyLoss delegate their computations
to their respective functional operations.

Neither objective owns trainable parameters or buffers.

## Input contract

Predictions must contain floating-point raw logits.

Targets must contain integer class indices.

The target shape must match the prediction shape with
the class dimension removed.

## Supported layouts

| Prediction | Target | Class axis |
|---|---|---|
| (C,) | () | 0 |
| (N, C) | (N,) | 1 |
| (N, C, L) | (N, L) | 1 |
| (N, C, H, W) | (N, H, W) | 1 |
| (N, C, D, H, W) | (N, D, H, W) | 1 |

## Reduction semantics

| Reduction | Behavior |
|---|---|
| none | Preserve target shape |
| sum | Sum valid losses |
| mean | Average valid losses |

The default reduction is mean.

Ignored positions contribute zero loss and zero gradient.

Mean reduction raises ValueError when no valid target remains.

## Complexity

Let P be the number of target positions and C the class count.

LogSoftmax requires O(P*C) time and storage.

Indexed negative log-likelihood selection requires O(P) work.

The combined backward pass requires O(P*C) work.

Dense one-hot target allocation is avoided.

## Training and inference

Training uses raw logits with CrossEntropyLoss.

Inference can use Softmax when normalized class probabilities
are required.

Class predictions can also be obtained directly through
the maximum logit index.

## Applications

- Image classification
- Semantic segmentation
- Sequence classification
- Volumetric segmentation
- Object category prediction

## Current scope

The initial implementation supports unweighted integer targets.

Class weights, label smoothing and soft categorical targets
remain future extensions.

## Verification

Tests cover analytical gradients, numerical differentiation,
ignored pixels, extreme logits, shift invariance, empty inputs
and PyTorch forward and backward comparisons.
