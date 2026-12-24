# Loss subsystem integration and numerical stability

TensorForge provides eight differentiable training objectives for
regression and classification workloads.

## Supported objectives

| Objective | Input representation |
|---|---|
| MSELoss | Continuous predictions |
| L1Loss | Continuous predictions |
| SmoothL1Loss | Continuous predictions |
| HuberLoss | Continuous predictions |
| BCELoss | Probabilities |
| BCEWithLogitsLoss | Raw binary logits |
| NLLLoss | Class log probabilities |
| CrossEntropyLoss | Raw categorical logits |

## Shared contracts

Every objective supports none, sum and mean reduction.

Unreduced losses preserve the applicable target shape.

Sum and mean reductions return scalar tensors.

Loss modules preserve the prediction dtype.

Training and evaluation modes produce equivalent mathematical
objectives for fixed predictions and targets.

## Empty inputs

Unreduced objectives preserve empty output shapes.

Sum reduction returns zero for empty collections.

Mean reduction rejects empty collections.

Classification objectives reject mean reduction when every
target is ignored.

## Numerical precision

Float16 arithmetic can overflow before loss reduction even when
the mathematical mean is representable.

A residual of 600 has a squared value of 360000.

For 10000 observations containing one such residual and zero
remaining residuals, the correct mean squared error is 36.

The intermediate square exceeds the finite float16 range.

TensorForge promotes float16 mean-loss inputs before sensitive
element-wise arithmetic.

Regression loss operands are promoted before subtraction.

Binary classification operands are promoted before evaluation.

Cross-entropy logits are promoted before LogSoftmax.

NLLLoss retains its higher-precision reduction implementation.

Reduced outputs are converted back to the prediction dtype.

## Differentiable precision conversion

The private loss precision helper records an identity pullback
when gradient tracking is active.

The autograd engine converts gradient contributions to the
parent dtype during accumulation.

This preserves the computational graph and original leaf
gradient ownership.

Conversions are skipped when the requested dtype already
matches the tensor dtype.

## Precision limitations

The current implementation does not provide automatic mixed
precision, dynamic loss scaling or arbitrary backend selection.

Final results and gradients remain subject to the representable
range of their destination dtype.

Sum reductions and individual unreduced values can overflow
when the mathematical output exceeds that range.

Intermediate promotion increases temporary storage for
float16 computations.

## Nonfinite inputs

Binary cross-entropy operations validate finite predictions
and target probability ranges.

Regression operations generally propagate NaN values through
their numerical calculations.

NLLLoss can propagate selected NaN log probabilities.

Cross-entropy can propagate NaN logits through LogSoftmax.

Applications should verify finite training objectives and
gradients before applying parameter updates.

## Computational graph lifecycle

Loss objectives integrate with existing reverse-mode automatic
differentiation.

Repeated backward calls accumulate leaf gradients while the
computational graph is retained.

Backward propagation with retain_graph=False releases the graph.

Reusing a released graph raises RuntimeError.

A fresh forward pass creates a new computational graph.

Gradient reset restores leaf gradients to None.

## Multitask learning

Multiple objectives can contribute to a shared feature extractor.

A typical classification and localization objective is

$$
L = \lambda_c L_c + \lambda_b L_b
$$

The gradient with respect to shared parameters is

$$
\nabla_\theta L =
\lambda_c \nabla_\theta L_c +
\lambda_b \nabla_\theta L_b
$$

TensorForge verifies this identity using independent forward
and backward computations for each objective.

The integration test combines categorical cross-entropy with
Smooth L1 localization loss.

## Checkpoint compatibility

Model parameters and persistent buffers are represented through
state dictionaries.

Checkpoint integration tests restore a shared feature extractor
and multiple prediction heads into a separately initialized model.

Restored classification and localization objectives must match
the original model for identical inputs.

Optimizer state persistence is a separate future responsibility.

## Verification strategy

The loss subsystem is verified through multiple independent
testing approaches.

- Analytical mathematical examples.
- Numerical finite-difference gradient checking.
- PyTorch reference comparisons.
- Reduction consistency checks.
- Float16 and float64 comparisons.
- Computational graph lifecycle tests.
- Empty input behavior.
- Nonfinite prediction behavior.
- Multitask gradient decomposition.
- SafeTensors checkpoint restoration.
- Built wheel import and execution.

## Future extensions

- Class weighting.
- Positive-class weighting.
- Label smoothing.
- Soft categorical targets.
- Automatic mixed precision.
- Dynamic loss scaling.
- Hardware-specific fused operations.
