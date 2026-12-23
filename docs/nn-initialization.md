# Parameter initialization

## Public API

Initialization functions are available through tensorforge.nn.init.

- zeros_
- ones_
- constant_
- uniform_
- normal_
- xavier_uniform_
- xavier_normal_
- kaiming_uniform_
- kaiming_normal_
- calculate_gain

## Ownership and mutation

Use initialization functions on floating-point Parameters.

Each trailing underscore indicates an update of the same object.

Successful updates preserve shape, dtype and requires_grad, clear
the gradient and invalidate old tracked edges.

Initialization and state restoration share Tensor._replace_data.

Initialize between training steps and recompute forward afterward.

## Reproducibility

Pass generator=np.random.default_rng(seed) and reuse that generator
across layers.

Omitting it creates a fresh generator for each random call.

## Weight layout

Weights use (out, in, *kernel) layout.

Multiply both channel counts by the kernel area to obtain fan_out
and fan_in.

Dense weights use the same convention. Transpose the weight during
the forward computation.

Bias vectors use constant initialization.

## Xavier initialization

Target variance is 2 * gain**2 / (fan_in + fan_out).

The uniform distribution uses bounds of plus or minus
sqrt(3 * variance).

The normal distribution uses a standard deviation of sqrt(variance).

## Kaiming initialization

Target variance is gain**2 / fan.

The default mode uses fan_in.

Kaiming initialization defaults to a zero negative slope.

ReLU uses a gain of sqrt(2).

Leaky ReLU uses a gain of sqrt(2 / (1 + negative_slope**2)).

## Validation

Reject unsupported initialization targets, nonfinite numerical
arguments, invalid distribution parameters and nonfinite values
following dtype conversion.

Fan-based initializers require a nonempty weight tensor with
at least two dimensions.

## References

Glorot and Bengio, 2010.
Understanding the difficulty of training deep feedforward neural networks.

He et al., 2015.
Delving Deep into Rectifiers: Surpassing Human-Level Performance
on ImageNet Classification.
