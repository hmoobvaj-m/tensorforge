# Adam

Adam implements adaptive moment estimation with bias correction and
optional coupled weight decay.

## Usage

    from tensorforge import optim

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )

    optimizer.zero_grad()

    predictions = model(inputs)
    loss = criterion(predictions, targets)

    loss.backward()

    optimizer.step()

## Configuration

| Argument | Default | Constraint |
| --- | --- | --- |
| lr | 0.001 | Finite and nonnegative |
| betas | (0.9, 0.999) | Two coefficients in [0, 1) |
| eps | 1e-8 | Finite and positive |
| weight_decay | 0.0 | Finite and nonnegative |

Configuration properties are read-only.

## Algorithm

Each eligible parameter starts with zero moments and its own step count.

For each update, increment that count and compute

    g = raw_gradient + weight_decay * parameter

    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g**2

    corrected_m = m / (1 - beta1**t)
    corrected_v = v / (1 - beta2**t)

    direction = corrected_m / (sqrt(corrected_v) + eps)

    parameter = parameter - lr * direction

The first moment estimates gradient direction.

The second moment estimates the uncentered second moment of the
gradient.

Bias correction compensates for the initial zero estimates.

## Parameter lifecycle

- Missing gradients skip the entire update.
- Frozen parameters are skipped.
- A computed zero gradient participates in optimization.
- A zero learning rate pauses parameter and state updates.
- Each parameter maintains an independent step counter.
- Gradients remain available after step().
- zero_grad() preserves optimizer history.

## Weight decay

Adam applies coupled weight decay before updating either moment.

The regularization contribution therefore participates in both
moving averages and bias correction.

Decoupled weight decay is a separate optimization algorithm.

## Numerical precision

Moment estimates and intermediate update arithmetic use float64.

The final candidate is converted to the original parameter dtype.

This allows lower-precision parameters to retain their storage dtype
while reducing intermediate overflow.

Two float64 moment arrays require 16 bytes per initialized parameter
element, excluding metadata.

Independent candidate arrays increase peak memory during validation.

## Update safety

All candidate parameter values and moment estimates are computed
before publishing optimizer updates.

Arithmetic overflow or a nonfinite candidate aborts the step before
parameter mutation.

Previously committed optimizer history remains available after a
rejected numerical update.

Successful updates preserve parameter identity and increment the
underlying tensor version.

## Autograd

Optimizer updates operate outside the differentiable computation
graph.

A successful parameter update invalidates existing computation
graphs that depend on its previous version.

A rejected numerical update preserves the existing version.

## Checkpoints

Model checkpoints currently omit Adam moment estimates and step
counters.

Recreating the optimizer after restoring model weights starts a
fresh optimization history.

Exact training resumption requires optimizer-state serialization.

## Reference testing

Reference tests compare multiple optimization steps against
torch.optim.Adam using float32 and float64 parameters.

The tests include varying gradients, missing gradients, zero
gradients, coupled weight decay and alternative beta coefficients.

## References

- Kingma and Ba, Adam: A Method for Stochastic Optimization.
  https://arxiv.org/abs/1412.6980
- PyTorch Adam documentation.
  https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html
