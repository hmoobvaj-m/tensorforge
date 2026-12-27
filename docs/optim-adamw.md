# AdamW

AdamW implements adaptive moment estimation with decoupled weight
decay.

## Usage

    from tensorforge import optim

    optimizer = optim.AdamW(
        model.parameters(),
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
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
| weight_decay | 0.01 | Finite and nonnegative |

Configuration properties are read-only.

## Algorithm

AdamW computes its moment estimates from the raw gradient.

    g = raw_gradient

    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g**2

    corrected_m = m / (1 - beta1**t)
    corrected_v = v / (1 - beta2**t)

    direction = corrected_m / (sqrt(corrected_v) + eps)

    parameter = (1 - lr * weight_decay) * parameter - lr * direction

The decay factor applies to the previous parameter value.

It does not scale the adaptive update or enter either moment.

## Adam and AdamW

Adam adds the regularization contribution to the gradient before
estimating the first and second moments.

AdamW applies weight decay directly to parameter values.

With zero weight decay and identical configuration, both optimizers
produce equivalent updates.

## Parameter lifecycle

- Missing gradients skip decay and moment updates.
- Frozen parameters are skipped.
- Computed zero gradients participate in optimization.
- A zero learning rate pauses all updates.
- Each parameter maintains its own step counter.
- Gradients remain available after a successful update.
- Clearing gradients preserves optimizer history.

## Weight decay scope

All eligible parameters managed by the optimizer receive the same
decay coefficient, including bias parameters.

Selective decay requires separate optimizer instances until
parameter groups are supported.

A large product of learning rate and weight decay can reverse the
sign of the parameter contribution.

## Numerical precision

AdamW shares the float64 moment estimates and intermediate update
arithmetic of Adam.

The resulting parameter candidate is converted to its original dtype
before being committed.

## Update safety

Candidate parameter values and optimizer states are prepared before
publishing updates.

Rejected numerical updates preserve existing parameter values,
gradients, tensor versions and optimizer history.

## Checkpoints

Model checkpoints currently omit optimizer history.

Restoring model weights and recreating AdamW starts fresh moment
estimates and step counters.

## Reference testing

The reference suite compares AdamW against torch.optim.AdamW across
multiple gradient sequences, decay coefficients, beta coefficients
and floating-point dtypes.

## Related documentation

- [Adam](optim-adam.md)
- [SGD](optim-sgd.md)
- [Optimizer base](optim-base.md)

## References

- Loshchilov and Hutter, Decoupled Weight Decay Regularization.
  https://arxiv.org/abs/1711.05101

- PyTorch AdamW documentation.
  https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
