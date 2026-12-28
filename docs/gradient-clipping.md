# Gradient clipping

TensorForge provides global L2 norm clipping and element-wise gradient
value clipping through tensorforge.nn.utils.

## Usage

    optimizer.zero_grad()

    predictions = model(inputs)

    loss = criterion(predictions, targets)

    loss.backward()

    norm = nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    optimizer.step()

Apply clipping after gradient accumulation and before the optimizer
step.

## Global norm clipping

    original_norm = nn.utils.clip_grad_norm_(
        parameters,
        max_norm=1.0,
    )

The function returns the original global Euclidean norm as a Python
float.

Each eligible gradient receives the same scaling coefficient.

    coefficient = min(1, max_norm / (original_norm + 1e-6))

    gradient = gradient * coefficient

This preserves the combined gradient direction within numerical
rounding.

The current implementation supports the L2 norm.

## Value clipping

    nn.utils.clip_grad_value_(
        parameters,
        clip_value=0.5,
    )

Each gradient element is independently constrained to the symmetric
interval defined by the clipping value.

Value clipping returns None.

Value clipping can change the direction of the combined gradient.

## Parameter handling

Both utilities accept a single Parameter or an iterable of parameters.

- Shared parameter identities are processed once.
- Frozen parameters are skipped.
- Parameters without gradients are skipped.
- Zero-valued gradients remain eligible.
- Empty parameter collections are supported.
- Generator inputs are consumed once.

An empty collection has a global gradient norm of zero.

## Validation

Clipping limits must be finite, real and nonnegative.

Boolean values are rejected.

A zero limit clears eligible numerical gradient values while preserving
their allocated gradient arrays.

Nonfinite gradients raise FloatingPointError.

A combined norm exceeding the representable float64 range also raises
FloatingPointError.

## Numerical stability

The global norm implementation scales each gradient by its maximum
absolute element before computing the sum of squares.

Individual tensor norms are combined using math.hypot.

Intermediate arithmetic uses float64.

Stored gradients retain their original dtype.

Representational rounding can slightly affect the final clipped norm,
particularly for float16 gradients.

## Gradient ownership

The utilities prepare independent candidate gradients before replacing
the accumulated gradients.

A failed validation leaves existing gradients unchanged.

Previously retrieved gradient snapshots remain independent.

Clipping preserves

- Parameter values.
- Parameter identity.
- Autograd parameter versions.
- Existing computation graphs.
- Optimizer history.
- Registered model state.

## Gradient accumulation

When accumulating gradients across multiple microbatches, perform
clipping once after all backward passes for the optimization step.

    optimizer.zero_grad()

    for inputs, targets in microbatches:
        loss = criterion(model(inputs), targets)
        loss.backward()

    nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    optimizer.step()

Scale individual losses as appropriate for the intended batch
reduction.

## Optimizer interaction

Gradient clipping modifies the gradients consumed by the optimizer.

Optimizer-specific weight decay and momentum calculations occur
during the subsequent optimizer step.

Clipping does not directly constrain the final parameter update
magnitude.

## Reference testing

Reference tests compare TensorForge clipping behavior against PyTorch
for float16, float32 and float64 gradients.

TensorForge additionally deduplicates shared parameters and rejects
nonfinite gradients before publishing updates.

## Related documentation

- [Optimizer base](optim-base.md)
- [SGD](optim-sgd.md)
- [Adam](optim-adam.md)
- [AdamW](optim-adamw.md)
- [Automatic differentiation](autograd-core.md)
