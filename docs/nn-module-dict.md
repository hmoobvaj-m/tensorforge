# ModuleDict

## Purpose

ModuleDict provides named registration and dynamic selection of
neural network modules.

The containing model determines which registered modules execute
during a forward computation.

## Construction

    from tensorforge import nn

    heads = nn.ModuleDict(
        {
            "classification": nn.Linear(128, 10),
            "regression": nn.Linear(128, 4),
        }
    )

Construction accepts a mapping or another ModuleDict.

An empty ModuleDict is valid.

## Public operations

    heads["confidence"] = nn.Linear(128, 1)

    classifier = heads["classification"]

    heads["classification"] = nn.Linear(128, 20)

    del heads["regression"]

    for name in heads:
        print(name)

    for name, module in heads.items():
        print(name, type(module).__name__)

The keys method returns a live view.

Values and items return iterators.

## Architecture

ModuleDict extends Module directly.

Iteration yields registered names. ModuleList and Sequential use
positional iteration over module objects.

The existing child registry remains the authoritative source of
registration order and ownership.

Lookup is restricted to registered child modules.

## Registration names

Names must satisfy existing Module registration requirements.

Invalid identifiers, private names, Python keywords and collisions
with existing attributes are rejected.

Replacing a registered child preserves its position.

Deleting a child preserves the names of unrelated modules.

## Dynamic execution

Direct invocation raises NotImplementedError.

A parent model selects individual modules by name.

    features = self.backbone(x)
    output = self.heads[task](features)

After gradients are cleared, unused independent prediction heads
retain None gradients until they participate in differentiation.

## Shared modules

Multiple keys may reference the same module.

Key, value and item iteration preserve every registered occurrence.

Parameter discovery deduplicates shared parameters by default.

State dictionaries preserve all registered paths.

Restoring shared module identity requires reconstructing a compatible
module structure before loading numerical state.

## Update semantics

Update materializes incoming entries before registration.

Successfully completed mutations are recorded.

If registration fails, replaced modules are restored and newly
registered entries are removed in reverse order.

Ordinary validation and registration failures preserve the preceding
collection.

Concurrent mutation and arbitrary external side effects are outside
the rollback guarantee.

## Checkpoint compatibility

Named registration provides stable namespaces when unrelated modules
are added or removed.

A compatible model structure remains necessary for strict restoration.

Removing a prediction head does not rename surviving heads.

## Complexity

Lookup, membership and length use the underlying dictionary operations.

Iteration is linear in the number of registered entries.

Update requires temporary storage proportional to the incoming
collection and performs normal registration and cycle validation.

## Current limitations

Pop, clear and iterable-of-pairs construction are outside the initial API.

Mutation during iteration is unsupported.

Adding or removing modules does not automatically update an existing
optimizer's parameter collection.

## Verification

Tests cover named lookup, replacement, deletion, membership,
registration order, aliases, invalid keys, failed update rollback,
cycle protection and checkpoint restoration.

PyTorch reference tests compare dynamically selected forward outputs,
input gradients, parameter gradients and unused head behavior.
