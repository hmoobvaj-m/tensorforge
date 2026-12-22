# Neural Network Module

## Overview

Module is the abstract base class for callable neural network
components in TensorForge.

Subclasses implement forward computation while the base class
provides a consistent execution interface and recursive mode changes.

## Architecture

Module uses Python's abstract base class infrastructure to enforce
implementation of forward() before concrete subclasses can be
instantiated.

Subclasses providing a constructor must call super().__init__().

The base class manages:

- Initialization validation.
- Callable execution.
- Training and evaluation state.
- Forward argument forwarding.

Numerical operations remain the responsibility of Tensor.

Gradient recording and graph traversal remain responsibilities
of the autograd infrastructure.

## Execution Contract

Application code invokes model(...).

The __call__ method verifies initialization and delegates computation
to the subclass implementation of forward().

Subclasses define their own positional and keyword arguments.

Forward exceptions propagate to the caller.

Calling forward() directly bypasses execution checks and is discouraged.

## Training State

Modules begin in training mode.

train() enables training behavior.

train(False) and eval() enable evaluation behavior.

Both methods return the existing module instance.

The training property exposes the current execution mode.

Invalid training mode arguments are rejected before modifying state.

## Gradient Recording

Training mode and gradient recording are independent.

Evaluation permits gradient computation for applications such as
input sensitivity analysis and computer vision interpretability.

Use tf.no_grad() separately to disable recording of new operations.

Returning an existing tensor unchanged preserves its tracking flag.

## Recursive mode changes

Each call updates the receiver and every distinct registered descendant.
A repeated call still reaches children whose mode differs from the parent.
For example, call model.train() followed by model.encoder.eval() to
evaluate the encoder while training a classifier head.

A shared child has one mode across all paths. The last call reaching it wins.
Attaching a child preserves its current mode until the next explicit change.
Removed children are unaffected unless another registered path reaches them.

The iterative walk follows registered links directly and skips empty slots.
It updates each flag once without invoking child train() overrides.
Implement mode-dependent computation in forward() using self.training.

Mode changes preserve parameter tracking flags and accumulated gradients.

## Child module registration

Assign a Module to a public attribute or call add_module(name, child).

Child registration uses a separate ordered name registry.

Parameter values and child modules remain ordinary instance attributes.

None reserves an optional child module slot.

Replacing an existing child preserves registration order.

Deleting a child removes its registration.

Delete an existing slot before changing its registration kind.

Failed registration preserves the previous child value.

## Cycle prevention

Module composition forms a directed acyclic graph.

A proposed child must not already reach its prospective parent.

Registration validates reachability using an iterative depth-first
search before mutating existing model state.

The reachability check examines registered child links directly
and remains independent of public traversal overrides.

## Module traversal

children() yields distinct immediate child modules.

named_children() also provides their registered names.

modules() includes the current module and its descendants.

named_modules() includes the root under the empty name and uses
iterative depth-first preorder traversal.

Hierarchical names use periods as path separators.

Traversal preserves registration order.

Shared modules appear once by default.

Use remove_duplicate=False on named iterators to enumerate aliases.

Enumerating all paths may be expensive in heavily shared models.

## Recursive parameter traversal

parameters() and named_parameters() recurse by default.

Pass recurse=False to inspect local parameters only.

Parameter deduplication applies across the complete traversal,
including different modules referencing one shared parameter.

zero_grad() clears each distinct reachable parameter once.

Ordinary lists and dictionaries do not implicitly register their
contents.

## Traversal restrictions

Complete traversal before modifying existing registrations.

Direct modification of internal registries is unsupported.

## Local parameter registration

Assign a Parameter to a public attribute or call register_parameter.

Names must be public Python identifiers and cannot shadow existing
attributes or methods.

Use register_parameter("bias", None) to reserve an optional slot.

Assigning None to an existing slot preserves registration order.

Deleting a registered attribute frees its name.

Ordinary attributes remain unregistered.

## Storage and ownership

The registry stores names only. Parameter values live in instance
attributes.

Replacement preserves registration order. Deletion followed by
registration appends the name to the registry.

Use normal assignment and deletion. Direct dictionary edits are
unsupported.

## Parameter traversal

named_parameters() yields the first name per object in registration
order.

Use remove_duplicate=False to include aliases.

parameters() includes frozen weights and skips empty slots.

zero_grad() visits each distinct parameter once.

Complete iteration before modifying the registry.

## Shared parameters

Multiple attribute names may refer to the same Parameter object.

The autograd engine preserves all derivative contributions.

Parameter enumeration deduplicates by object identity by default.

Independent parameters with identical numerical values remain
distinct objects.

The initial forward contract returns a single Tensor.

## Verification

The module implementation is verified through:

- Abstract base class validation.
- Initialization validation.
- Positional and keyword argument forwarding.
- Training and evaluation transitions.
- Invalid mode rejection.
- Forward exception propagation.
- Independent instance state.
- Evaluation-mode image gradients.
- PyTorch affine model comparisons.
- Training and gradient recording combinations.

## Future Extensions

The callable execution interface provides a centralized location
for future framework-level instrumentation when needed.

Possible extensions include execution hooks, debugging support,
profiling, and device coordination.

## Registered buffers

Use register_buffer("mean", tensor) for model state such as channel means.
Plain tensor assignment alone creates an ordinary attribute. Registration
keeps the original object and its gradient settings. A Parameter cannot
occupy a buffer slot, even if frozen. Model zero_grad() only clears parameters.

Each slot stores a persistence flag, defaulting to True. Use persistent=False
for disposable caches. Assignment preserves this flag, including assignment
of None. Explicit re-registration sets it again. Deletion frees the name.
Only persistent buffers participate in state dictionaries.

buffers() and named_buffers() include both persistence kinds, skip None
and deduplicate by identity. Pass recurse=False for local buffers or use
named_buffers(remove_duplicate=False) to enumerate all registered paths.

## In-memory state

state_dict() returns detached copies for every registered parameter and
persistent buffer path. Empty slots are omitted. Shared paths have separate
snapshots. Modes, gradients and temporary buffers are excluded.

load_state_dict(state) validates keys, tensor types, exact shapes and dtypes
before writing. A matched destination must be a leaf. With strict=False,
missing and unexpected keys are reported in LoadResult and unmatched entries
are skipped. Matching paths to one tensor must provide identical bytes.
Updating one alias affects every reference to that tensor.

Loading replaces storage once per matched object, preserving identity and
requires_grad while clearing its gradient. Recompute forward after loading.
Backward rejects old edges to restored leaves. Untracked constants retain
their original forward values in existing pullbacks. Load between steps,
without concurrent model access. File serialization is separate.
