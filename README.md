# TensorForge

TensorForge is a lightweight deep learning framework built from first
principles, with an emphasis on mathematical correctness, computer vision,
and maintainable software architecture.

## Objectives

- Implement tensor operations and automatic differentiation.
- Implement neural network layers and optimization algorithms.
- Train convolutional neural networks.
- Verify mathematical correctness against PyTorch.
- Explore hardware-independent computational backend design.
- Evaluate performance through reproducible benchmarks.

## Technology Stack

- Python
- NumPy
- uv
- pytest
- Ruff
- Pyright
- PyTorch (reference testing only)

## Development Setup

### Prerequisites

- git
- uv

### Installation

```bash
uv python install
uv sync --locked
```

### Unit Tests

```bash
uv run --locked pytest
```

### Reference Tests

```bash
uv run --locked --group reference pytest tests/reference
```

### Code Quality

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --group reference pyright
```

## Hardware Support

The initial TensorForge implementation runs on the CPU.

GPU-accelerated computational backends are planned for future development.

## Architecture

See [Architecture Documentation](docs/architecture.md).

## Project Status

Early development. Not intended for production workloads.
