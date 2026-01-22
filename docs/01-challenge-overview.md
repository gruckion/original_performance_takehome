# Challenge Overview

## What Is This?

**Anthropic's Performance Engineering Take-Home Interview Challenge** - a code optimization competition where you optimize a kernel program to run as fast as possible on a simulated CPU, measured in clock cycles.

## The Goal

Optimize the kernel in `perf_takehome.py` to minimize CPU clock cycles.

| Threshold | Description |
|-----------|-------------|
| < 147,734 | Baseline (starting point) |
| < 18,532 | Updated starting point |
| < 2,164 | Claude Opus 4 (many hours) |
| < 1,790 | Claude Opus 4.5 (casual session) |
| < 1,579 | Claude Opus 4.5 (2 hours with harness) |
| < 1,548 | Claude Sonnet 4.5 (many hours) |
| < 1,487 | **Hiring threshold** - beat this and email `performance-recruiting@anthropic.com` |
| < 1,363 | Best known (Claude Opus 4.5) |

## The Problem Being Solved

The kernel performs:
1. **Parallel tree traversal** on a batch of 256 items over 16 rounds
2. **32-bit hash function** (6 stages) at each node
3. Branch decisions based on hash results (even → left, odd → right)
4. Wrap to root when reaching leaf nodes

```python
for round in range(16):           # 16 rounds
    for i in range(256):          # 256 batch items
        idx = indices[i]
        val = values[i]
        node_val = tree[idx]      # Load from tree
        val = hash(val ^ node_val) # 6-stage hash
        idx = 2*idx + (1 if val%2==0 else 2)  # Go left or right
        if idx >= n_nodes: idx = 0  # Wrap to root
        indices[i] = idx
        values[i] = val
```

## Why This Matters to Anthropic

### Business Reality

Anthropic's main costs are **compute** - GPUs/TPUs for:
1. **Training** models (billions of dollars)
2. **Inference** - serving millions of users

Every percentage point of optimization translates to **massive savings**.

### Skills This Tests

| Skill Tested | Real-World Application |
|--------------|------------------------|
| VLIW instruction packing | GPU/TPU kernel optimization |
| SIMD vectorization | Tensor operations in neural networks |
| Memory access patterns | Avoiding memory bottlenecks |
| Parallelism reasoning | Maximizing hardware utilization |
| Correctness under optimization | Not breaking the model while making it faster |

## How to Run

```bash
# Run official performance tests
python tests/submission_tests.py

# Quick cycle count check
python perf_takehome.py Tests.test_kernel_cycles

# Generate trace for visualization
python perf_takehome.py Tests.test_kernel_trace
python watch_trace.py  # Then open browser and click "Open Perfetto"
```

## Critical Rules

- **DO NOT modify** the `tests/` folder (automatic cheating detection)
- Output must remain numerically identical to the reference implementation
- Verify with: `git diff origin/main tests/` (should be empty)
