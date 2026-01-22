# Quick Reference Card

## Slot Limits Per Cycle

| Engine | Slots | Use For |
|--------|-------|---------|
| `alu` | 12 | Scalar math |
| `valu` | 6 | Vector math (8 elements each) |
| `load` | 2 | Memory → Scratch |
| `store` | 2 | Scratch → Memory |
| `flow` | 1 | Control flow |

## Instruction Syntax

### ALU Operations (Scalar)

```python
("alu", ("+", dest, a, b))   # dest = a + b
("alu", ("-", dest, a, b))   # dest = a - b
("alu", ("*", dest, a, b))   # dest = a * b
("alu", ("//", dest, a, b))  # dest = a // b
("alu", ("%", dest, a, b))   # dest = a % b
("alu", ("^", dest, a, b))   # dest = a XOR b
("alu", ("&", dest, a, b))   # dest = a AND b
("alu", ("|", dest, a, b))   # dest = a OR b
("alu", ("<<", dest, a, b))  # dest = a << b
("alu", (">>", dest, a, b))  # dest = a >> b
("alu", ("<", dest, a, b))   # dest = (a < b) ? 1 : 0
("alu", ("==", dest, a, b))  # dest = (a == b) ? 1 : 0
```

### VALU Operations (Vector, 8 elements)

```python
("valu", ("+", vdest, va, vb))              # Element-wise add
("valu", ("vbroadcast", vdest, scalar))     # Broadcast scalar to vector
("valu", ("multiply_add", vd, va, vb, vc))  # vd = va * vb + vc
```

### Load Operations

```python
("load", ("const", dest, value))     # dest = immediate
("load", ("load", dest, addr))       # dest = mem[scratch[addr]]
("load", ("vload", vdest, addr))     # vdest[0:8] = mem[addr:addr+8]
```

### Store Operations

```python
("store", ("store", addr, src))      # mem[scratch[addr]] = src
("store", ("vstore", addr, vsrc))    # mem[addr:addr+8] = vsrc[0:8]
```

### Flow Operations

```python
("flow", ("select", d, cond, a, b))   # d = cond ? a : b
("flow", ("vselect", d, cond, a, b))  # Vectorized select
("flow", ("halt",))                    # Stop execution
("flow", ("pause",))                   # Pause (debugging)
("flow", ("jump", pc))                 # Unconditional jump
("flow", ("cond_jump", cond, pc))      # Jump if cond != 0
```

## Problem Constants

```python
VLEN = 8           # Vector length
N_CORES = 1        # Single core
SCRATCH_SIZE = 1536  # Scratch space words

# Test parameters
forest_height = 10
n_nodes = 2047
batch_size = 256
rounds = 16
```

## Hash Stages

```python
HASH_STAGES = [
    ("+", 0x7ED55D16, "+", "<<", 12),
    ("^", 0xC761C23C, "^", ">>", 19),
    ("+", 0x165667B1, "+", "<<", 5),
    ("+", 0xD3A2646C, "^", "<<", 9),
    ("+", 0xFD7046C5, "+", "<<", 3),
    ("^", 0xB55A4F09, "^", ">>", 16),
]

# Each stage: a = (a op1 val1) op2 (a op3 val3)
```

## Commands

```bash
# Run official tests
python tests/submission_tests.py

# Quick cycle count
python perf_takehome.py Tests.test_kernel_cycles

# Generate trace
python perf_takehome.py Tests.test_kernel_trace
python watch_trace.py  # Then open browser

# Verify no test tampering
git diff origin/main tests/
```

## Performance Targets

| Cycles | Speedup | Description |
|--------|---------|-------------|
| 147,734 | 1× | Baseline |
| 18,532 | 8× | Updated starting point |
| 2,164 | 68× | Claude Opus 4 |
| 1,487 | 99× | **Hiring threshold** |
| 1,363 | 108× | Best known |

## Key Formulas

### Theoretical Max Throughput

```
Max slots/cycle = 12 ALU + 6 VALU + 2 LOAD + 2 STORE + 1 FLOW = 23
Max elements/cycle = 6 VALU × 8 VLEN = 48 (for vector ops)
```

### Current vs Target

```
Current: ~36 cycles/item × 4096 items = 147,456 cycles
Target:  ~0.36 cycles/item × 4096 items = 1,475 cycles
Speedup needed: ~100×
```

## Optimization Checklist

- [ ] Pack independent ALU operations
- [ ] Vectorize hash function (8 items at once)
- [ ] Bulk load indices/values to scratch
- [ ] Broadcast hash constants
- [ ] Vectorize main loop
- [ ] Overlap memory loads with compute
- [ ] Bulk store results at end
- [ ] Profile and eliminate idle slots
