# Optimization Strategies

## Strategy 1: Instruction Packing (VLIW)

### Concept

Execute multiple independent operations in a single cycle.

### Before: 3 cycles

```python
{"alu": [("+", a, b, c)]}    # Cycle 1
{"alu": [("*", d, e, f)]}    # Cycle 2
{"load": [("load", g, h)]}   # Cycle 3
```

### After: 1 cycle

```python
{
    "alu": [("+", a, b, c), ("*", d, e, f)],
    "load": [("load", g, h)]
}
```

### Implementation

Modify `build()` method to pack instructions:

```python
def build_packed(self, slots: list[tuple[Engine, tuple]]):
    """Pack independent instructions into minimal cycles."""
    # Group slots by engine
    by_engine = defaultdict(list)
    for engine, slot in slots:
        by_engine[engine].append(slot)

    # Build instruction bundles respecting slot limits
    instrs = []
    while any(by_engine.values()):
        bundle = {}
        for engine, limit in SLOT_LIMITS.items():
            if by_engine[engine]:
                bundle[engine] = by_engine[engine][:limit]
                by_engine[engine] = by_engine[engine][limit:]
        if bundle:
            instrs.append(bundle)
    return instrs
```

## Strategy 2: Vectorization (SIMD)

### Concept

Process 8 elements with a single instruction.

### Before: 8 cycles (scalar)

```python
for i in range(8):
    {"alu": [("+", result+i, a+i, b+i)]}
```

### After: 1 cycle (vector)

```python
{"valu": [("+", result, a, b)]}  # Operates on 8 elements
```

### Key Vector Operations

| Scalar | Vector Equivalent |
|--------|-------------------|
| `("alu", ("+", d, a, b))` | `("valu", ("+", d, a, b))` |
| `("load", ("load", d, addr))` | `("load", ("vload", d, addr))` |
| `("store", ("store", addr, s))` | `("store", ("vstore", addr, s))` |
| `("flow", ("select", d, c, a, b))` | `("flow", ("vselect", d, c, a, b))` |

### Broadcasting Scalars

To use a scalar with vectors:

```python
# Broadcast constant to all 8 positions
("valu", ("vbroadcast", v_const, scalar_const))

# Now use in vector operations
("valu", ("+", v_result, v_input, v_const))
```

## Strategy 3: Cache Batch Data in Scratch

### Concept

Load all batch data once, work in scratch, store once at end.

### Before: Per-iteration memory access

```python
for round in rounds:
    for i in batch:
        load indices[i]   # Memory access
        load values[i]    # Memory access
        load tree[idx]    # Memory access
        ...
        store indices[i]  # Memory access
        store values[i]   # Memory access
```

### After: Bulk transfer + scratch operations

```python
# PRELOAD: 64 vloads total
for i in 0..32:
    vload indices[i*8:(i+1)*8] → scratch
    vload values[i*8:(i+1)*8] → scratch

# COMPUTE: All operations in scratch
for round in rounds:
    for batch in 0..32:
        # Only tree lookups hit memory
        load tree nodes → scratch
        # All compute in scratch
        ...

# POSTSTORE: 64 vstores total
for i in 0..32:
    vstore scratch → indices[i*8:(i+1)*8]
    vstore scratch → values[i*8:(i+1)*8]
```

## Strategy 4: Overlap Memory and Compute

### Concept

While computing on one batch, load the next batch's data.

### Implementation

```python
# Cycle N: Compute batch 0, load batch 1
{
    "valu": [("+", result_0, a_0, b_0)],  # Computing batch 0
    "load": [("vload", a_1, addr_1)]       # Loading batch 1
}

# Cycle N+1: Compute batch 1, load batch 2
{
    "valu": [("+", result_1, a_1, b_1)],  # Computing batch 1
    "load": [("vload", a_2, addr_2)]       # Loading batch 2
}
```

## Strategy 5: Optimize the Hash Function

### Current: 18 cycles per item

```python
for stage in 6_stages:
    tmp1 = a op1 const1     # Cycle 1
    tmp2 = a op3 const2     # Cycle 2
    a = tmp1 op2 tmp2       # Cycle 3
```

### Packed: 12 cycles per item

```python
for stage in 6_stages:
    {
        "alu": [
            (op1, tmp1, a, const1),  # Parallel
            (op3, tmp2, a, const2)   # Parallel
        ]
    }
    {"alu": [(op2, a, tmp1, tmp2)]}  # Depends on above
```

### Vectorized + Packed: 12 cycles for 8 items

```python
for stage in 6_stages:
    {
        "valu": [
            (op1, vtmp1, va, vconst1),  # 8 items parallel
            (op3, vtmp2, va, vconst2)   # 8 items parallel
        ]
    }
    {"valu": [(op2, va, vtmp1, vtmp2)]}  # 8 items
```

## Strategy 6: Eliminate Redundant Computations

### Address Calculations

**Before**: Recalculate address each iteration
```python
addr = inp_indices_p + i  # Calculated every time
```

**After**: Pre-compute addresses or use patterns
```python
# For vectorized access, just increment by 8
addr += 8
```

### Constant Loading

**Before**: Load constants inside loop
```python
for i in range(batch_size):
    two = const(2)  # Loaded 256 times!
```

**After**: Load constants once before loop
```python
two = const(2)  # Loaded once
for i in range(batch_size):
    # Use 'two' directly
```

## Implementation Roadmap

### Phase 1: Quick Wins (Target: ~18,000 cycles)

1. Pack hash function instructions (1.5× on 50% of time)
2. Load all constants once upfront
3. Basic instruction packing for independent ALU ops

### Phase 2: Vectorization (Target: ~2,500 cycles)

1. Vectorize hash function
2. Vectorize main loop body
3. Bulk load/store batch data

### Phase 3: Advanced Optimization (Target: <1,500 cycles)

1. Overlap memory access with compute
2. Optimize scratch allocation for minimal conflicts
3. Fine-tune instruction scheduling
4. Consider loop restructuring

### Phase 4: Final Polish (Target: <1,363 cycles)

1. Profile with trace visualization
2. Identify remaining idle slots
3. Micro-optimizations based on actual bottlenecks
