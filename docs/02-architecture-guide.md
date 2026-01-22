# Architecture Guide

## VLIW: Very Large Instruction Word

### Concept

Traditional CPUs execute one instruction per cycle. VLIW architectures execute **multiple instructions simultaneously** by packing them into a single "instruction bundle."

```
Traditional CPU:     cycle 1: add    cycle 2: multiply    cycle 3: load
VLIW:                cycle 1: add + multiply + load (all at once!)
```

### Slot Limits Per Cycle

| Engine | Slots | What It Does |
|--------|-------|--------------|
| `alu` | 12 | Scalar math (+, -, *, ^, &, <<, >>, %, <, ==, etc.) |
| `valu` | 6 | Vector math on 8 elements simultaneously |
| `load` | 2 | Read from memory → scratch |
| `store` | 2 | Write from scratch → memory |
| `flow` | 1 | Control flow, select, jumps |
| `debug` | 64 | Debug operations (ignored in submission) |

**Key insight**: Current implementation uses **1 slot per cycle**. You could use up to **23 slots per cycle**.

### Instruction Format

```python
# Single instruction bundle executing multiple operations in parallel:
{
    "alu": [("+", dest1, a1, b1), ("*", dest2, a2, b2)],  # 2 ALU ops
    "load": [("load", dest3, addr)],                       # 1 load op
    "valu": [("+", vdest, va, vb)]                         # 1 vector op (8 elements)
}
```

## SIMD: Single Instruction, Multiple Data

### Concept

Process multiple data elements with a single instruction.

```python
# Scalar (current): process 1 item per cycle
val = hash(val ^ node_val)

# Vector (VLEN=8): process 8 items per cycle
val[0:8] = hash(val[0:8] ^ node_val[0:8])
```

### Vector Length

`VLEN = 8` - all vector operations work on 8 consecutive elements.

### Vector Operations

| Operation | Syntax | Description |
|-----------|--------|-------------|
| Broadcast | `("valu", ("vbroadcast", dest, scalar))` | Copy scalar to all 8 positions |
| Vector ALU | `("valu", ("+", dest, a, b))` | Element-wise operation on 8 elements |
| Vector Load | `("load", ("vload", dest, addr))` | Load 8 consecutive words |
| Vector Store | `("store", ("vstore", addr, src))` | Store 8 consecutive words |
| Vector Select | `("flow", ("vselect", dest, cond, a, b))` | Per-element conditional |
| Multiply-Add | `("valu", ("multiply_add", dest, a, b, c))` | dest = a*b + c (8 elements) |

## Scratch Space: Your Register File

### Concept

Scratch space is a fast, directly-addressable storage area. Think of it as:
- **Registers** (like CPU registers, but more of them)
- **Shared Memory** (like GPU shared memory)
- **Manually-managed L1 cache**

### Specifications

- **Size**: 1536 words (32-bit each)
- **Access**: Direct addressing by index
- **Speed**: Operations happen in same cycle

### Usage Pattern

```python
# Allocate scratch space
addr = self.alloc_scratch("my_var", length=8)  # Allocate 8 words

# Load constant into scratch
self.add("load", ("const", addr, 42))

# Load from memory into scratch
self.add("load", ("load", scratch_addr, mem_addr_in_scratch))

# ALU operations use scratch addresses
self.add("alu", ("+", dest_scratch, a_scratch, b_scratch))
```

## Memory Model

### Memory vs Scratch

| Aspect | Memory | Scratch |
|--------|--------|---------|
| Size | Variable (problem-dependent) | 1536 words |
| Access | Via load/store instructions | Direct addressing |
| Throughput | 2 loads + 2 stores per cycle | All ALU ops use scratch |

### Memory Layout for This Problem

```
Memory Address    Content
─────────────────────────────────
0                 rounds (16)
1                 n_nodes (2047)
2                 batch_size (256)
3                 forest_height (10)
4                 forest_values_p (pointer)
5                 inp_indices_p (pointer)
6                 inp_values_p (pointer)
7                 extra_room_p (pointer)
8...              tree values (2047 words)
...               input indices (256 words)
...               input values (256 words)
```

## Instruction Reference

### ALU Operations

```python
("alu", ("+", dest, a, b))   # dest = a + b
("alu", ("-", dest, a, b))   # dest = a - b
("alu", ("*", dest, a, b))   # dest = a * b
("alu", ("//", dest, a, b))  # dest = a // b (integer division)
("alu", ("%", dest, a, b))   # dest = a % b
("alu", ("^", dest, a, b))   # dest = a ^ b (XOR)
("alu", ("&", dest, a, b))   # dest = a & b (AND)
("alu", ("|", dest, a, b))   # dest = a | b (OR)
("alu", ("<<", dest, a, b))  # dest = a << b (left shift)
("alu", (">>", dest, a, b))  # dest = a >> b (right shift)
("alu", ("<", dest, a, b))   # dest = 1 if a < b else 0
("alu", ("==", dest, a, b))  # dest = 1 if a == b else 0
```

### Load Operations

```python
("load", ("const", dest, value))      # dest = immediate value
("load", ("load", dest, addr))        # dest = memory[scratch[addr]]
("load", ("vload", dest, addr))       # dest[0:8] = memory[scratch[addr]:+8]
```

### Store Operations

```python
("store", ("store", addr, src))       # memory[scratch[addr]] = scratch[src]
("store", ("vstore", addr, src))      # memory[scratch[addr]:+8] = scratch[src:+8]
```

### Flow Operations

```python
("flow", ("select", dest, cond, a, b))   # dest = a if cond else b
("flow", ("vselect", dest, cond, a, b))  # vectorized select
("flow", ("halt",))                       # stop execution
("flow", ("pause",))                      # pause (for debugging)
("flow", ("jump", addr))                  # unconditional jump
("flow", ("cond_jump", cond, addr))       # jump if cond != 0
```

## Execution Model

### Write-After-Read Semantics

All reads happen before all writes within a cycle:

```python
# This is SAFE - both read 'a' before either writes
{
    "alu": [
        ("+", b, a, c),  # reads a
        ("*", a, a, d)   # reads a, then writes a
    ]
}
# After cycle: b = old_a + c, a = old_a * d
```

### Dependencies Between Cycles

Operations in cycle N cannot use results from cycle N - must wait for cycle N+1:

```python
# Cycle 1: compute tmp
{"alu": [("+", tmp, a, b)]}

# Cycle 2: use tmp (now has the value from cycle 1)
{"alu": [("*", result, tmp, c)]}
```
