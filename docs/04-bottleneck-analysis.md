# Bottleneck Analysis

## Amdahl's Law

If you optimize a portion `P` of your code that takes `T` time, and speed it up by factor `S`, total speedup is:

```
Speedup = 1 / ((1-P) + P/S)
```

**Implication**: Always optimize the **biggest time consumers first**.

## Current Implementation Cycle Count

### Per-Item Breakdown

Each batch item (256 items × 16 rounds = 4096 iterations):

| Operation | Instructions | Cycles |
|-----------|--------------|--------|
| Load index address calc | 1 ALU | 1 |
| Load index from memory | 1 LOAD | 1 |
| Load value address calc | 1 ALU | 1 |
| Load value from memory | 1 LOAD | 1 |
| Load node address calc | 1 ALU | 1 |
| Load node value from memory | 1 LOAD | 1 |
| XOR val with node_val | 1 ALU | 1 |
| **Hash function (6 stages × 3 ops)** | **18 ALU** | **18** |
| Branch direction calc | 3 ALU + 1 FLOW | 4 |
| Wrap-around check | 1 ALU + 1 FLOW | 2 |
| Store index | 1 ALU + 1 STORE | 2 |
| Store value | 1 ALU + 1 STORE | 2 |
| **TOTAL per item** | | **~36** |

**Total**: 36 cycles × 4096 iterations = **147,456 cycles** ≈ baseline (147,734)

## Time Distribution

```
┌────────────────────────────────────────────────────────┐
│                  CYCLE DISTRIBUTION                     │
├────────────────────────────────────────────────────────┤
│ █████████████████████████████████████████████ Hash: 50%│
│ ████████████████ Memory ops: 22%                       │
│ ████████████ Index/branch calc: 17%                    │
│ ████████ Address calc: 11%                             │
└────────────────────────────────────────────────────────┘
```

**The hash function is 50% of the work** - optimize this first!

## Primary Bottlenecks (Ranked)

| Rank | Bottleneck | Current | Potential | Solution |
|------|-----------|---------|-----------|----------|
| 1 | **No vectorization** | 1 item/cycle | 8 items/cycle | Use VALU |
| 2 | **No instruction packing** | 1 slot/cycle | 23 slots/cycle | Pack independent ops |
| 3 | **Redundant memory access** | 20K ops | 576 ops | Cache batch in scratch |
| 4 | **Sequential hash stages** | 3 cycles/stage | 2 cycles/stage | Parallelize |
| 5 | **Loop overhead** | Minor | N/A | Already unrolled |

## Theoretical Limits

### Maximum Parallelism

**Current**: 1 slot per cycle

**Maximum possible per cycle**:
- 12 ALU + 6 VALU + 2 LOAD + 2 STORE + 1 FLOW = **23 slots**

**With vectorization (VLEN=8)**: Each VALU slot processes 8 elements

**Theoretical speedup**: 23 × 8 = **184×** (dependencies limit actual speedup)

### Realistic Speedup Estimate

```
Vectorization:           8×   (process 8 items simultaneously)
Instruction packing:     4×   (conservative, due to dependencies)
Memory optimization:     2×   (fewer memory operations)
─────────────────────────────
Combined:               64×  → ~2,300 cycles

Target: <1,487 cycles requires ~100× speedup
Gap: Need additional ~1.5× from clever scheduling
```

## Hash Function Analysis

### Current Implementation

```python
for stage in HASH_STAGES:  # 6 stages
    tmp1 = a op1 const1     # Cycle 1
    tmp2 = a op3 const2     # Cycle 2
    a = tmp1 op2 tmp2       # Cycle 3
```

**6 stages × 3 cycles = 18 cycles per item**

### Optimized (Instruction Packing)

```python
for stage in HASH_STAGES:  # 6 stages
    tmp1 = a op1 const1  }  # Cycle 1 (parallel)
    tmp2 = a op3 const2  }
    a = tmp1 op2 tmp2       # Cycle 2 (depends on above)
```

**6 stages × 2 cycles = 12 cycles per item** (1.5× speedup on hash alone)

### Optimized (Vectorized + Packed)

```python
for stage in HASH_STAGES:  # 6 stages
    vtmp1[0:8] = va[0:8] op1 vconst1[0:8]  }  # Cycle 1 (8 items, parallel)
    vtmp2[0:8] = va[0:8] op3 vconst2[0:8]  }
    va[0:8] = vtmp1[0:8] op2 vtmp2[0:8]       # Cycle 2 (8 items)
```

**6 stages × 2 cycles = 12 cycles for 8 items = 1.5 cycles per item** (12× speedup on hash)

## Dependency Analysis

### Independent Operations (Can Run in Parallel)

Within each hash stage:
```python
tmp1 = a + const1  # Only reads 'a'
tmp2 = a << const2 # Only reads 'a'
# These are INDEPENDENT - can execute in same cycle
```

Across different batch items:
```python
item0_hash = hash(item0_val)  # Independent
item1_hash = hash(item1_val)  # Independent
# Can interleave or vectorize
```

### Dependent Operations (Must Be Sequential)

Within each hash stage:
```python
tmp1 = a + const1
tmp2 = a << const2
a = tmp1 + tmp2    # DEPENDS on tmp1 and tmp2 - must wait
```

Between stages:
```python
# Stage 1 result feeds into Stage 2
a = stage1(a)
a = stage2(a)  # DEPENDS on stage 1 - must wait
```

## Memory Bandwidth Analysis

### Load/Store Slot Utilization

**Current**: Sporadic, 1 at a time
```
Cycle 1: [load]
Cycle 2: [    ]
Cycle 3: [load]
Cycle 4: [    ]
...
```

**Optimized**: Saturate bandwidth, overlap with compute
```
Cycle 1: [vload][vload]  ← 16 elements loaded
Cycle 2: [vload][vload]  ← while previous loads being computed
...
```

### Compute-to-Memory Ratio

**Current**: ~36 cycles per item, ~5 memory ops
- Ratio: 7.2 compute cycles per memory op
- Load slots idle most of the time

**Optimized target**: ~1.5 cycles per item, ~0.14 memory ops (amortized)
- Batch loading saturates memory bandwidth
- Compute runs while memory transfers complete
