# Memory Hierarchy & Profiling Analysis

## Real-World Memory Hierarchy

### The Memory Pyramid

```
                    ┌─────────────┐
                    │  Registers  │  ~1 cycle, ~KB
                    │   (fastest) │
                    ├─────────────┤
                    │   L1 Cache  │  ~4 cycles, 32-64KB
                    ├─────────────┤
                    │   L2 Cache  │  ~12 cycles, 256KB-1MB
                    ├─────────────┤
                    │   L3 Cache  │  ~40 cycles, 8-64MB
                    ├─────────────┤
                    │     RAM     │  ~100-300 cycles, GBs
                    ├─────────────┤
                    │  SSD/NVMe   │  ~10,000-100,000 cycles
                    ├─────────────┤
                    │     HDD     │  ~10,000,000 cycles
                    └─────────────┘
```

### GPU Memory Hierarchy (Relevant for AI)

```
┌──────────────────────────────────────────────────┐
│                    GPU                            │
│  ┌─────────────────────────────────────────────┐ │
│  │ SM (Streaming Multiprocessor)               │ │
│  │  ┌─────────────┐  ┌─────────────┐          │ │
│  │  │ Registers   │  │ Registers   │  32K/SM  │ │
│  │  │ (per thread)│  │ (per thread)│          │ │
│  │  └─────────────┘  └─────────────┘          │ │
│  │  ┌─────────────────────────────┐           │ │
│  │  │   Shared Memory (L1)       │  64-164KB │ │
│  │  │   (manually managed!)      │           │ │
│  │  └─────────────────────────────┘           │ │
│  └─────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────┐ │
│  │         L2 Cache                 4-6MB     │ │
│  └─────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────┐ │
│  │     Global Memory (HBM/GDDR)    16-80GB    │ │
│  │     ~500-900 GB/s bandwidth                │ │
│  └─────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────┘
```

**Key insight**: GPU **Shared Memory** is like this challenge's **Scratch Space** - manually managed, fast, limited.

## This Challenge's Memory Model

### Mapping to Real Hardware

| This Simulator | Real Hardware Equivalent | Characteristic |
|----------------|-------------------------|----------------|
| **Scratch** (1536 words) | Registers + Shared Memory | Direct access, limited size |
| **Memory** (variable) | Global Memory / RAM | Higher latency, unlimited |

### The Throughput Bottleneck

In this simulator, memory access latency is "free" BUT:
- `load` slots are limited to **2 per cycle**
- `store` slots are limited to **2 per cycle**

**The bottleneck is throughput, not latency.**

## Data Sizes for This Problem

### Problem Parameters

```python
forest_height = 10
n_nodes = 2^(10+1) - 1 = 2047 nodes
batch_size = 256
rounds = 16
```

### Memory Requirements

| Data | Size (words) | Fits in Scratch (1536)? |
|------|--------------|-------------------------|
| Tree values | 2047 | ❌ No |
| Input indices | 256 | ✅ Yes |
| Input values | 256 | ✅ Yes |
| Working variables | ~50 | ✅ Yes |
| Constants | ~20 | ✅ Yes |
| **Total needed** | ~2600 | Partial fit |

### Key Finding

The tree is too large for scratch, but batch data fits completely.

**Strategy**: Keep ALL batch data in scratch, stream tree lookups from memory.

## Scratch Allocation Plan

```
Scratch Space: 1536 words
═══════════════════════════════════════════════════
│ Section              │ Words │ Addresses        │
├──────────────────────┼───────┼──────────────────┤
│ Input indices        │ 256   │ 0-255            │
│ Input values         │ 256   │ 256-511          │
│ Vector temps (×8)    │ 160   │ 512-671          │
│ Scalar temps         │ 32    │ 672-703          │
│ Constants            │ 50    │ 704-753          │
│ Working vectors      │ 128   │ 754-881          │
├──────────────────────┼───────┼──────────────────┤
│ USED                 │ 882   │                  │
│ FREE                 │ 654   │ 882-1535         │
═══════════════════════════════════════════════════
```

## Profiling Techniques

### Classical Profiling Categories

| Technique | What It Measures | Real-World Tool | This Challenge |
|-----------|-----------------|-----------------|----------------|
| **Time profiling** | Where CPU time is spent | `perf`, `gprof` | Count instructions |
| **Memory profiling** | Allocations, access patterns | `valgrind` | Scratch usage |
| **Cache profiling** | Cache misses | `cachegrind` | Memory vs scratch |
| **Instruction profiling** | IPC, utilization | `perf stat` | Slot utilization |

### Using the Trace Visualization

```bash
# Generate trace
python perf_takehome.py Tests.test_kernel_trace

# Start visualization server
python watch_trace.py

# Open browser → click "Open Perfetto"
```

### What the Trace Shows

- **X-axis**: Cycle number
- **Y-axis**: Execution slots (alu-0 through alu-11, valu-0 through valu-5, etc.)
- **Empty space**: Wasted parallelism potential

```
Current trace (schematic):
Cycle 1:  [alu-0: +    ][          ][          ]...  ← 1/23 slots used
Cycle 2:  [load-0: load][          ]              ← 1/23 slots used

Optimized trace (goal):
Cycle 1:  [valu-0: +][valu-1: ^][valu-2: <<][load-0: vload][load-1: vload]
          ↑ 8 items  ↑ 8 items  ↑ 8 items   ↑ 8 items      ↑ 8 items
```

## Memory Access Pattern Analysis

### Current Pattern (Inefficient)

```python
for each item:
    LOAD index from memory      # 1 load
    LOAD value from memory      # 1 load
    LOAD tree node from memory  # 1 load
    ... compute ...
    STORE index to memory       # 1 store
    STORE value to memory       # 1 store
```

**Total**: 5 memory ops × 4096 iterations = **20,480 memory operations**

### Optimized Pattern

```python
# PRELOAD phase: bulk transfer to scratch
for i in 0..32:
    VLOAD 8 indices → scratch   # 32 vloads
    VLOAD 8 values → scratch    # 32 vloads

# COMPUTE phase: work entirely in scratch
for round in 0..16:
    for batch in 0..32:  # 8 items at a time
        LOAD 8 tree nodes (unavoidable - tree too big)
        ... compute in scratch ...

# POSTSTORE phase: bulk transfer to memory
for i in 0..32:
    VSTORE 8 indices → memory   # 32 vstores
    VSTORE 8 values → memory    # 32 vstores
```

**Total**: 64 bulk transfers + 512 tree loads = **576 memory operations** (~35× reduction)
