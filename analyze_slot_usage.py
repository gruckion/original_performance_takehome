"""
Analyze slot utilization in the current kernel.

This helps identify:
1. Which cycles have unused slots (opportunity for more work)
2. Which engines are bottlenecks (maxed out)
3. Where packing could be improved
"""

import sys
sys.path.insert(0, '/home/user/original_performance_takehome')

from perf_takehome import KernelBuilder
from problem import SLOT_LIMITS, VLEN
import random


def analyze_kernel():
    """Analyze slot utilization in the current kernel."""
    forest_height = 10
    rounds = 16
    batch_size = 256

    kb = KernelBuilder()
    kb.build_kernel(forest_height, 2047, batch_size, rounds)

    instrs = kb.instrs

    # Count operations per engine
    total_ops = {"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": 0}
    cycles_with_engine = {"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": 0}
    max_ops_in_cycle = {"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": 0}

    # Track slot utilization per cycle
    slot_usage_hist = {eng: [] for eng in total_ops}

    for cycle_idx, instr in enumerate(instrs):
        for eng in total_ops:
            if eng in instr:
                count = len(instr[eng])
                total_ops[eng] += count
                cycles_with_engine[eng] += 1
                max_ops_in_cycle[eng] = max(max_ops_in_cycle[eng], count)
                slot_usage_hist[eng].append(count)
            else:
                slot_usage_hist[eng].append(0)

    total_cycles = len(instrs)

    print("=" * 70)
    print("SLOT UTILIZATION ANALYSIS")
    print("=" * 70)
    print(f"\nTotal cycles: {total_cycles}")
    print(f"Scratch used: {kb.scratch_ptr} / 1536 words")
    print()

    print("Engine Statistics:")
    print("-" * 70)
    print(f"{'Engine':<10} {'Max Slots':<10} {'Total Ops':<12} {'Cycles Used':<12} {'Max/Cycle':<10} {'Avg/Cycle':<10}")
    print("-" * 70)

    for eng in ["alu", "valu", "load", "store", "flow"]:
        max_slots = SLOT_LIMITS[eng]
        ops = total_ops[eng]
        cycles_used = cycles_with_engine[eng]
        max_in_cycle = max_ops_in_cycle[eng]
        avg = ops / max(cycles_used, 1)
        print(f"{eng:<10} {max_slots:<10} {ops:<12} {cycles_used:<12} {max_in_cycle:<10} {avg:<10.2f}")

    print()
    print("Slot Utilization Analysis:")
    print("-" * 70)

    for eng in ["alu", "valu", "load", "store", "flow"]:
        max_slots = SLOT_LIMITS[eng]
        usage = slot_usage_hist[eng]

        # Calculate utilization
        total_possible = max_slots * total_cycles
        total_used = sum(usage)
        utilization = total_used / total_possible * 100

        # Count cycles at different utilization levels
        empty_cycles = sum(1 for u in usage if u == 0)
        partial_cycles = sum(1 for u in usage if 0 < u < max_slots)
        full_cycles = sum(1 for u in usage if u == max_slots)

        print(f"\n{eng.upper()} (max {max_slots} slots/cycle):")
        print(f"  Overall utilization: {utilization:.1f}%")
        print(f"  Empty cycles: {empty_cycles} ({empty_cycles/total_cycles*100:.1f}%)")
        print(f"  Partial cycles: {partial_cycles} ({partial_cycles/total_cycles*100:.1f}%)")
        print(f"  Full cycles: {full_cycles} ({full_cycles/total_cycles*100:.1f}%)")

        # Show usage distribution
        dist = {}
        for u in usage:
            dist[u] = dist.get(u, 0) + 1
        print(f"  Usage distribution: {dict(sorted(dist.items()))}")

    # Find potential bottleneck cycles
    print("\n" + "=" * 70)
    print("BOTTLENECK ANALYSIS")
    print("=" * 70)

    # Identify cycles where one engine is maxed
    bottleneck_cycles = {eng: 0 for eng in total_ops}
    for cycle_idx, instr in enumerate(instrs):
        for eng in total_ops:
            if eng in instr and len(instr[eng]) >= SLOT_LIMITS[eng]:
                bottleneck_cycles[eng] += 1

    print("\nCycles where engine is at max capacity:")
    for eng in ["alu", "valu", "load", "store", "flow"]:
        print(f"  {eng}: {bottleneck_cycles[eng]} cycles ({bottleneck_cycles[eng]/total_cycles*100:.1f}%)")

    # Look at co-occurrence patterns
    print("\n" + "=" * 70)
    print("CO-OCCURRENCE PATTERNS")
    print("=" * 70)

    # Count how often engines are used together
    patterns = {}
    for instr in instrs:
        engines_used = tuple(sorted([eng for eng in total_ops if eng in instr]))
        patterns[engines_used] = patterns.get(engines_used, 0) + 1

    print("\nMost common engine combinations:")
    for pattern, count in sorted(patterns.items(), key=lambda x: -x[1])[:10]:
        print(f"  {pattern}: {count} cycles ({count/total_cycles*100:.1f}%)")


if __name__ == "__main__":
    analyze_kernel()
