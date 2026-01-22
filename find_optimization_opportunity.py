"""
Find specific optimization opportunities by identifying cycles where:
1. VALU is at max but ALU has slack → Could shift work to ALU
2. LOAD is at max but other engines have slack → Load is bottleneck
"""

import sys
sys.path.insert(0, '/home/user/original_performance_takehome')

from perf_takehome import KernelBuilder
from problem import SLOT_LIMITS, VLEN


def analyze_tradeoff_opportunities():
    """Find cycles where VALU→ALU trade could help."""
    forest_height = 10
    rounds = 16
    batch_size = 256

    kb = KernelBuilder()
    kb.build_kernel(forest_height, 2047, batch_size, rounds)

    instrs = kb.instrs

    # Find cycles where VALU is full but ALU has slack
    valu_full_alu_slack = 0
    alu_slack_total = 0

    # Find cycles where LOAD is full (bottleneck)
    load_bottleneck = 0

    # Find cycles where FLOW is empty but VALU is full
    flow_empty_valu_full = 0

    for cycle_idx, instr in enumerate(instrs):
        valu_count = len(instr.get("valu", []))
        alu_count = len(instr.get("alu", []))
        load_count = len(instr.get("load", []))
        flow_count = len(instr.get("flow", []))

        # VALU at max, ALU has slack
        if valu_count >= SLOT_LIMITS["valu"] and alu_count < SLOT_LIMITS["alu"]:
            valu_full_alu_slack += 1
            alu_slack_total += SLOT_LIMITS["alu"] - alu_count

        # LOAD at max
        if load_count >= SLOT_LIMITS["load"]:
            load_bottleneck += 1

        # FLOW empty but VALU full
        if flow_count == 0 and valu_count >= SLOT_LIMITS["valu"]:
            flow_empty_valu_full += 1

    total_cycles = len(instrs)

    print("=" * 70)
    print("OPTIMIZATION OPPORTUNITY ANALYSIS")
    print("=" * 70)
    print()
    print(f"Total cycles: {total_cycles}")
    print()

    print("Trade-off opportunities:")
    print("-" * 70)
    print(f"\n1. VALU-maxed but ALU-has-slack cycles: {valu_full_alu_slack}")
    print(f"   Total ALU slots available in those cycles: {alu_slack_total}")
    if valu_full_alu_slack > 0:
        print(f"   Avg ALU slack per such cycle: {alu_slack_total / valu_full_alu_slack:.1f} slots")
        print(f"   Potential: Could trade {valu_full_alu_slack} VALU ops for {alu_slack_total} ALU ops")
    else:
        print("   No opportunity here - when VALU is full, ALU is also full")

    print(f"\n2. LOAD-maxed (bottleneck) cycles: {load_bottleneck}")
    print(f"   This represents: {load_bottleneck / total_cycles * 100:.1f}% of cycles")
    print("   LOAD bottleneck is hard to optimize without restructuring memory access")

    print(f"\n3. FLOW-empty but VALU-full cycles: {flow_empty_valu_full}")
    print(f"   Potential: vselect operations could be added without cost")

    # Detailed breakdown of a sample of cycles
    print("\n" + "=" * 70)
    print("SAMPLE CYCLE BREAKDOWN")
    print("=" * 70)

    # Sample some cycles with different characteristics
    sample_indices = [0, 10, 50, 100, 500, 1000, 1200]
    for idx in sample_indices:
        if idx < len(instrs):
            instr = instrs[idx]
            print(f"\nCycle {idx}:")
            for eng in ["alu", "valu", "load", "store", "flow"]:
                if eng in instr:
                    ops = instr[eng]
                    print(f"  {eng}: {len(ops)}/{SLOT_LIMITS[eng]} - {[op[0] if isinstance(op, tuple) else op for op in ops[:3]]}...")

    # Count operation types
    print("\n" + "=" * 70)
    print("OPERATION TYPE COUNTS")
    print("=" * 70)

    op_counts = {}
    for instr in instrs:
        for eng, ops in instr.items():
            for op in ops:
                if isinstance(op, tuple):
                    key = (eng, op[0])
                    op_counts[key] = op_counts.get(key, 0) + 1

    print("\nMost common operations:")
    for (eng, op_type), count in sorted(op_counts.items(), key=lambda x: -x[1])[:20]:
        print(f"  {eng} {op_type}: {count}")


if __name__ == "__main__":
    analyze_tradeoff_opportunities()
