"""
Examine the 155 cycles where VALU is full but ALU has slack.
What operations are happening? Can any VALU ops be converted to ALU?
"""

import sys
sys.path.insert(0, '/home/user/original_performance_takehome')

from perf_takehome import KernelBuilder
from problem import SLOT_LIMITS, VLEN


def examine_slack_cycles():
    """Examine cycles with VALU full but ALU slack."""
    forest_height = 10
    rounds = 16
    batch_size = 256

    kb = KernelBuilder()
    kb.build_kernel(forest_height, 2047, batch_size, rounds)

    instrs = kb.instrs

    # Find cycles where VALU is full but ALU has slack
    slack_cycles = []
    for cycle_idx, instr in enumerate(instrs):
        valu_count = len(instr.get("valu", []))
        alu_count = len(instr.get("alu", []))

        if valu_count >= SLOT_LIMITS["valu"] and alu_count < SLOT_LIMITS["alu"]:
            alu_slack = SLOT_LIMITS["alu"] - alu_count
            slack_cycles.append((cycle_idx, instr, alu_slack))

    print("=" * 70)
    print("EXAMINING VALU-FULL, ALU-SLACK CYCLES")
    print("=" * 70)
    print(f"\nTotal such cycles: {len(slack_cycles)}")

    # Categorize by what VALU ops are being done
    valu_op_patterns = {}
    alu_slack_by_pattern = {}

    for cycle_idx, instr, alu_slack in slack_cycles:
        valu_ops = instr.get("valu", [])
        valu_op_types = tuple(sorted([op[0] for op in valu_ops]))

        if valu_op_types not in valu_op_patterns:
            valu_op_patterns[valu_op_types] = 0
            alu_slack_by_pattern[valu_op_types] = []
        valu_op_patterns[valu_op_types] += 1
        alu_slack_by_pattern[valu_op_types].append(alu_slack)

    print("\nVALU operation patterns in these cycles:")
    print("-" * 70)
    for pattern, count in sorted(valu_op_patterns.items(), key=lambda x: -x[1]):
        avg_slack = sum(alu_slack_by_pattern[pattern]) / len(alu_slack_by_pattern[pattern])
        print(f"  {pattern}: {count} cycles, avg ALU slack: {avg_slack:.1f}")

    # Show some example cycles
    print("\n" + "=" * 70)
    print("EXAMPLE SLACK CYCLES")
    print("=" * 70)

    shown_patterns = set()
    for cycle_idx, instr, alu_slack in slack_cycles[:20]:
        valu_ops = instr.get("valu", [])
        valu_op_types = tuple(sorted([op[0] for op in valu_ops]))

        if valu_op_types not in shown_patterns:
            shown_patterns.add(valu_op_types)
            print(f"\nCycle {cycle_idx} (ALU slack: {alu_slack}):")
            print(f"  VALU ops ({len(valu_ops)}):")
            for op in valu_ops:
                print(f"    {op}")
            alu_ops = instr.get("alu", [])
            print(f"  ALU ops ({len(alu_ops)}):")
            for op in alu_ops[:3]:
                print(f"    {op}")
            if len(alu_ops) > 3:
                print(f"    ... and {len(alu_ops) - 3} more")

    # Analyze which VALU ops could potentially be converted to ALU
    print("\n" + "=" * 70)
    print("VALU OPS THAT COULD POTENTIALLY USE ALU INSTEAD")
    print("=" * 70)
    print("""
VALU operations that could theoretically be done with 8 scalar ALU ops:
- valu +  → 8 × alu +
- valu -  → 8 × alu -
- valu ^  → 8 × alu ^
- valu &  → 8 × alu &
- valu << → 8 × alu <<
- valu >> → 8 × alu >>

Operations that MUST stay VALU:
- multiply_add (no ALU equivalent)
- vbroadcast (no ALU equivalent)

Let's count convertible vs non-convertible VALU ops in slack cycles:
""")

    convertible = 0
    non_convertible = 0
    convertible_by_type = {}

    for cycle_idx, instr, alu_slack in slack_cycles:
        for op in instr.get("valu", []):
            op_type = op[0]
            if op_type in ["+", "-", "^", "&", "<<", ">>"]:
                convertible += 1
                convertible_by_type[op_type] = convertible_by_type.get(op_type, 0) + 1
            else:
                non_convertible += 1

    print(f"  Convertible VALU ops: {convertible}")
    for op_type, count in sorted(convertible_by_type.items(), key=lambda x: -x[1]):
        print(f"    {op_type}: {count}")
    print(f"  Non-convertible VALU ops: {non_convertible}")

    # Check if converting would help
    print("\n" + "=" * 70)
    print("WOULD CONVERSION HELP?")
    print("=" * 70)

    could_save_cycles = 0
    for cycle_idx, instr, alu_slack in slack_cycles:
        valu_ops = instr.get("valu", [])
        # Check if we have convertible ops AND enough ALU slack
        convertible_in_cycle = sum(1 for op in valu_ops if op[0] in ["+", "-", "^", "&", "<<", ">>"])

        if convertible_in_cycle > 0:
            # Each VALU op converted needs 8 ALU slots
            # But VALU being at 6 means we're still bound by 6 VALU ops
            # Converting 1 VALU → 8 ALU would reduce VALU to 5
            # BUT we need 8 ALU slots available
            if alu_slack >= 8:
                could_save_cycles += 1

    print(f"\nCycles where conversion might help (ALU slack >= 8): {could_save_cycles}")
    print("""
Note: Converting VALU→ALU only helps if:
1. The VALU op has a dependency that's holding things up
2. AND we have enough ALU slack to absorb 8 ops
3. AND there's no other VALU op waiting for the same data

Since these cycles already have VALU at max, the bottleneck is likely
dependencies, not slot availability. Simple conversion wouldn't help.
""")


if __name__ == "__main__":
    examine_slack_cycles()
