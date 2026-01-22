"""
Isolated test: Depth 3 tree lookup strategies.

CURRENT: Preloaded nodes + vselect cascade (many flow ops)
ALTERNATIVE: Just do scattered loads like depths 4+

The question: Is the vselect cascade actually faster than scattered loads?

Key insight:
- Scattered loads: 8 loads at 2/cycle = 4 cycles minimum
- Vselect cascade: Multiple vselect ops, but only 1 flow slot per cycle!

Let's count the operations in the current depth 3 code:
- 5 VALU ops (can run ~1 per cycle on critical path)
- 6 vselect ops (1 flow slot = 6 cycles!)

So vselect cascade might actually be 6+ cycles vs 4 cycles for loads!
"""

from collections import defaultdict
from problem import (
    SLOT_LIMITS,
    VLEN,
    SCRATCH_SIZE,
    Machine,
    DebugInfo,
)


def compute_dependencies(engine: str, operation: tuple):
    vec_addrs = lambda base: list(range(base, base + VLEN))
    reads, writes = [], []

    if engine == "alu":
        _, dst, src1, src2 = operation
        reads = [src1, src2]
        writes = [dst]
    elif engine == "valu":
        if operation[0] == "vbroadcast":
            _, dst, src = operation
            reads = [src]
            writes = vec_addrs(dst)
        elif operation[0] == "multiply_add":
            _, dst, a, b, c = operation
            reads = vec_addrs(a) + vec_addrs(b) + vec_addrs(c)
            writes = vec_addrs(dst)
        else:
            _, dst, a, b = operation
            reads = vec_addrs(a) + vec_addrs(b)
            writes = vec_addrs(dst)
    elif engine == "load":
        if operation[0] == "const":
            _, dst, _ = operation
            writes = [dst]
        elif operation[0] == "load":
            _, dst, addr = operation
            reads = [addr]
            writes = [dst]
    elif engine == "flow":
        if operation[0] == "vselect":
            _, dst, cond, a, b = operation
            reads = vec_addrs(cond) + vec_addrs(a) + vec_addrs(b)
            writes = vec_addrs(dst)

    return reads, writes


def pack_operations(ops_list):
    bundles = []
    slot_usage = []
    addr_ready = defaultdict(int)
    addr_last_write = defaultdict(lambda: -1)
    addr_last_read = defaultdict(lambda: -1)

    def get_or_create_bundle(idx):
        while len(bundles) <= idx:
            bundles.append({})
            slot_usage.append(defaultdict(int))

    def first_available_slot(eng, min_cycle):
        cycle = min_cycle
        limit = SLOT_LIMITS[eng]
        while True:
            get_or_create_bundle(cycle)
            if slot_usage[cycle][eng] < limit:
                return cycle
            cycle += 1

    for eng, op in ops_list:
        reads, writes = compute_dependencies(eng, op)

        earliest = 0
        for addr in reads:
            earliest = max(earliest, addr_ready[addr])
        for addr in writes:
            earliest = max(earliest, addr_last_write[addr] + 1, addr_last_read[addr])

        cycle = first_available_slot(eng, earliest)
        get_or_create_bundle(cycle)
        bundles[cycle].setdefault(eng, []).append(op)
        slot_usage[cycle][eng] += 1

        for addr in reads:
            addr_last_read[addr] = max(addr_last_read[addr], cycle)
        for addr in writes:
            addr_last_write[addr] = cycle
            addr_ready[addr] = cycle + 1

    return [b for b in bundles if b]


class Depth3Test:
    def __init__(self):
        self.scratch_ptr = 0
        self.scratch_debug = {}
        self.const_map = {}

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        return addr

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def get_const(self, val, ops):
        if val not in self.const_map:
            addr = self.alloc_scratch(f"c_{val}")
            ops.append(("load", ("const", addr, val)))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_vselect_approach(self, num_blocks):
        """
        Current approach: Preloaded nodes + vselect cascade.
        Mimics the current depth 3 implementation.
        """
        ops = []
        self.scratch_ptr = 0
        self.scratch_debug = {}
        self.const_map = {}

        # Setup constants
        const_one = self.get_const(1, ops)
        const_two = self.get_const(2, ops)
        const_four = self.get_const(4, ops)
        const_seven = self.get_const(7, ops)

        v_one = self.alloc_scratch("v_one", VLEN)
        v_two = self.alloc_scratch("v_two", VLEN)
        v_four = self.alloc_scratch("v_four", VLEN)
        v_seven = self.alloc_scratch("v_seven", VLEN)

        ops.append(("valu", ("vbroadcast", v_one, const_one)))
        ops.append(("valu", ("vbroadcast", v_two, const_two)))
        ops.append(("valu", ("vbroadcast", v_four, const_four)))
        ops.append(("valu", ("vbroadcast", v_seven, const_seven)))

        # Preload nodes 7-14 (level 3)
        tree_base = self.get_const(100, ops)
        tmp1 = self.alloc_scratch("tmp1")
        preloaded_nodes = []
        for i in range(7, 15):  # nodes 7-14
            scalar_slot = self.alloc_scratch(f"tree_s_{i}")
            vec_slot = self.alloc_scratch(f"v_tree_{i}", VLEN)
            offset = self.get_const(i, ops)
            ops.append(("alu", ("+", tmp1, tree_base, offset)))
            ops.append(("load", ("load", scalar_slot, tmp1)))
            ops.append(("valu", ("vbroadcast", vec_slot, scalar_slot)))
            preloaded_nodes.append(vec_slot)

        # Buffers
        buffers = []
        for i in range(num_blocks):
            buffers.append({
                "idx_vec": self.alloc_scratch(f"idx_{i}", VLEN),
                "result": self.alloc_scratch(f"result_{i}", VLEN),
                "temp1": self.alloc_scratch(f"t1_{i}", VLEN),
                "temp2": self.alloc_scratch(f"t2_{i}", VLEN),
                "temp3": self.alloc_scratch(f"t3_{i}", VLEN),
            })

        # Initialize indices (depth 3 = indices 7-14)
        for i, buf in enumerate(buffers):
            for lane in range(VLEN):
                ops.append(("load", ("const", buf["idx_vec"] + lane, 7 + (i * VLEN + lane) % 8)))

        # VSELECT CASCADE (mimics current depth 3 code)
        for buf in buffers:
            idx_vec = buf["idx_vec"]
            result = buf["result"]
            temp1 = buf["temp1"]
            temp2 = buf["temp2"]
            temp3 = buf["temp3"]

            # temp1 = idx - 7 (gives 0-7)
            ops.append(("valu", ("-", temp1, idx_vec, v_seven)))
            # temp2 = temp1 & 1 (bit 0)
            ops.append(("valu", ("&", temp2, temp1, v_one)))
            # temp3 = temp1 & 2 (bit 1)
            ops.append(("valu", ("&", temp3, temp1, v_two)))

            # 6 vselects (only 1 flow slot per cycle!)
            ops.append(("flow", ("vselect", result, temp2, preloaded_nodes[1], preloaded_nodes[0])))
            ops.append(("flow", ("vselect", temp1, temp2, preloaded_nodes[3], preloaded_nodes[2])))
            ops.append(("flow", ("vselect", temp1, temp3, temp1, result)))
            ops.append(("flow", ("vselect", result, temp2, preloaded_nodes[5], preloaded_nodes[4])))
            ops.append(("flow", ("vselect", temp2, temp2, preloaded_nodes[7], preloaded_nodes[6])))
            ops.append(("flow", ("vselect", result, temp3, temp2, result)))

            # Final select on bit 2
            ops.append(("valu", ("-", temp2, idx_vec, v_seven)))
            ops.append(("valu", ("&", temp2, temp2, v_four)))
            ops.append(("flow", ("vselect", result, temp2, result, temp1)))

        return pack_operations(ops)

    def build_scatter_load_approach(self, num_blocks):
        """
        Alternative: Just do scattered loads like depths 4+.
        8 scattered loads = 4 cycles (2 loads/cycle).
        """
        ops = []
        self.scratch_ptr = 0
        self.scratch_debug = {}
        self.const_map = {}

        tree_base = self.get_const(100, ops)
        v_tree_base = self.alloc_scratch("v_tree_base", VLEN)
        ops.append(("valu", ("vbroadcast", v_tree_base, tree_base)))

        # Buffers
        buffers = []
        for i in range(num_blocks):
            buffers.append({
                "idx_vec": self.alloc_scratch(f"idx_{i}", VLEN),
                "result": self.alloc_scratch(f"result_{i}", VLEN),
                "temp1": self.alloc_scratch(f"t1_{i}", VLEN),
            })

        # Initialize indices
        for i, buf in enumerate(buffers):
            for lane in range(VLEN):
                ops.append(("load", ("const", buf["idx_vec"] + lane, 7 + (i * VLEN + lane) % 8)))

        # SCATTERED LOADS (8 per block)
        for buf in buffers:
            idx_vec = buf["idx_vec"]
            result = buf["result"]
            temp1 = buf["temp1"]

            # Compute addresses
            for lane in range(VLEN):
                ops.append(("alu", ("+", temp1 + lane, v_tree_base + lane, idx_vec + lane)))

            # 8 scattered loads (2 per cycle = 4 cycles)
            for lane in range(VLEN):
                ops.append(("load", ("load", result + lane, temp1 + lane)))

        return pack_operations(ops)


def analyze_bundles(bundles):
    """Analyze slot usage."""
    stats = {"alu": 0, "valu": 0, "load": 0, "flow": 0}
    for bundle in bundles:
        for eng in stats:
            if eng in bundle:
                stats[eng] += len(bundle[eng])
    return stats


def run_test(instructions, debug_info):
    mem = [0] * 200
    for i in range(100):
        mem[100 + i] = 1000 + i
    machine = Machine(mem, instructions, debug_info, n_cores=1, trace=False)
    machine.enable_pause = False
    machine.run()
    return machine.cycle


def main():
    print("=" * 70)
    print("ISOLATED DEPTH 3 TEST: Vselect Cascade vs Scattered Loads")
    print("=" * 70)
    print()
    print("VSELECT approach:")
    print("  - 3 VALU ops (bit extraction)")
    print("  - 7 flow vselect ops (BUT only 1 flow slot/cycle!)")
    print("  - Plus preload cost (amortized)")
    print()
    print("SCATTER LOAD approach:")
    print("  - 8 ALU ops (address calc) - 1 cycle")
    print("  - 8 loads (2 per cycle = 4 cycles)")
    print()

    for num_blocks in [1, 2, 4, 8, 17, 32]:
        print(f"\n{'='*70}")
        print(f"Testing with {num_blocks} block(s) (setup + {num_blocks} lookups)")
        print("=" * 70)

        test1 = Depth3Test()
        instrs_vselect = test1.build_vselect_approach(num_blocks)
        cycles_vselect = run_test(instrs_vselect, test1.debug_info())
        stats1 = analyze_bundles(instrs_vselect)

        test2 = Depth3Test()
        instrs_scatter = test2.build_scatter_load_approach(num_blocks)
        cycles_scatter = run_test(instrs_scatter, test2.debug_info())
        stats2 = analyze_bundles(instrs_scatter)

        print(f"\nVselect cascade:")
        print(f"  Total cycles: {cycles_vselect}")
        print(f"  Operations: ALU={stats1['alu']}, VALU={stats1['valu']}, LOAD={stats1['load']}, FLOW={stats1['flow']}")

        print(f"\nScattered loads:")
        print(f"  Total cycles: {cycles_scatter}")
        print(f"  Operations: ALU={stats2['alu']}, VALU={stats2['valu']}, LOAD={stats2['load']}, FLOW={stats2['flow']}")

        diff = cycles_vselect - cycles_scatter
        print(f"\nDifference: {diff} cycles")
        if diff > 0:
            print(f"  -> SCATTER IS FASTER by {diff} cycles!")
            print(f"  -> Per-block savings: {diff / num_blocks:.1f} cycles")
        elif diff < 0:
            print(f"  -> VSELECT IS FASTER by {-diff} cycles")
        else:
            print(f"  -> SAME")


if __name__ == "__main__":
    main()
