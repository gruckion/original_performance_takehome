"""
Isolated test for index update WITH hash computation.

The key insight is that the scalar ALU approach might benefit from
packing with other operations. Let's test when hash + index update
happen together.
"""

from collections import defaultdict
from problem import (
    SLOT_LIMITS,
    VLEN,
    SCRATCH_SIZE,
    Machine,
    DebugInfo,
    HASH_STAGES,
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


class CombinedTest:
    def __init__(self):
        self.scratch_ptr = 0
        self.scratch_debug = {}
        self.const_map = {}

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE
        return addr

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def get_const(self, val, ops):
        if val not in self.const_map:
            addr = self.alloc_scratch(f"c_{val}")
            ops.append(("load", ("const", addr, val)))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_current_approach(self, num_blocks):
        """
        Current: Uses scalar ALU for XOR and index update.
        """
        ops = []
        self.scratch_ptr = 0
        self.scratch_debug = {}
        self.const_map = {}

        # Constants
        const_one = self.get_const(1, ops)
        const_two = self.get_const(2, ops)
        v_one = self.alloc_scratch("v_one", VLEN)
        v_two = self.alloc_scratch("v_two", VLEN)

        ops.append(("valu", ("vbroadcast", v_one, const_one)))
        ops.append(("valu", ("vbroadcast", v_two, const_two)))

        # Hash constants (with fusion for stages 0, 2, 4)
        v_hash_consts = {}
        v_hash_multipliers = {}
        for op1, val1, op2, op3, val3 in HASH_STAGES:
            if val1 not in v_hash_consts:
                scalar = self.get_const(val1, ops)
                v_const = self.alloc_scratch(f"vh_{val1}", VLEN)
                ops.append(("valu", ("vbroadcast", v_const, scalar)))
                v_hash_consts[val1] = v_const

            if op1 == "+" and op2 == "+" and op3 == "<<":
                multiplier = 1 + (1 << val3)
                if multiplier not in v_hash_multipliers:
                    scalar = self.get_const(multiplier, ops)
                    v_mult = self.alloc_scratch(f"vm_{multiplier}", VLEN)
                    ops.append(("valu", ("vbroadcast", v_mult, scalar)))
                    v_hash_multipliers[multiplier] = v_mult
            else:
                if val3 not in v_hash_consts:
                    scalar = self.get_const(val3, ops)
                    v_const = self.alloc_scratch(f"vh_{val3}", VLEN)
                    ops.append(("valu", ("vbroadcast", v_const, scalar)))
                    v_hash_consts[val3] = v_const

        # Buffers for blocks
        buffers = []
        for i in range(num_blocks):
            buffers.append({
                "val_vec": self.alloc_scratch(f"val_{i}", VLEN),
                "idx_vec": self.alloc_scratch(f"idx_{i}", VLEN),
                "node_vec": self.alloc_scratch(f"node_{i}", VLEN),
                "temp1": self.alloc_scratch(f"t1_{i}", VLEN),
                "temp2": self.alloc_scratch(f"t2_{i}", VLEN),
            })

        # Initialize values
        for i, buf in enumerate(buffers):
            for lane in range(VLEN):
                ops.append(("load", ("const", buf["val_vec"] + lane, 1000 + i * VLEN + lane)))
                ops.append(("load", ("const", buf["idx_vec"] + lane, i * VLEN + lane)))
                ops.append(("load", ("const", buf["node_vec"] + lane, 500 + lane)))

        # MAIN COMPUTATION (what we're testing)
        for buf in buffers:
            val_vec = buf["val_vec"]
            idx_vec = buf["idx_vec"]
            node_vec = buf["node_vec"]
            temp1 = buf["temp1"]
            temp2 = buf["temp2"]

            # XOR with node using SCALAR ALU (CURRENT)
            for lane in range(VLEN):
                ops.append(("alu", ("^", val_vec + lane, val_vec + lane, node_vec + lane)))

            # Hash computation (same in both approaches)
            for op1, val1, op2, op3, val3 in HASH_STAGES:
                if op1 == "+" and op2 == "+" and op3 == "<<":
                    multiplier = 1 + (1 << val3)
                    ops.append(("valu", ("multiply_add", val_vec, val_vec, v_hash_multipliers[multiplier], v_hash_consts[val1])))
                else:
                    ops.append(("valu", (op1, temp1, val_vec, v_hash_consts[val1])))
                    ops.append(("valu", (op3, temp2, val_vec, v_hash_consts[val3])))
                    ops.append(("valu", (op2, val_vec, temp1, temp2)))

            # Index update using SCALAR ALU (CURRENT)
            for lane in range(VLEN):
                ops.append(("alu", ("&", temp1 + lane, val_vec + lane, const_one)))
                ops.append(("alu", ("+", temp2 + lane, temp1 + lane, const_one)))
            ops.append(("valu", ("multiply_add", idx_vec, idx_vec, v_two, temp2)))

        return pack_operations(ops)

    def build_proposed_approach(self, num_blocks):
        """
        Proposed: Uses VALU for XOR and index update.
        """
        ops = []
        self.scratch_ptr = 0
        self.scratch_debug = {}
        self.const_map = {}

        # Constants
        const_one = self.get_const(1, ops)
        const_two = self.get_const(2, ops)
        v_one = self.alloc_scratch("v_one", VLEN)
        v_two = self.alloc_scratch("v_two", VLEN)

        ops.append(("valu", ("vbroadcast", v_one, const_one)))
        ops.append(("valu", ("vbroadcast", v_two, const_two)))

        # Hash constants
        v_hash_consts = {}
        v_hash_multipliers = {}
        for op1, val1, op2, op3, val3 in HASH_STAGES:
            if val1 not in v_hash_consts:
                scalar = self.get_const(val1, ops)
                v_const = self.alloc_scratch(f"vh_{val1}", VLEN)
                ops.append(("valu", ("vbroadcast", v_const, scalar)))
                v_hash_consts[val1] = v_const

            if op1 == "+" and op2 == "+" and op3 == "<<":
                multiplier = 1 + (1 << val3)
                if multiplier not in v_hash_multipliers:
                    scalar = self.get_const(multiplier, ops)
                    v_mult = self.alloc_scratch(f"vm_{multiplier}", VLEN)
                    ops.append(("valu", ("vbroadcast", v_mult, scalar)))
                    v_hash_multipliers[multiplier] = v_mult
            else:
                if val3 not in v_hash_consts:
                    scalar = self.get_const(val3, ops)
                    v_const = self.alloc_scratch(f"vh_{val3}", VLEN)
                    ops.append(("valu", ("vbroadcast", v_const, scalar)))
                    v_hash_consts[val3] = v_const

        # Buffers
        buffers = []
        for i in range(num_blocks):
            buffers.append({
                "val_vec": self.alloc_scratch(f"val_{i}", VLEN),
                "idx_vec": self.alloc_scratch(f"idx_{i}", VLEN),
                "node_vec": self.alloc_scratch(f"node_{i}", VLEN),
                "temp1": self.alloc_scratch(f"t1_{i}", VLEN),
                "temp2": self.alloc_scratch(f"t2_{i}", VLEN),
            })

        # Initialize
        for i, buf in enumerate(buffers):
            for lane in range(VLEN):
                ops.append(("load", ("const", buf["val_vec"] + lane, 1000 + i * VLEN + lane)))
                ops.append(("load", ("const", buf["idx_vec"] + lane, i * VLEN + lane)))
                ops.append(("load", ("const", buf["node_vec"] + lane, 500 + lane)))

        # MAIN COMPUTATION (what we're testing)
        for buf in buffers:
            val_vec = buf["val_vec"]
            idx_vec = buf["idx_vec"]
            node_vec = buf["node_vec"]
            temp1 = buf["temp1"]
            temp2 = buf["temp2"]

            # XOR with node using VALU (PROPOSED)
            ops.append(("valu", ("^", val_vec, val_vec, node_vec)))

            # Hash computation (same)
            for op1, val1, op2, op3, val3 in HASH_STAGES:
                if op1 == "+" and op2 == "+" and op3 == "<<":
                    multiplier = 1 + (1 << val3)
                    ops.append(("valu", ("multiply_add", val_vec, val_vec, v_hash_multipliers[multiplier], v_hash_consts[val1])))
                else:
                    ops.append(("valu", (op1, temp1, val_vec, v_hash_consts[val1])))
                    ops.append(("valu", (op3, temp2, val_vec, v_hash_consts[val3])))
                    ops.append(("valu", (op2, val_vec, temp1, temp2)))

            # Index update using VALU (PROPOSED)
            ops.append(("valu", ("&", temp1, val_vec, v_one)))
            ops.append(("valu", ("+", temp2, temp1, v_one)))
            ops.append(("valu", ("multiply_add", idx_vec, idx_vec, v_two, temp2)))

        return pack_operations(ops)


def analyze_bundles(bundles):
    """Analyze slot usage in bundles."""
    alu_cycles = 0
    valu_cycles = 0
    for bundle in bundles:
        if "alu" in bundle:
            alu_cycles += 1
        if "valu" in bundle:
            valu_cycles += 1
    return alu_cycles, valu_cycles


def run_test(instructions, debug_info):
    mem = [0] * 100
    machine = Machine(mem, instructions, debug_info, n_cores=1, trace=False)
    machine.enable_pause = False
    machine.run()
    return machine.cycle


def main():
    print("=" * 70)
    print("COMBINED TEST: XOR + HASH + INDEX UPDATE")
    print("=" * 70)
    print()
    print("CURRENT:  Scalar ALU for XOR (8 ops) and index update AND/ADD (16 ops)")
    print("PROPOSED: VALU for XOR (1 op) and index update AND/ADD (2 ops)")
    print()

    for num_blocks in [1, 2, 4, 8, 17]:
        print(f"\n{'='*70}")
        print(f"Testing with {num_blocks} block(s) ({num_blocks * VLEN} elements)")
        print("=" * 70)

        test1 = CombinedTest()
        instrs_current = test1.build_current_approach(num_blocks)
        cycles_current = run_test(instrs_current, test1.debug_info())
        alu1, valu1 = analyze_bundles(instrs_current)

        test2 = CombinedTest()
        instrs_proposed = test2.build_proposed_approach(num_blocks)
        cycles_proposed = run_test(instrs_proposed, test2.debug_info())
        alu2, valu2 = analyze_bundles(instrs_proposed)

        print(f"\nCurrent approach:")
        print(f"  Total cycles: {cycles_current}")
        print(f"  Bundles using ALU: {alu1}, using VALU: {valu1}")

        print(f"\nProposed approach:")
        print(f"  Total cycles: {cycles_proposed}")
        print(f"  Bundles using ALU: {alu2}, using VALU: {valu2}")

        diff = cycles_current - cycles_proposed
        print(f"\nDifference: {diff} cycles")
        if diff > 0:
            print(f"  -> PROPOSED SAVES {diff} cycles ({diff/cycles_current*100:.1f}% improvement)")
        elif diff < 0:
            print(f"  -> CURRENT SAVES {-diff} cycles ({-diff/cycles_proposed*100:.1f}% improvement)")
        else:
            print(f"  -> SAME")

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
