"""
Isolated test to compare index update strategies.

CURRENT APPROACH: 16 scalar ALU (8 AND + 8 ADD) + 1 VALU multiply_add
PROPOSED APPROACH: 3 VALU ops (AND + ADD + multiply_add)

This test isolates ONLY the index update portion to measure the difference.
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
    """Compute read/write dependencies for an operation."""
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
    """Pack operations into instruction bundles respecting dependencies."""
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


class IsolatedIndexTest:
    def __init__(self):
        self.scratch_ptr = 0
        self.scratch_debug = {}

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE
        return addr

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build_current_approach(self, num_iterations):
        """
        Current approach: 16 scalar ALU ops per iteration.
        - 8 AND operations: temp1[lane] = val[lane] & 1
        - 8 ADD operations: result[lane] = temp1[lane] + 1
        - 1 VALU multiply_add: idx = idx * 2 + result
        """
        ops = []

        # Allocate scratch
        const_one = self.alloc_scratch("const_one")
        const_two = self.alloc_scratch("const_two")
        v_one = self.alloc_scratch("v_one", VLEN)
        v_two = self.alloc_scratch("v_two", VLEN)

        # For each iteration block
        buffers = []
        for i in range(num_iterations):
            buffers.append({
                "val_vec": self.alloc_scratch(f"val_{i}", VLEN),
                "idx_vec": self.alloc_scratch(f"idx_{i}", VLEN),
                "temp1": self.alloc_scratch(f"temp1_{i}", VLEN),
                "result": self.alloc_scratch(f"result_{i}", VLEN),
            })

        # Setup constants
        ops.append(("load", ("const", const_one, 1)))
        ops.append(("load", ("const", const_two, 2)))
        ops.append(("valu", ("vbroadcast", v_one, const_one)))
        ops.append(("valu", ("vbroadcast", v_two, const_two)))

        # Initialize test values
        for i, buf in enumerate(buffers):
            ops.append(("load", ("const", buf["val_vec"], 100 + i)))
            ops.append(("load", ("const", buf["idx_vec"], i)))
            for lane in range(1, VLEN):
                ops.append(("load", ("const", buf["val_vec"] + lane, 100 + i + lane)))
                ops.append(("load", ("const", buf["idx_vec"] + lane, i + lane)))

        # THE OPERATION BEING TESTED - Current approach (scalar ALU)
        for buf in buffers:
            val_vec = buf["val_vec"]
            idx_vec = buf["idx_vec"]
            temp1 = buf["temp1"]
            result = buf["result"]

            # 8 AND + 8 ADD using scalar ALU
            for lane in range(VLEN):
                ops.append(("alu", ("&", temp1 + lane, val_vec + lane, const_one)))
                ops.append(("alu", ("+", result + lane, temp1 + lane, const_one)))

            # 1 VALU multiply_add
            ops.append(("valu", ("multiply_add", idx_vec, idx_vec, v_two, result)))

        return pack_operations(ops)

    def build_proposed_approach(self, num_iterations):
        """
        Proposed approach: 3 VALU ops per iteration.
        - 1 VALU AND: temp1 = val & v_one
        - 1 VALU ADD: result = temp1 + v_one
        - 1 VALU multiply_add: idx = idx * 2 + result
        """
        ops = []

        # Allocate scratch (reset pointer)
        self.scratch_ptr = 0
        self.scratch_debug = {}

        const_one = self.alloc_scratch("const_one")
        const_two = self.alloc_scratch("const_two")
        v_one = self.alloc_scratch("v_one", VLEN)
        v_two = self.alloc_scratch("v_two", VLEN)

        buffers = []
        for i in range(num_iterations):
            buffers.append({
                "val_vec": self.alloc_scratch(f"val_{i}", VLEN),
                "idx_vec": self.alloc_scratch(f"idx_{i}", VLEN),
                "temp1": self.alloc_scratch(f"temp1_{i}", VLEN),
                "result": self.alloc_scratch(f"result_{i}", VLEN),
            })

        # Setup constants
        ops.append(("load", ("const", const_one, 1)))
        ops.append(("load", ("const", const_two, 2)))
        ops.append(("valu", ("vbroadcast", v_one, const_one)))
        ops.append(("valu", ("vbroadcast", v_two, const_two)))

        # Initialize test values
        for i, buf in enumerate(buffers):
            ops.append(("load", ("const", buf["val_vec"], 100 + i)))
            ops.append(("load", ("const", buf["idx_vec"], i)))
            for lane in range(1, VLEN):
                ops.append(("load", ("const", buf["val_vec"] + lane, 100 + i + lane)))
                ops.append(("load", ("const", buf["idx_vec"] + lane, i + lane)))

        # THE OPERATION BEING TESTED - Proposed approach (all VALU)
        for buf in buffers:
            val_vec = buf["val_vec"]
            idx_vec = buf["idx_vec"]
            temp1 = buf["temp1"]
            result = buf["result"]

            # 3 VALU ops
            ops.append(("valu", ("&", temp1, val_vec, v_one)))
            ops.append(("valu", ("+", result, temp1, v_one)))
            ops.append(("valu", ("multiply_add", idx_vec, idx_vec, v_two, result)))

        return pack_operations(ops)


def run_isolated_test(instructions, debug_info):
    """Run instructions and return cycle count."""
    mem = [0] * 100  # Minimal memory
    machine = Machine(
        mem,
        instructions,
        debug_info,
        n_cores=1,
        trace=False,
    )
    machine.enable_pause = False
    machine.run()
    return machine.cycle


def main():
    print("=" * 60)
    print("ISOLATED INDEX UPDATE TEST")
    print("=" * 60)
    print()
    print("Comparing:")
    print("  CURRENT:  16 scalar ALU (8 AND + 8 ADD) + 1 VALU multiply_add")
    print("  PROPOSED: 3 VALU ops (AND + ADD + multiply_add)")
    print()

    # Test with different numbers of iterations to see scaling
    for num_iterations in [1, 4, 8, 17, 32]:
        print(f"\n--- Testing with {num_iterations} iteration(s) ---")

        # Current approach
        test1 = IsolatedIndexTest()
        instrs_current = test1.build_current_approach(num_iterations)
        cycles_current = run_isolated_test(instrs_current, test1.debug_info())

        # Proposed approach
        test2 = IsolatedIndexTest()
        instrs_proposed = test2.build_proposed_approach(num_iterations)
        cycles_proposed = run_isolated_test(instrs_proposed, test2.debug_info())

        print(f"  Current approach:  {cycles_current} cycles ({len(instrs_current)} bundles)")
        print(f"  Proposed approach: {cycles_proposed} cycles ({len(instrs_proposed)} bundles)")
        print(f"  Difference: {cycles_current - cycles_proposed} cycles")
        if cycles_proposed < cycles_current:
            print(f"  -> PROPOSED IS BETTER by {cycles_current - cycles_proposed} cycles")
        elif cycles_proposed > cycles_current:
            print(f"  -> CURRENT IS BETTER by {cycles_proposed - cycles_current} cycles")
        else:
            print(f"  -> SAME")

    print()
    print("=" * 60)
    print("CONCLUSION")
    print("=" * 60)


if __name__ == "__main__":
    main()
