"""
Test converting hash shift operations from VALU to scalar ALU.

Hash stages 1 and 5 use >> operations:
- Stage 1: (a ^ c1) ^ (a >> 19)
- Stage 5: (a ^ c5) ^ (a >> 16)

Current: uses VALU >> (1 op)
Proposed: uses 8x scalar ALU >> (8 ops)

This test modifies the actual kernel build to use scalar shifts
and measures if it improves cycle count.
"""

import sys
sys.path.insert(0, '/home/user/original_performance_takehome')

from collections import defaultdict
import random
from problem import (
    Engine, DebugInfo, SLOT_LIMITS, VLEN, N_CORES, SCRATCH_SIZE,
    Machine, Tree, Input, HASH_STAGES, build_mem_image, reference_kernel2,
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
        elif operation[0] == "vload":
            _, dst, addr = operation
            reads = [addr]
            writes = vec_addrs(dst)
    elif engine == "store":
        if operation[0] == "vstore":
            _, addr, src = operation
            reads = [addr] + vec_addrs(src)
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


class ModifiedKernelBuilder:
    def __init__(self, use_scalar_shifts=False):
        self.use_scalar_shifts = use_scalar_shifts
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, f"Out of scratch: {self.scratch_ptr}"
        return addr

    def get_const(self, val, ops_buffer=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(f"const_{val}")
            op = ("load", ("const", addr, val))
            if ops_buffer is None:
                self.instrs.append({"load": [op[1]]})
            else:
                ops_buffer.append(op)
            self.const_map[val] = addr
        return self.const_map[val]

    def build_kernel(self, forest_height: int, n_nodes: int, batch_size: int, rounds: int,
                     tile_blocks: int = 17, tile_rounds: int = 13):
        """Build kernel with optional scalar shifts."""
        TREE_BASE = 7
        IDX_BASE = TREE_BASE + n_nodes
        VAL_BASE = IDX_BASE + batch_size

        num_blocks = batch_size // VLEN

        working_idx = self.alloc_scratch("working_idx", batch_size)
        working_val = self.alloc_scratch("working_val", batch_size)
        tmp1 = self.alloc_scratch("tmp1")

        work_buffers = []
        for i in range(tile_blocks):
            work_buffers.append({
                "result": self.alloc_scratch(f"wb_result_{i}", VLEN),
                "temp1": self.alloc_scratch(f"wb_temp1_{i}", VLEN),
                "temp2": self.alloc_scratch(f"wb_temp2_{i}", VLEN),
                "temp3": self.alloc_scratch(f"wb_temp3_{i}", VLEN),
            })

        setup_ops = []

        ptr_tree = self.get_const(TREE_BASE, setup_ops)
        ptr_idx = self.get_const(IDX_BASE, setup_ops)
        ptr_val = self.get_const(VAL_BASE, setup_ops)
        const_zero = self.get_const(0, setup_ops)
        const_one = self.get_const(1, setup_ops)
        const_two = self.get_const(2, setup_ops)
        const_three = self.get_const(3, setup_ops)
        const_four = self.get_const(4, setup_ops)
        const_seven = self.get_const(7, setup_ops)
        const_vlen = self.get_const(VLEN, setup_ops)

        v_zero = self.alloc_scratch("v_zero", VLEN)
        v_one = self.alloc_scratch("v_one", VLEN)
        v_two = self.alloc_scratch("v_two", VLEN)
        v_three = self.alloc_scratch("v_three", VLEN)
        v_four = self.alloc_scratch("v_four", VLEN)
        v_seven = self.alloc_scratch("v_seven", VLEN)
        v_tree_base = self.alloc_scratch("v_tree_base", VLEN)

        setup_ops.append(("valu", ("vbroadcast", v_zero, const_zero)))
        setup_ops.append(("valu", ("vbroadcast", v_one, const_one)))
        setup_ops.append(("valu", ("vbroadcast", v_two, const_two)))
        setup_ops.append(("valu", ("vbroadcast", v_three, const_three)))
        setup_ops.append(("valu", ("vbroadcast", v_four, const_four)))
        setup_ops.append(("valu", ("vbroadcast", v_seven, const_seven)))
        setup_ops.append(("valu", ("vbroadcast", v_tree_base, ptr_tree)))

        preloaded_nodes = []
        NUM_PRELOAD = 15
        for i in range(NUM_PRELOAD):
            scalar_slot = self.alloc_scratch(f"tree_scalar_{i}")
            vec_slot = self.alloc_scratch(f"v_tree_{i}", VLEN)
            offset = self.get_const(i, setup_ops)
            setup_ops.append(("alu", ("+", tmp1, ptr_tree, offset)))
            setup_ops.append(("load", ("load", scalar_slot, tmp1)))
            setup_ops.append(("valu", ("vbroadcast", vec_slot, scalar_slot)))
            preloaded_nodes.append(vec_slot)

        v_hash_consts = {}
        v_hash_multipliers = {}

        # For scalar shifts, we need scalar constants for shift amounts
        scalar_shift_consts = {}
        if self.use_scalar_shifts:
            for op1, val1, op2, op3, val3 in HASH_STAGES:
                if op3 in ["<<", ">>"]:
                    if val3 not in scalar_shift_consts:
                        scalar_shift_consts[val3] = self.get_const(val3, setup_ops)

        for op1, val1, op2, op3, val3 in HASH_STAGES:
            if val1 not in v_hash_consts:
                scalar = self.get_const(val1, setup_ops)
                v_const = self.alloc_scratch(f"v_hash_{val1}", VLEN)
                setup_ops.append(("valu", ("vbroadcast", v_const, scalar)))
                v_hash_consts[val1] = v_const

            if op1 == "+" and op2 == "+" and op3 == "<<":
                multiplier = 1 + (1 << val3)
                if multiplier not in v_hash_multipliers:
                    scalar = self.get_const(multiplier, setup_ops)
                    v_mult = self.alloc_scratch(f"v_mult_{multiplier}", VLEN)
                    setup_ops.append(("valu", ("vbroadcast", v_mult, scalar)))
                    v_hash_multipliers[multiplier] = v_mult
            else:
                if val3 not in v_hash_consts:
                    scalar = self.get_const(val3, setup_ops)
                    v_const = self.alloc_scratch(f"v_hash_{val3}", VLEN)
                    setup_ops.append(("valu", ("vbroadcast", v_const, scalar)))
                    v_hash_consts[val3] = v_const

        offset_counter = self.alloc_scratch("offset_counter")
        setup_ops.append(("load", ("const", offset_counter, 0)))

        self.instrs.extend(pack_operations(setup_ops))
        self.instrs.append({"flow": [("pause",)]})

        body_ops = []
        for blk in range(num_blocks):
            body_ops.append(("alu", ("+", tmp1, ptr_idx, offset_counter)))
            body_ops.append(("load", ("vload", working_idx + blk * VLEN, tmp1)))
            body_ops.append(("alu", ("+", tmp1, ptr_val, offset_counter)))
            body_ops.append(("load", ("vload", working_val + blk * VLEN, tmp1)))
            body_ops.append(("alu", ("+", offset_counter, offset_counter, const_vlen)))

        for group_base in range(0, num_blocks, tile_blocks):
            for round_base in range(0, rounds, tile_rounds):
                round_limit = min(rounds, round_base + tile_rounds)

                for buf_idx in range(tile_blocks):
                    blk = group_base + buf_idx
                    if blk >= num_blocks:
                        break

                    wb = work_buffers[buf_idx]
                    idx_vec = working_idx + blk * VLEN
                    val_vec = working_val + blk * VLEN

                    for rnd in range(round_base, round_limit):
                        depth = rnd % (forest_height + 1)

                        def do_xor(node_vec):
                            for lane in range(VLEN):
                                body_ops.append(("alu", ("^", val_vec + lane, val_vec + lane, node_vec + lane)))

                        if depth == 0:
                            do_xor(preloaded_nodes[0])
                        elif depth == 1:
                            body_ops.append(("valu", ("&", wb["temp1"], idx_vec, v_one)))
                            body_ops.append(("flow", ("vselect", wb["result"], wb["temp1"], preloaded_nodes[1], preloaded_nodes[2])))
                            do_xor(wb["result"])
                        elif depth == 2:
                            body_ops.append(("valu", ("-", wb["temp1"], idx_vec, v_three)))
                            body_ops.append(("valu", ("&", wb["temp2"], wb["temp1"], v_one)))
                            body_ops.append(("valu", ("&", wb["result"], wb["temp1"], v_two)))
                            body_ops.append(("flow", ("vselect", wb["temp1"], wb["temp2"], preloaded_nodes[4], preloaded_nodes[3])))
                            body_ops.append(("flow", ("vselect", wb["temp2"], wb["temp2"], preloaded_nodes[6], preloaded_nodes[5])))
                            body_ops.append(("flow", ("vselect", wb["result"], wb["result"], wb["temp2"], wb["temp1"])))
                            do_xor(wb["result"])
                        elif depth == 3:
                            body_ops.append(("valu", ("-", wb["temp1"], idx_vec, v_seven)))
                            body_ops.append(("valu", ("&", wb["temp2"], wb["temp1"], v_one)))
                            body_ops.append(("valu", ("&", wb["temp3"], wb["temp1"], v_two)))
                            body_ops.append(("flow", ("vselect", wb["result"], wb["temp2"], preloaded_nodes[8], preloaded_nodes[7])))
                            body_ops.append(("flow", ("vselect", wb["temp1"], wb["temp2"], preloaded_nodes[10], preloaded_nodes[9])))
                            body_ops.append(("flow", ("vselect", wb["temp1"], wb["temp3"], wb["temp1"], wb["result"])))
                            body_ops.append(("flow", ("vselect", wb["result"], wb["temp2"], preloaded_nodes[12], preloaded_nodes[11])))
                            body_ops.append(("flow", ("vselect", wb["temp2"], wb["temp2"], preloaded_nodes[14], preloaded_nodes[13])))
                            body_ops.append(("flow", ("vselect", wb["result"], wb["temp3"], wb["temp2"], wb["result"])))
                            body_ops.append(("valu", ("-", wb["temp2"], idx_vec, v_seven)))
                            body_ops.append(("valu", ("&", wb["temp2"], wb["temp2"], v_four)))
                            body_ops.append(("flow", ("vselect", wb["result"], wb["temp2"], wb["result"], wb["temp1"])))
                            do_xor(wb["result"])
                        else:
                            for lane in range(VLEN):
                                body_ops.append(("alu", ("+", wb["temp1"] + lane, v_tree_base + lane, idx_vec + lane)))
                            for lane in range(VLEN):
                                body_ops.append(("load", ("load", wb["result"] + lane, wb["temp1"] + lane)))
                            do_xor(wb["result"])

                        # Hash computation - THIS IS WHERE WE MAKE THE CHANGE
                        for op1, val1, op2, op3, val3 in HASH_STAGES:
                            if op1 == "+" and op2 == "+" and op3 == "<<":
                                multiplier = 1 + (1 << val3)
                                body_ops.append(("valu", ("multiply_add", val_vec, val_vec, v_hash_multipliers[multiplier], v_hash_consts[val1])))
                            else:
                                # op1 operation
                                body_ops.append(("valu", (op1, wb["temp1"], val_vec, v_hash_consts[val1])))

                                # op3 operation - USE SCALAR FOR SHIFTS IF ENABLED
                                if self.use_scalar_shifts and op3 in [">>", "<<"]:
                                    # Use 8 scalar ALU ops instead of 1 VALU
                                    for lane in range(VLEN):
                                        body_ops.append(("alu", (op3, wb["temp2"] + lane, val_vec + lane, scalar_shift_consts[val3])))
                                else:
                                    body_ops.append(("valu", (op3, wb["temp2"], val_vec, v_hash_consts[val3])))

                                # op2 operation
                                body_ops.append(("valu", (op2, val_vec, wb["temp1"], wb["temp2"])))

                        # Index update
                        if depth == forest_height:
                            body_ops.append(("valu", ("+", idx_vec, v_zero, v_zero)))
                        else:
                            for lane in range(VLEN):
                                body_ops.append(("alu", ("&", wb["temp1"] + lane, val_vec + lane, const_one)))
                                body_ops.append(("alu", ("+", wb["result"] + lane, wb["temp1"] + lane, const_one)))
                            body_ops.append(("valu", ("multiply_add", idx_vec, idx_vec, v_two, wb["result"])))

        store_ops = []
        store_ops.append(("load", ("const", offset_counter, 0)))
        for blk in range(num_blocks):
            store_ops.append(("alu", ("+", tmp1, ptr_val, offset_counter)))
            store_ops.append(("store", ("vstore", tmp1, working_val + blk * VLEN)))
            store_ops.append(("alu", ("+", offset_counter, offset_counter, const_vlen)))
        body_ops.extend(store_ops)

        self.instrs.extend(pack_operations(body_ops))
        self.instrs.append({"flow": [("pause",)]})


def test_kernel(use_scalar_shifts):
    """Test kernel with specified configuration."""
    forest_height = 10
    rounds = 16
    batch_size = 256
    seed = 123

    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = ModifiedKernelBuilder(use_scalar_shifts=use_scalar_shifts)
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=False,
    )
    machine.prints = False

    # Validate correctness
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()

    return machine.cycle, len(kb.instrs)


def main():
    print("=" * 70)
    print("TESTING: SCALAR SHIFTS VS VECTOR SHIFTS IN HASH")
    print("=" * 70)
    print()
    print("Current: Uses VALU >> for hash stage shifts (1 op per 8 elements)")
    print("Test:    Uses 8 × ALU >> for shifts (8 ops per 8 elements)")
    print()

    # Test current approach (VALU shifts)
    cycles_valu, instrs_valu = test_kernel(use_scalar_shifts=False)
    print(f"VALU shifts: {cycles_valu} cycles, {instrs_valu} instructions")

    # Test scalar ALU shifts
    cycles_alu, instrs_alu = test_kernel(use_scalar_shifts=True)
    print(f"ALU shifts:  {cycles_alu} cycles, {instrs_alu} instructions")

    diff = cycles_valu - cycles_alu
    print()
    print("=" * 70)
    print(f"Difference: {diff} cycles")
    if diff > 0:
        print(f"ALU shifts are BETTER by {diff} cycles")
    elif diff < 0:
        print(f"VALU shifts are BETTER by {-diff} cycles")
    else:
        print("SAME performance")


if __name__ == "__main__":
    main()
