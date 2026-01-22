"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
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
        elif operation[0] == "load_offset":
            _, dst, addr, offset = operation
            reads = [addr + offset]
            writes = [dst + offset]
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


class KernelBuilder:
    def __init__(self):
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
        """
        Fully optimized kernel with all techniques combined.
        """
        TREE_BASE = 7
        IDX_BASE = TREE_BASE + n_nodes
        VAL_BASE = IDX_BASE + batch_size

        num_blocks = batch_size // VLEN

        # Working memory
        working_idx = self.alloc_scratch("working_idx", batch_size)
        working_val = self.alloc_scratch("working_val", batch_size)

        tmp1 = self.alloc_scratch("tmp1")

        # Per-tile work buffers
        work_buffers = []
        for i in range(tile_blocks):
            work_buffers.append({
                "result": self.alloc_scratch(f"wb_result_{i}", VLEN),
                "temp1": self.alloc_scratch(f"wb_temp1_{i}", VLEN),
                "temp2": self.alloc_scratch(f"wb_temp2_{i}", VLEN),
                "temp3": self.alloc_scratch(f"wb_temp3_{i}", VLEN),
            })

        setup_ops = []

        # Constants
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

        # Vector constants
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

        # Preload tree nodes 0-14 (depths 0-3)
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

        # Hash constants with fusion
        v_hash_consts = {}
        v_hash_multipliers = {}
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

        # === LOAD ALL DATA ===
        body_ops = []
        for blk in range(num_blocks):
            body_ops.append(("alu", ("+", tmp1, ptr_idx, offset_counter)))
            body_ops.append(("load", ("vload", working_idx + blk * VLEN, tmp1)))
            body_ops.append(("alu", ("+", tmp1, ptr_val, offset_counter)))
            body_ops.append(("load", ("vload", working_val + blk * VLEN, tmp1)))
            body_ops.append(("alu", ("+", offset_counter, offset_counter, const_vlen)))

        # === TILED PROCESSING ===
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

                        # XOR using scalar ALU (12 slots vs 6 VALU slots)
                        def do_xor(node_vec):
                            for lane in range(VLEN):
                                body_ops.append(("alu", ("^", val_vec + lane, val_vec + lane, node_vec + lane)))

                        # Level-based tree node lookup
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
                            # Deep levels: gather from memory
                            for lane in range(VLEN):
                                body_ops.append(("alu", ("+", wb["temp1"] + lane, v_tree_base + lane, idx_vec + lane)))
                            for lane in range(VLEN):
                                body_ops.append(("load", ("load", wb["result"] + lane, wb["temp1"] + lane)))
                            do_xor(wb["result"])

                        # Hash computation with fusion
                        for op1, val1, op2, op3, val3 in HASH_STAGES:
                            if op1 == "+" and op2 == "+" and op3 == "<<":
                                multiplier = 1 + (1 << val3)
                                body_ops.append(("valu", ("multiply_add", val_vec, val_vec, v_hash_multipliers[multiplier], v_hash_consts[val1])))
                            else:
                                body_ops.append(("valu", (op1, wb["temp1"], val_vec, v_hash_consts[val1])))
                                body_ops.append(("valu", (op3, wb["temp2"], val_vec, v_hash_consts[val3])))
                                body_ops.append(("valu", (op2, val_vec, wb["temp1"], wb["temp2"])))

                        # Index update
                        if depth == forest_height:
                            body_ops.append(("valu", ("+", idx_vec, v_zero, v_zero)))
                        else:
                            for lane in range(VLEN):
                                body_ops.append(("alu", ("&", wb["temp1"] + lane, val_vec + lane, const_one)))
                                body_ops.append(("alu", ("+", wb["result"] + lane, wb["temp1"] + lane, const_one)))
                            body_ops.append(("valu", ("multiply_add", idx_vec, idx_vec, v_two, wb["result"])))

        # === STORE VALUES ===
        store_ops = []
        store_ops.append(("load", ("const", offset_counter, 0)))
        for blk in range(num_blocks):
            store_ops.append(("alu", ("+", tmp1, ptr_val, offset_counter)))
            store_ops.append(("store", ("vstore", tmp1, working_val + blk * VLEN)))
            store_ops.append(("alu", ("+", offset_counter, offset_counter, const_vlen)))
        body_ops.extend(store_ops)

        self.instrs.extend(pack_operations(body_ops))
        self.instrs.append({"flow": [("pause",)]})


BASELINE = 147734


def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
