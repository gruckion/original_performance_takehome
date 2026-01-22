"""
Test different tiling parameters to find if better values exist.

Current: tile_blocks=17, tile_rounds=13 → 1306 cycles

The tiling affects:
1. How many blocks are processed together (affects packing)
2. How many rounds per tile (affects data locality)
3. Total scratch usage (more buffers = more scratch)
"""

import sys
sys.path.insert(0, '/home/user/original_performance_takehome')

from perf_takehome import do_kernel_test, KernelBuilder
from problem import Machine, Tree, Input, build_mem_image, VLEN, N_CORES
import random


def test_tiling_params(tile_blocks, tile_rounds):
    """Test a specific tiling configuration."""
    forest_height = 10
    rounds = 16
    batch_size = 256
    seed = 123

    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    try:
        kb = KernelBuilder()
        kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds,
                       tile_blocks=tile_blocks, tile_rounds=tile_rounds)

        machine = Machine(
            mem,
            kb.instrs,
            kb.debug_info(),
            n_cores=N_CORES,
            trace=False,
        )
        machine.prints = False

        # Run without yield checks for speed
        machine.enable_pause = False
        machine.run()

        return machine.cycle, len(kb.instrs), kb.scratch_ptr
    except Exception as e:
        return None, None, str(e)


def main():
    print("=" * 70)
    print("TILING PARAMETER TEST")
    print("=" * 70)
    print()
    print("Current parameters: tile_blocks=17, tile_rounds=13 → 1306 cycles")
    print()

    # Test the current configuration first
    cycles, instrs, scratch = test_tiling_params(17, 13)
    print(f"Baseline: tile_blocks=17, tile_rounds=13")
    print(f"  Cycles: {cycles}")
    print(f"  Instructions: {instrs}")
    print(f"  Scratch used: {scratch}")
    print()

    # Test variations
    results = []

    # Vary tile_blocks
    print("\n--- Varying tile_blocks (tile_rounds=13 fixed) ---")
    for tb in [8, 10, 12, 14, 15, 16, 17, 18, 20, 24, 32]:
        cycles, instrs, scratch = test_tiling_params(tb, 13)
        if cycles is not None:
            results.append((tb, 13, cycles))
            print(f"  tile_blocks={tb:2d}: {cycles} cycles, {instrs} instrs, scratch={scratch}")
        else:
            print(f"  tile_blocks={tb:2d}: FAILED - {scratch}")

    # Vary tile_rounds
    print("\n--- Varying tile_rounds (tile_blocks=17 fixed) ---")
    for tr in [4, 6, 8, 10, 11, 12, 13, 14, 15, 16]:
        cycles, instrs, scratch = test_tiling_params(17, tr)
        if cycles is not None:
            results.append((17, tr, cycles))
            print(f"  tile_rounds={tr:2d}: {cycles} cycles, {instrs} instrs, scratch={scratch}")
        else:
            print(f"  tile_rounds={tr:2d}: FAILED - {scratch}")

    # Test some promising combinations
    print("\n--- Testing promising combinations ---")
    promising = [
        (16, 16), (18, 16), (20, 16),
        (16, 13), (18, 13), (19, 13),
        (17, 14), (17, 15),
        (15, 16), (14, 16),
        (32, 8), (16, 8),
    ]
    for tb, tr in promising:
        cycles, instrs, scratch = test_tiling_params(tb, tr)
        if cycles is not None:
            results.append((tb, tr, cycles))
            print(f"  ({tb}, {tr}): {cycles} cycles")
        else:
            print(f"  ({tb}, {tr}): FAILED - {scratch}")

    # Find best
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if results:
        results.sort(key=lambda x: x[2])
        print("\nBest configurations:")
        for tb, tr, cycles in results[:10]:
            marker = " <-- CURRENT" if tb == 17 and tr == 13 else ""
            improvement = 1306 - cycles
            print(f"  tile_blocks={tb:2d}, tile_rounds={tr:2d}: {cycles} cycles (diff: {improvement:+d}){marker}")

        best = results[0]
        if best[2] < 1306:
            print(f"\nBEST FOUND: tile_blocks={best[0]}, tile_rounds={best[1]} → {best[2]} cycles")
            print(f"Improvement: {1306 - best[2]} cycles")
        else:
            print(f"\nCurrent configuration (17, 13) is optimal or near-optimal")


if __name__ == "__main__":
    main()
