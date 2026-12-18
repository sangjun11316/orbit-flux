"""Report mesh coverage independently of integration quality and physical loss."""
import numpy as np

FIRST, LAST, INTERIOR, SHORT = 1, 2, 4, 8


def location_stats(steps, triangles, weights):
    """Classify real samples only. Padding and one-point orbits are not paths."""
    active = steps >= 2
    index = np.arange(triangles.shape[1])
    used = active[:, None] & (index < steps[:, None])
    outside = used & (triangles <= 0)
    invalid = used & ~outside & ~np.isfinite(weights).all(axis=2)
    missing = outside | invalid
    interior = missing & (index > 0) & (index < steps[:, None]-1)
    flags = np.zeros(len(steps), dtype=np.int32)
    flags[~active] = SHORT
    flags[missing[:, 0]] |= FIRST
    flags[missing[np.arange(len(steps)), np.maximum(steps-1, 0)]] |= LAST
    flags[interior.any(axis=1)] |= INTERIOR
    counts = dict(empty=np.count_nonzero(steps == 0), single=np.count_nonzero(steps == 1),
                  outside=outside.sum(), invalid=invalid.sum(), interior=interior.sum(),
                  samples=used.sum(), entirely_missing=np.count_nonzero(active & ~(used & ~missing).any(axis=1)))
    return flags, counts


def report_locations(comm, steps, triangles, weights, bad_count):
    """Gather one copy of each orbit, in partition order, before any plane split is freed."""
    chunks = comm.gather(location_stats(steps, triangles, weights), root=0)
    if comm.Get_rank() != 0:
        return None
    flags = np.concatenate([f for f, counts in chunks])
    total = {k: sum(c[k] for f, c in chunks) for k in chunks[0][1]}
    active = np.count_nonzero(flags != SHORT)
    idle = sum(c["samples"] == 0 for _, c in chunks)
    uncovered = sum(0 < c["samples"] == c["outside"] + c["invalid"] for _, c in chunks)
    endpoints = flags & (FIRST | LAST)
    both = np.count_nonzero(endpoints == (FIRST | LAST))
    first = np.count_nonzero(endpoints == FIRST)
    last = np.count_nonzero(endpoints == LAST)
    usable = total["samples"] - total["outside"] - total["invalid"]
    bad = "unknown" if bad_count is None else str(bad_count)
    print(f"Orbit locations: {active}/{len(flags)} active, {total['empty']} empty, "
          f"{total['single']} single-point. Integration flags: {bad} bad.", flush=True)
    print(f"  Orbit ranks: {idle}/{len(chunks)} idle, {uncovered} active with no usable locations.",
          flush=True)
    print(f"  Endpoints: {active-first-last-both}/{active} complete, "
          f"{first} missing start only, {last} missing end only, {both} missing both.", flush=True)
    print(f"  Interior: {total['interior']}/{total['samples']-2*active} missing points on "
          f"{np.count_nonzero(flags & INTERIOR)} orbits.", flush=True)
    print(f"  All locations: {usable}/{total['samples']} usable, {total['outside']} without a triangle, "
          f"{total['invalid']} nonfinite weights. Paths: {np.count_nonzero(flags == 0)} complete, "
          f"{total['entirely_missing']} entirely missing.", flush=True)
    if not usable:
        print("WARNING: No usable locations on any active orbit. Do not interpret these fluxes.", flush=True)
    elif first or last or both:
        print("WARNING: Missing endpoints can give one-sided or zero df0. Check location_flags.", flush=True)
    if usable < total["samples"]:
        print("WARNING: Incomplete paths retained in flux output. No automatic exclusion.", flush=True)
    return flags
