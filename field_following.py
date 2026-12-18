"""Read XGC's fixed-width field-line interpolation operators."""

from pathlib import Path

import numpy as np

from xgc_io import open_bp


def projection_arrays(nelement, eindex, value, dl_par, nnode):
    """Convert one direction to three one-based destination nodes per row.

    Padding is a valid source node with zero weight. Empty rows have zero
    in the first slot and are skipped by the numerical kernels.
    """
    count = np.asarray(nelement, dtype=int).reshape(-1)
    index = np.asarray(eindex)
    value = np.asarray(value, dtype=float)
    distance = np.asarray(dl_par, dtype=float).reshape(-1)
    if index.ndim != 2 or index.shape != value.shape or index.shape[0] != nnode:
        raise ValueError("Invalid field-following matrix shape")
    if count.shape != (nnode,) or distance.shape != (nnode,):
        raise ValueError("Invalid field-following row count or distance")
    if np.any(count<0) or np.any(count>min(3,index.shape[1])):
        raise ValueError("Field-following rows must have zero to three entries")
    active = np.arange(index.shape[1])[None,:]<count[:,None]
    if np.any(index[active]<1) or np.any(index[active]>nnode):
        raise ValueError("Invalid one-based field-following node index")
    if not np.isfinite(value[active]).all():
        raise ValueError("Nonfinite field-following weights")
    if not np.isfinite(distance[count>0]).all() or np.any(distance[count>0]<=0):
        raise ValueError("Nonpositive or nonfinite field-following distance")
    nodes = np.broadcast_to(np.arange(1,nnode+1)[:,None],(nnode,3)).copy().astype(np.int32)
    weights = np.zeros((nnode,3),dtype=float)
    for slot in range(min(3,index.shape[1])):
        valid = active[:,slot]
        nodes[valid,slot] = index[valid,slot]
        weights[valid,slot] = value[valid,slot]
    nodes[count==0,:] = 0
    return nodes.T, weights.T, distance


def read_projection(directory, mesh, stem, nd, nnode):
    paths = [Path(directory)/f"xgc.ff_{stem}_{direction}.bp" for direction in ("rev","fwd")]
    if all(path.exists() for path in paths):
        directions = []
        for path in paths:
            with open_bp(path) as reader:
                if reader.scalar("nrows")!=nnode or reader.scalar("ncols")!=nnode:
                    raise ValueError(f"{path}: projection mesh size does not match xgc.mesh.bp")
                directions.append(projection_arrays(reader.read("nelement"),reader.read("eindex"),
                                  reader.read("value"),reader.read("dl_par"),nnode))
        return tuple(np.ascontiguousarray(np.stack(pair,axis=-1)) for pair in zip(*directions))
    if any(path.exists() for path in paths):
        raise FileNotFoundError(f"Incomplete field-following pair: {paths}")

    # Accept legacy mesh files that already contain triangle projections.
    triangle_name=f"ff_{stem}_tr"
    weight_name=f"ff_{stem}_p"
    distance_name="one_per_dx" if stem=="1dp" else "half_per_dx"
    if not all(name in mesh.variables for name in (triangle_name,weight_name,distance_name)):
        raise FileNotFoundError(f"Missing native XGC field-following files: {paths}")
    triangles=np.asarray(mesh.read(triangle_name)).T
    weights=np.asarray(mesh.read(weight_name),dtype=float).T.copy()
    distance=np.asarray(mesh.read(distance_name),dtype=float).T
    valid=(triangles>0)&(triangles<=nd.shape[1])
    nodes=nd[:,np.where(valid,triangles-1,0)].copy()
    nodes[:,~valid]=0
    weights[:,~valid]=0
    return (np.ascontiguousarray(nodes,dtype=np.int32),
            np.ascontiguousarray(weights),np.ascontiguousarray(distance))
