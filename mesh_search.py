"""Build the triangle lookup table used by the CPU and CUDA kernels."""

import numpy as np


def build_guess_table(rz, nd, max_bins=500):
    """Return one-based candidate lists for the existing R/Z search kernels.

    Every triangle is inserted into every bin touched by its bounding box.
    The kernels still determine actual containment using XGC's mapping.
    """
    rz = np.asarray(rz, dtype=float)
    nd = np.asarray(nd)
    if rz.ndim != 2 or rz.shape[1] != 2 or not np.isfinite(rz).all():
        raise ValueError("rz must contain finite (R, Z) coordinates")
    if nd.ndim != 2 or nd.shape[1] != 3 or len(nd) == 0:
        raise ValueError("nd_connect_list must have shape (ntriangle, 3)")
    if nd.min() < 0 or nd.max() >= len(rz):
        raise ValueError("nd_connect_list contains invalid zero-based indices")

    bounds = rz.min(axis=0)
    span = rz.max(axis=0) - bounds
    if np.any(span <= 0):
        raise ValueError("Mesh must have nonzero R and Z extent")
    nbins = min(max_bins, max(1, int(np.ceil(np.sqrt(len(nd))))))
    inv_d = nbins / span
    triangles = rz[nd]
    low = np.clip(np.floor((triangles.min(axis=1)-bounds)*inv_d), 0, nbins-1).astype(int)
    high = np.clip(np.floor((triangles.max(axis=1)-bounds)*inv_d), 0, nbins-1).astype(int)
    # Include neighbouring bins for points on bin boundaries within the
    # barycentric search tolerance.
    low = np.maximum(low-1, 0)
    high = np.minimum(high+1, nbins-1)
    widths = high-low+1
    entries = widths[:, 0]*widths[:, 1]
    offsets = np.cumsum(entries, dtype=np.int64)-entries
    if entries.sum(dtype=np.int64) >= np.iinfo(np.int32).max or len(nd) >= np.iinfo(np.int32).max:
        raise ValueError("Triangle search table exceeds the CUDA int32 index range")
    tri = np.repeat(np.arange(len(nd)), entries)
    local = np.arange(len(tri))-offsets[tri]
    ir = low[tri, 0]+local//widths[tri, 1]
    iz = low[tri, 1]+local%widths[tri, 1]
    bins = ir*nbins+iz
    order = np.argsort(bins, kind="stable")
    counts = np.bincount(bins, minlength=nbins**2)
    starts = np.cumsum(counts, dtype=np.int64)-counts+1
    return (bounds, inv_d, starts.reshape(nbins, nbins).astype(np.int32),
            counts.reshape(nbins, nbins).astype(np.int32),
            (tri[order]+1).astype(np.int32))


def read_mesh_search(reader):
    """Read native geometry and construct arrays in legacy kernel layout."""
    rz = np.asarray(reader.read("rz"), dtype=float)
    nd = np.asarray(reader.read("nd_connect_list"), dtype=np.int64)
    mapping = np.asarray(reader.read("mapping"), dtype=float)
    if mapping.shape != (len(nd), 3, 2) or not np.isfinite(mapping).all():
        raise ValueError(f"Unexpected XGC mapping shape: {mapping.shape}")
    table = build_guess_table(rz, nd)
    return (*table, np.ascontiguousarray(mapping.T),
            np.ascontiguousarray(nd.T+1, dtype=np.int32))


def read_bfield(reader,nnode):
    """Return the three cylindrical field components on the native mesh."""
    field=np.asarray(reader.read("bfield"),dtype=float)
    if field.shape!=(3,nnode) and field.shape==(nnode,3):
        field=field.T  # Older node-major files.
    if field.shape!=(3,nnode) or not np.isfinite(field).all():
        raise ValueError(f"Invalid magnetic field shape or values: {field.shape}")
    return field


def read_gradient(reader,component,nnode):
    """Normalize native one-based sparse gradients to the kernel layout."""
    counts=np.asarray(reader.read("nelement_"+component),dtype=np.int32).reshape(-1)
    indices=np.asarray(reader.read("eindex_"+component),dtype=np.int32)
    values=np.asarray(reader.read("value_"+component),dtype=float)
    if counts.shape!=(nnode,) or indices.ndim!=2 or indices.shape!=values.shape or indices.shape[0]!=nnode:
        raise ValueError(f"Invalid gradient matrix dimensions for {component}")
    if np.any(counts<0) or np.any(counts>indices.shape[1]):
        raise ValueError(f"Invalid gradient row counts for {component}")
    active=np.arange(indices.shape[1])[None,:]<counts[:,None]
    if np.any(indices[active]<1) or np.any(indices[active]>nnode) or not np.isfinite(values[active]).all():
        raise ValueError(f"Invalid one-based gradient entries for {component}")
    return counts,np.ascontiguousarray(indices.T),np.ascontiguousarray(values.T)
