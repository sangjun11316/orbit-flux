"""MPI-safe startup checks and physical constants for XGC diagnostics."""

from pathlib import Path
import numpy as np

from xgc_io import open_bp

EV_TO_J=1.6022e-19
XGC_PROTON_MASS=1.6720e-27


def on_rank_zero(comm, callback):
    """Run a preflight operation once and report the same error to all ranks."""
    if comm.Get_rank()==0:
        try:
            result,error=callback(),None
        except Exception as exc:
            result,error=None,f"{type(exc).__name__}: {exc}"
    else:
        result,error=None,None
    result,error=comm.bcast((result,error),root=0)
    if error is not None:
        raise RuntimeError(error)
    return result


def require_files(directory, names):
    missing=[str(Path(directory)/name) for name in names if not (Path(directory)/name).exists()]
    if missing:
        raise FileNotFoundError("Required XGC files: "+", ".join(missing))


def read_units(directory, mi=None, qi=None, dt=None):
    """Use XGC's own proton mass and charge constants for native output."""
    with open_bp(Path(directory)/"xgc.units.bp") as reader:
        if mi is None: mi=reader.scalar("i_ptl_mass_au")*XGC_PROTON_MASS
        if qi is None: qi=reader.scalar("i_ptl_charge_eu")*EV_TO_J
        if dt is None: dt=reader.scalar("sml_dt")
    if not np.isfinite([mi,qi,dt]).all() or min(mi,qi,dt)<=0:
        raise ValueError("Ion mass, ion charge and XGC time step must be positive and finite")
    return float(mi),float(qi),float(dt)


def gradient_bp_sign(directory, basis):
    """Orient the B-derived frame to match XGC's grad(psi) and CCW tangent."""
    if not np.any(basis == 0):
        return 1.0  # Cylindrical gradients need no basis transformation.
    with open_bp(Path(directory)/"xgc.equil.bp") as reader:
        sign = reader.scalar("bp_sign")
        if sign not in (-1, 1):
            raise ValueError(f"{reader.path}: bp_sign must be -1 or +1 for psi/theta gradients")
    return float(sign)


def select_gpu(comm, mode="auto"):
    """Select a usable GPU consistently across MPI ranks."""
    from mpi4py import MPI
    if mode not in ("auto","cpu","gpu"):
        raise ValueError("gpu_mode must be auto, cpu or gpu")
    if mode=="cpu":
        return False
    local=comm.Split_type(MPI.COMM_TYPE_SHARED)
    local_rank=local.Get_rank()
    local.Free()
    error=None
    try:
        import cupy as cp
        count=cp.cuda.runtime.getDeviceCount()
        if count<=0:
            raise RuntimeError("no visible CUDA devices")
        cp.cuda.Device(local_rank%count).use()
        cp.zeros(1,dtype=cp.float64)  # Test context before the first kernel.
    except Exception as exc:
        error=f"{type(exc).__name__}: {exc}"
    errors=comm.allgather(error)
    if any(item is not None for item in errors):
        first=next(item for item in errors if item is not None)
        if mode=="gpu":
            raise RuntimeError("Unable to initialize CUDA on every MPI rank: "+first)
        if comm.Get_rank()==0:
            print("CUDA unavailable on at least one rank; using CPU: "+first,flush=True)
        return False
    return True
