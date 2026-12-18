"""ADIOS2 access to static and time-dependent XGC diagnostic files."""

from contextlib import contextmanager
from pathlib import Path
import re

import numpy as np


class BPReader:
    def __init__(self, path, comm=None):
        from adios2 import FileReader
        self.path = str(path)
        self.reader = FileReader(self.path, comm) if comm is not None else FileReader(self.path)
        self.variables = self.reader.available_variables()
        self.step = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.reader.close()

    def shape(self, name):
        if name not in self.variables:
            raise KeyError(f"{self.path}: missing {name}")
        return tuple(int(x) for x in re.findall(r"\d+", self.variables[name].get("Shape", "")))

    def read(self, name, start=None, count=None):
        shape = self.shape(name)
        kwargs = {}
        if start is not None:
            kwargs.update(start=list(start), count=list(count))
        if self.step is not None:
            kwargs["step_selection"] = [self.step, 1]
        result = np.asarray(self.reader.read(name, **kwargs))
        if not shape and result.size == 1:
            return result.item()
        expected = tuple(count) if count is not None else shape
        if expected and result.size == np.prod(expected):
            return result.reshape(expected)
        return result

    def scalar(self, name):
        value = np.asarray(self.read(name))
        if value.size != 1:
            raise ValueError(f"{self.path}: {name} must be a scalar")
        return value.item()


class BPWriter:
    """Keep the original single-step and multi-step output conventions."""

    def __init__(self, path, comm=None):
        from adios2 import Stream
        self.stream = Stream(str(path), "w", comm) if comm is not None else Stream(str(path), "w")
        self.in_step = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def write(self, name, value, shape=None, start=None, count=None, end_step=False):
        if not self.in_step:
            self.stream.begin_step()
            self.in_step = True
        value = np.asarray(value)
        if value.ndim:
            value = np.ascontiguousarray(value)
        if shape is None:
            self.stream.write(name, value)
        else:
            self.stream.write(name, value, list(shape), list(start), list(count))
        if end_step:
            self.stream.end_step()
            self.in_step = False

    def write_attribute(self, name, value):
        if not self.in_step:
            self.stream.begin_step()
            self.in_step = True
        self.stream.write_attribute(name, value)

    def close(self):
        if self.in_step:
            self.stream.end_step()
            self.in_step = False
        self.stream.close()


def open_bp(path, mode="rra", comm=None):
    if mode == "rra":
        return BPReader(path, comm)
    if mode == "w":
        return BPWriter(path, comm)
    raise ValueError(f"Unsupported BP mode: {mode}")


def mpi_io_available():
    import adios2
    available = getattr(adios2, "is_built_with_mpi", False)
    return bool(available() if callable(available) else available)


@contextmanager
def open_step(directory, product, gstep, staged_product=None):
    """Select a diagnostic by XGC global step, including staged BP output."""
    directory = Path(directory)
    numbered = directory / f"xgc.{product}.{gstep:05d}.bp"
    if numbered.exists():
        with BPReader(numbered) as reader:
            if "gstep" in reader.variables and reader.scalar("gstep") != gstep:
                raise ValueError(f"{numbered}: gstep does not match {gstep}")
            yield reader
        return

    staged = directory / f"xgc.{staged_product or product}.bp"
    if not staged.exists():
        raise FileNotFoundError(f"Missing XGC step {gstep}: {numbered} or {staged}")
    with BPReader(staged) as reader:
        if "gstep" not in reader.variables:
            raise KeyError(f"{staged}: gstep is required for selecting diagnostic steps")
        nsteps = int(reader.variables["gstep"]["AvailableStepsCount"])
        steps = np.asarray(reader.reader.read("gstep", step_selection=[0, nsteps])).reshape(-1)
        matches = np.flatnonzero(steps == gstep)
        if len(matches) != 1:
            raise ValueError(f"{staged}: expected one occurrence of gstep {gstep}, found {len(matches)}")
        reader.step = int(matches[0])
        yield reader
