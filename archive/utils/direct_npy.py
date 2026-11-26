"""Direct, tile-oriented access to C-order two-dimensional NumPy files."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np


class DirectNpy2D:
    """Read and write rectangular tiles without mapping a full ``.npy`` file."""

    def __init__(self, path: Path, mode: str = "r+b"):
        self.path = Path(path)
        self.file = self.path.open(mode, buffering=0)
        version = np.lib.format.read_magic(self.file)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                self.file
            )
        elif version in {(2, 0), (3, 0)}:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(
                self.file
            )
        else:
            raise ValueError(f"unsupported .npy version {version}")
        if fortran or len(shape) != 2:
            raise ValueError("DirectNpy2D requires a C-order 2D array")
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = np.dtype(dtype)
        self.data_offset = self.file.tell()

    @classmethod
    def create(
        cls,
        path: Path,
        *,
        shape: tuple[int, int],
        dtype: np.dtype | type,
    ) -> "DirectNpy2D":
        """Create a valid sparse-capable ``.npy`` file and open it."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        dtype = np.dtype(dtype)
        with path.open("w+b", buffering=0) as file:
            header = {
                "descr": np.lib.format.dtype_to_descr(dtype),
                "fortran_order": False,
                "shape": shape,
            }
            np.lib.format.write_array_header_2_0(file, header)
            data_offset = file.tell()
            file.truncate(data_offset + math.prod(shape) * dtype.itemsize)
        return cls(path)

    def close(self) -> None:
        """Close the underlying ordinary file."""
        self.file.close()

    def __enter__(self) -> "DirectNpy2D":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _validate_tile(self, row: int, column: int, shape: tuple[int, int]) -> None:
        height, width = shape
        if row < 0 or column < 0 or row + height > self.shape[0]:
            raise IndexError("tile row range is outside the array")
        if column + width > self.shape[1]:
            raise IndexError("tile column range is outside the array")

    def read_tile(
        self, row: int, column: int, height: int, width: int
    ) -> np.ndarray:
        """Read one tile using row-wise seek/read operations."""
        self._validate_tile(row, column, (height, width))
        result = np.empty((height, width), dtype=self.dtype)
        byte_count = width * self.dtype.itemsize
        for local_row in range(height):
            offset = self.data_offset + (
                (row + local_row) * self.shape[1] + column
            ) * self.dtype.itemsize
            self.file.seek(offset)
            data = self.file.read(byte_count)
            if len(data) != byte_count:
                raise OSError(f"short read from {self.path}")
            result[local_row] = np.frombuffer(
                data, dtype=self.dtype, count=width
            )
        return result

    def write_tile(self, row: int, column: int, value: np.ndarray) -> None:
        """Write one tile using row-wise seek/write operations."""
        value = np.ascontiguousarray(value, dtype=self.dtype)
        height, width = value.shape
        self._validate_tile(row, column, (height, width))
        for local_row in range(height):
            offset = self.data_offset + (
                (row + local_row) * self.shape[1] + column
            ) * self.dtype.itemsize
            self.file.seek(offset)
            data = value[local_row].tobytes(order="C")
            if self.file.write(data) != len(data):
                raise OSError(f"short write to {self.path}")

    def flush(self) -> None:
        """Persist buffered data and metadata to disk."""
        self.file.flush()
        import os

        os.fsync(self.file.fileno())
