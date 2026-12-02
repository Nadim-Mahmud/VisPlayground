"""Copy a COLMAP sparse model, replacing its points with a voxel downsampled copy of them.

Same result as Open3D voxel_down_sample: one point per occupied VOXEL_SIZE voxel, at the mean position and
color of the points in it. The input is streamed in CHUNK_SIZE pieces, so it can be larger than memory.

Produces (in <OUT>/sparse/0/):
    cameras.bin, images.bin   copied from SRC
    points3D.ply, points3D.bin   the downsampled points

Usage: edit the settings below, then run
    python voxel_downsample.py
"""
import os
import shutil
import struct

import numpy as np
import vtk
from tqdm import tqdm
from vtk.util import numpy_support

from export_colmap import write_ply, write_points3d_bin

#  -----------------------------   change these settings   -----------------------------
dataset = "miranda"  # key of TRANSFER_FUNCTIONS

WIDTH = 512
HEIGHT = 512
# ------------------------------   end of settings   -----------------------------

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
SRC = os.path.join(BASE, "data", f"{dataset}/{dataset}_{WIDTH}x{HEIGHT}", "sparse_original", "0")
OUT = os.path.join(BASE, "data", f"{dataset}/{dataset}_{WIDTH}x{HEIGHT}", "sparse", "0")  # output directory for COLMAP-style dataset


VOXEL_SIZE = 5.0  # in world units (volume spacing is 1)
CHUNK_SIZE = 10_000_000  # points read at a time; lower it if memory is still tight (~2-3 GB peak per 10M points)


RECORD = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("track", "<u8")])


def iter_points3d_bin(path, chunk_size=CHUNK_SIZE):
    """Yield (xyz, rgb) chunks of a points3D.bin without 2D observations (as export_colmap writes it)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        read = 0
        while read < n:
            points = np.fromfile(f, dtype=RECORD, count=min(chunk_size, n - read))
            assert len(points), f"{path} truncated after {read} of {n} points"
            assert not points["track"].any(), "only points without tracks supported"
            read += len(points)
            yield points["xyz"], points["rgb"]


def reduce_by_key(keys, sums, counts):
    """Merge rows with equal keys, adding their sums and counts."""
    uniq, inv = np.unique(keys, return_inverse=True)
    merged = np.stack([np.bincount(inv, weights=col, minlength=len(uniq)) for col in sums.T], axis=1)
    return uniq, merged, np.bincount(inv, weights=counts, minlength=len(uniq))


def voxel_downsample(path, voxel_size):
    """Streaming equivalent of Open3D voxel_down_sample: mean position and color per occupied voxel.

    Reads the file twice (bounds, then accumulation) and never holds more than one chunk of input points.
    """
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]

    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    with tqdm(total=n, desc="bounds", unit="pt", unit_scale=True) as bar:
        for xyz, _ in iter_points3d_bin(path):
            lo, hi = np.minimum(lo, xyz.min(0)), np.maximum(hi, xyz.max(0))
            bar.update(len(xyz))
    print(f"{n} points, bounds min {lo}, max {hi}")

    origin = lo - voxel_size * 0.5  # same grid as Open3D
    dims = np.floor((hi - origin) / voxel_size).astype(np.int64) + 1
    assert np.prod(dims.astype(float)) < 2**63, "voxel grid too large for int64 keys"

    parts, pending, limit = [], 0, 4 * CHUNK_SIZE
    bar = tqdm(total=n, desc="voxelize", unit="pt", unit_scale=True)
    for xyz, rgb in iter_points3d_bin(path):
        ijk = np.floor((xyz - origin) / voxel_size).astype(np.int64)
        keys = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        parts.append(reduce_by_key(keys, np.hstack([xyz, rgb]), np.ones(len(keys))))
        pending += len(parts[-1][0])
        if pending > limit:  # merge partial results to bound memory
            parts = [reduce_by_key(*(np.concatenate(a) for a in zip(*parts)))]
            pending = len(parts[0][0])
            limit = max(limit, 2 * pending)  # don't re-merge every chunk when there are many voxels
        bar.update(len(xyz))
        bar.set_postfix(voxels=pending)
    bar.close()

    _, sums, counts = reduce_by_key(*(np.concatenate(a) for a in zip(*parts)))
    mean = sums / counts[:, None]
    return mean[:, :3], np.round(mean[:, 3:]).astype(np.uint8)


def to_polydata(xyz, rgb):
    points = vtk.vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(xyz.astype(np.float32), deep=True))
    colors = numpy_support.numpy_to_vtk(rgb, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    colors.SetName("RGB")
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.GetPointData().SetScalars(colors)
    return poly


def main():
    sparse = OUT
    os.makedirs(sparse, exist_ok=True)

    print(f"Reading {SRC}")
    xyz, rgb = voxel_downsample(os.path.join(SRC, "points3D.bin"), VOXEL_SIZE)
    print(f"  kept {len(xyz)} with voxel size {VOXEL_SIZE}")
    print(f"  bounds min {xyz.min(0)}, max {xyz.max(0)}")

    for name in ("cameras.bin", "images.bin"):
        shutil.copy2(os.path.join(SRC, name), os.path.join(sparse, name))
    write_ply(os.path.join(sparse, "points3D.ply"), to_polydata(xyz, rgb))
    write_points3d_bin(os.path.join(sparse, "points3D.bin"), xyz, rgb)

    print(f"Done -> {OUT}")


if __name__ == "__main__":
    main()
