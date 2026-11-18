"""Copy a COLMAP sparse model, replacing its points with a hybrid edge + voxel downsampled copy of them.

Keeps points on edges/corners and thins out flat areas with a voxel grid. Each point gets a surface variation
score from the covariance of its K nearest neighbours (Open3D estimate_covariances):
    variation = smallest eigenvalue / sum of eigenvalues   (~0 on flat areas, up to 1/3 on edges/corners)
Points at or above the edge threshold are edge points, the rest flat points. Flat points are voxel downsampled
with VOXEL_SIZE, edge points with the finer EDGE_VOXEL_SIZE (or all kept if None). Unlike voxel_downsample.py,
each voxel keeps the original point closest to the voxel mean instead of the mean itself.

Produces (in <OUT>/sparse/0/):
    cameras.bin, images.bin   copied from SRC
    points3D.ply, points3D.bin   the downsampled points

Usage: edit the settings below, then run
    python hybrid_voxel_remover.py
"""
import os
import shutil

import numpy as np
import open3d as o3d

from export_colmap import write_ply, write_points3d_bin
from voxel_downsample import read_points3d_bin, to_polydata

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
SRC = os.path.join(BASE, "data", "chameleon_colmap", "sparse", "0")
OUT = os.path.join(BASE, "data", "chameleon_colmap_hybrid")  # output directory for COLMAP-style dataset
VOXEL_SIZE = 5.0  # voxel size for flat areas, in world units (volume spacing is 1)
EDGE_VOXEL_SIZE = 5.5  # finer voxel size for edge points, None keeps all of them
K = 20  # neighbours used to measure local shape
EDGE_THRESH = 0.02  # variation at or above this = edge point (0..1/3)
EDGE_QUANTILE = None  # e.g. 0.9 to use this quantile of the variation instead of EDGE_THRESH


def to_o3d(xyz):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64)))


def surface_variation(xyz, k):
    pcd = to_o3d(xyz)
    pcd.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(knn=k))
    evals = np.linalg.eigvalsh(np.asarray(pcd.covariances))  # (N, 3), ascending
    return evals[:, 0] / np.clip(evals.sum(axis=1), 1e-12, None)


def voxel_indices(xyz, voxel_size):
    """Indices of one original point per occupied voxel, the one closest to the voxel mean."""
    pcd = to_o3d(xyz)
    lo = pcd.get_min_bound() - voxel_size
    hi = pcd.get_max_bound() + voxel_size
    down, _, traces = pcd.voxel_down_sample_and_trace(voxel_size, lo, hi, False)
    means = np.asarray(down.points)
    keep = np.empty(len(traces), dtype=np.int64)
    for i, members in enumerate(traces):
        members = np.asarray(members)
        keep[i] = members[np.argmin(np.linalg.norm(xyz[members] - means[i], axis=1))]
    return keep


def hybrid_downsample(xyz, rgb, voxel_size, edge_voxel_size, k, edge_thresh, edge_quantile):
    variation = surface_variation(xyz, k)
    thresh = np.quantile(variation, edge_quantile) if edge_quantile is not None else edge_thresh
    edge = np.flatnonzero(variation >= thresh)
    flat = np.flatnonzero(variation < thresh)

    flat_keep = flat[voxel_indices(xyz[flat], voxel_size)] if len(flat) else flat
    edge_keep = edge[voxel_indices(xyz[edge], edge_voxel_size)] if edge_voxel_size and len(edge) else edge
    print(f"  {len(edge)} edge points (variation >= {thresh:.4f}) -> {len(edge_keep)}, "
          f"{len(flat)} flat -> {len(flat_keep)}")

    idx = np.concatenate([edge_keep, flat_keep])
    return xyz[idx], rgb[idx]


def main():
    sparse = os.path.join(OUT, "sparse", "0")
    os.makedirs(sparse, exist_ok=True)

    xyz, rgb = read_points3d_bin(os.path.join(SRC, "points3D.bin"))
    print(f"{len(xyz)} points in {SRC}")
    xyz, rgb = hybrid_downsample(xyz, rgb, VOXEL_SIZE, EDGE_VOXEL_SIZE, K, EDGE_THRESH, EDGE_QUANTILE)
    print(f"  kept {len(xyz)} with voxel size {VOXEL_SIZE} (edges {EDGE_VOXEL_SIZE})")
    print(f"  bounds min {xyz.min(0)}, max {xyz.max(0)}")

    for name in ("cameras.bin", "images.bin"):
        shutil.copy2(os.path.join(SRC, name), os.path.join(sparse, name))
    write_ply(os.path.join(sparse, "points3D.ply"), to_polydata(xyz, rgb))
    write_points3d_bin(os.path.join(sparse, "points3D.bin"), xyz, rgb)

    print(f"Done -> {OUT}")


if __name__ == "__main__":
    main()
