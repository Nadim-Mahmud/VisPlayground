# VisPlayground

Renders scientific volumes from known camera positions with VTK and exports the images, camera poses and a transfer-function-colored point cloud as a COLMAP-style dataset. It includes notebooks for four volumes: Chameleon, Beechnut, Flame and Miranda.

## Contents

| Path | What it does |
| --- | --- |
| `notebook/<dataset>_data_processor.ipynb` | Reads a raw volume, normalizes it and writes a `.vtk` structured points file to `data/<dataset>/`. |
| `notebook/<dataset>_view_param_generation.ipynb` | Places cameras on a Fibonacci sphere and writes training (`trainviews_*.bin`) and test (`testviews_*.bin`) view files. |
| `vtk/SimpleRayCast.cxx` | C++ ray caster. It renders a `.vtk` volume from every view in a `.bin` file and saves `screenShot/<n>.png`. The transfer function is chosen with the `OTF_*` / `CTF_*` macros. |
| `vtk/utility.hpp`, `vtk/CMakeLists.txt` | Helpers and build file for the renderer. |
| `scripts/export_colmap.py` | Writes `sparse/0/` (`cameras.bin`, `images.bin`, `points3D.bin`, `points3D.ply`) and optionally renders `images/`. Its `TRANSFER_FUNCTIONS` match the C++ macros. |
| `scripts/voxel_downsample.py` | Copies a COLMAP model and replaces its points with a voxel-downsampled copy. |
| `scripts/hybrid_voxel_remover.py` | Like `voxel_downsample.py`, but voxelizes points on edges more finely than points on flat areas. |
| `scripts/ply3dVisualizer.py` | Interactive viewer for a `.ply` point cloud. |
| `docs/vtk-installation.md` | How to build VTK 9 for the C++ renderer. |

Volumes, view files, images and other generated data go in `data/`, which is not tracked.

## Requirements

- VTK 9 for C++ ([installation guide](docs/vtk-installation.md))
- CMake 3.12+, a C++ compiler and a display
- Python 3 with `numpy`, `vtk`, `open3d`, `tqdm`, `matplotlib` and Jupyter

## Usage

1. Run `notebook/<dataset>_data_processor.ipynb` to write the normalized `.vtk` volume.
2. Run `notebook/<dataset>_view_param_generation.ipynb` to write the view files.
3. Export the COLMAP dataset. Set `VOLUME`, `VIEWS`, `TF` and `OUT` at the top of the script, then run it:

   ```bash
   cd scripts
   python export_colmap.py
   ```

4. Optionally, thin out the point cloud with `voxel_downsample.py` or `hybrid_voxel_remover.py` (set `SRC` and `OUT` first). Use `ply3dVisualizer.py` to view the result:

   ```bash
   python ply3dVisualizer.py ../data/<dataset>/<out>/sparse/0/points3D.ply
   ```

### C++ renderer

Run it from `vtk/`, because images go to `screenShot/` there. Each run overwrites the previous images.

```bash
cd vtk
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVTK_DIR=$HOME/vtk/build/lib/cmake/vtk-9.6
cmake --build build
mkdir -p screenShot
./build/SimpleRayCast ../data/chameleon_256x256x256_normalized_space-1.vtk \
    ../data/trainviews_1_120_1_1.bin
```
