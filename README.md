# 3dsmc-bundle-adjustment

RGB-D Bundle Adjustment, Group 19. See `Proposal_Grp19.pdf`.

## Build

```bash
sudo apt install cmake build-essential libopencv-dev
cmake -S . -B build && cmake --build build -j
```

## Run

Dataset inspection tool (`tools/`). Writes a color|depth preview and a colored
point cloud to `output/`:

```bash
./build/visualize_dataset Data/rgbd_dataset_freiburg1_desk [frame_index]
```