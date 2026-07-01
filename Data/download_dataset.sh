#!/bin/bash

DATASETS=(
    "freiburg1/rgbd_dataset_freiburg1_desk"
    "freiburg2/rgbd_dataset_freiburg2_xyz"
    "freiburg1/rgbd_dataset_freiburg1_room"
)

for DATASET in "${DATASETS[@]}"; do
    NAME=$(basename "$DATASET")

    # Download and extract
    wget -q --show-progress "https://cvg.cit.tum.de/rgbd/dataset/${DATASET}.tgz"
    tar -xzf "${NAME}.tgz"

    # Cleanup
    rm "${NAME}.tgz"
done

echo "Done..."
