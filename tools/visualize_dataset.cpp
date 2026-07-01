#include "TumRgbdDataset.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <filesystem>
#include <iostream>

// Make a depth map viewable: stretch valid depth over its range, colormap it, keep holes (0) black
static cv::Mat colorizeDepth(const cv::Mat& depth_m) {
    cv::Mat mask = depth_m > 0.0f;
    double dmin = 0.0, dmax = 0.0;
    cv::minMaxLoc(depth_m, &dmin, &dmax, nullptr, nullptr, mask);
    if (dmax <= dmin) dmax = dmin + 1.0;

    cv::Mat norm8u;
    depth_m.convertTo(norm8u, CV_8UC1, 255.0 / (dmax - dmin),
                      -255.0 * dmin / (dmax - dmin));

    cv::Mat colored;
    cv::applyColorMap(norm8u, colored, cv::COLORMAP_JET);
    colored.setTo(cv::Scalar(0, 0, 0), ~mask);
    return colored;
}

// Color | depth side by side with an info overlay, to check they line up.
static cv::Mat makePreview(const rgbd::TumRgbdDataset& dataset, size_t idx) {
    const rgbd::Frame& f = dataset.frameAt(idx);
    cv::Mat canvas;
    cv::hconcat(dataset.color(idx), colorizeDepth(dataset.depthMeters(idx)),
                canvas);

    char overlay[256];
    std::snprintf(overlay, sizeof(overlay),
                  "frame %zu/%zu  t_rgb=%.4f  dt=%.3fms", idx,
                  dataset.size() - 1, f.rgb_timestamp,
                  (f.rgb_timestamp - f.depth_timestamp) * 1000.0);
    cv::putText(canvas, overlay, {10, 25}, cv::FONT_HERSHEY_SIMPLEX, 0.7,
                {0, 255, 0}, 2);
    return canvas;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <tum_sequence_dir> [frame_index]\n"
                  << "Example: " << argv[0]
                  << " Data/rgbd_dataset_freiburg1_desk 0\n";
        return 1;
    }

    const std::string sequence_dir = argv[1];
    rgbd::TumRgbdDataset dataset(sequence_dir);
    if (dataset.empty()) {
        std::cerr << "No associated RGB-D frames found in " << sequence_dir
                  << "\n";
        return 1;
    }

    const size_t idx =
        std::min<size_t>((argc >= 3) ? std::stoul(argv[2]) : 0,
                         dataset.size() - 1);

    const rgbd::CameraIntrinsics& K = dataset.intrinsics();
    std::cout << "Loaded " << dataset.size() << " frames from " << sequence_dir
              << "\nIntrinsics: fx=" << K.fx << " fy=" << K.fy << " cx=" << K.cx
              << " cy=" << K.cy << "\n";

    const std::filesystem::path out_dir = "output";
    std::filesystem::create_directories(out_dir);
    const auto png = out_dir / ("preview_" + std::to_string(idx) + ".png");
    const auto ply = out_dir / ("frame_" + std::to_string(idx) + ".ply");

    cv::imwrite(png.string(), makePreview(dataset, idx));
    dataset.savePointCloudPLY(idx, ply.string());
    std::cout << "Wrote " << png << " and " << ply << "\n";
    return 0;
}
