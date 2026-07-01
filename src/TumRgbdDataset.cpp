#include "TumRgbdDataset.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace rgbd {

std::vector<TumRgbdDataset::Stamped> TumRgbdDataset::parseIndexFile(
    const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open TUM index file: " + path);
    }

    std::vector<Stamped> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        Stamped s;
        if (ss >> s.timestamp >> s.path) {
            out.push_back(std::move(s));
        }
    }
    // Usually already sorted, but make sure.
    std::sort(out.begin(), out.end(),
              [](const Stamped& a, const Stamped& b) {
                  return a.timestamp < b.timestamp;
              });
    return out;
}

CameraIntrinsics TumRgbdDataset::intrinsicsForSequence(const std::string& dir) {
    // From the TUM RGB-D calibration page.
    if (dir.find("freiburg1") != std::string::npos)
        return {517.3, 516.5, 318.6, 255.3};
    if (dir.find("freiburg2") != std::string::npos)
        return {520.9, 521.0, 325.1, 249.7};
    if (dir.find("freiburg3") != std::string::npos)
        return {535.4, 539.2, 320.1, 247.6};
    return {525.0, 525.0, 319.5, 239.5};  // ROS default
}

TumRgbdDataset::TumRgbdDataset(const std::string& sequence_dir,
                               double max_time_diff)
    : sequence_dir_(sequence_dir) {
    if (!sequence_dir_.empty() && sequence_dir_.back() == '/') {
        sequence_dir_.pop_back();
    }
    intrinsics_ = intrinsicsForSequence(sequence_dir_);

    const std::vector<Stamped> rgb = parseIndexFile(sequence_dir_ + "/rgb.txt");
    const std::vector<Stamped> depth =
        parseIndexFile(sequence_dir_ + "/depth.txt");

    // Both lists are time-sorted, so for each color frame just walk the depth
    // pointer forward to the nearest stamp and keep it if it's close enough.
    size_t d = 0;
    for (const Stamped& r : rgb) {
        while (d + 1 < depth.size() &&
               std::abs(depth[d + 1].timestamp - r.timestamp) <
                   std::abs(depth[d].timestamp - r.timestamp)) {
            ++d;
        }
        if (depth.empty()) break;
        if (std::abs(depth[d].timestamp - r.timestamp) <= max_time_diff) {
            Frame f;
            f.rgb_timestamp = r.timestamp;
            f.depth_timestamp = depth[d].timestamp;
            f.rgb_path = r.path;
            f.depth_path = depth[d].path;
            frames_.push_back(std::move(f));
        }
    }
}

cv::Mat TumRgbdDataset::color(size_t i) const {
    const std::string path = sequence_dir_ + "/" + frameAt(i).rgb_path;
    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    if (img.empty()) {
        throw std::runtime_error("Failed to load color image: " + path);
    }
    return img;
}

cv::Mat TumRgbdDataset::depthRaw(size_t i) const {
    const std::string path = sequence_dir_ + "/" + frameAt(i).depth_path;
    cv::Mat img = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (img.empty()) {
        throw std::runtime_error("Failed to load depth image: " + path);
    }
    return img;
}

cv::Mat TumRgbdDataset::depthMeters(size_t i) const {
    cv::Mat raw = depthRaw(i);
    cv::Mat meters;
    raw.convertTo(meters, CV_32FC1, 1.0 / kDepthScale);
    return meters;
}

void TumRgbdDataset::savePointCloudPLY(size_t i,
                                       const std::string& out_path) const {
    const cv::Mat color = this->color(i);
    const cv::Mat depth = depthMeters(i);
    const CameraIntrinsics& K = intrinsics_;

    // Collect points first so we know the count for the PLY header.
    struct Point {
        float x, y, z;
        unsigned char r, g, b;
    };
    std::vector<Point> points;
    points.reserve(static_cast<size_t>(depth.rows) * depth.cols);

    for (int v = 0; v < depth.rows; ++v) {
        for (int u = 0; u < depth.cols; ++u) {
            const float z = depth.at<float>(v, u);
            if (z <= 0.0f) continue;  // no depth reading here
            const cv::Vec3b bgr = color.at<cv::Vec3b>(v, u);
            points.push_back({static_cast<float>((u - K.cx) * z / K.fx),
                              static_cast<float>((v - K.cy) * z / K.fy), z,
                              bgr[2], bgr[1], bgr[0]});
        }
    }

    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("Cannot write PLY: " + out_path);
    out << "ply\nformat ascii 1.0\n"
        << "element vertex " << points.size() << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        << "end_header\n";
    for (const Point& p : points) {
        out << p.x << ' ' << p.y << ' ' << p.z << ' ' << int(p.r) << ' '
            << int(p.g) << ' ' << int(p.b) << '\n';
    }
}

}  // namespace rgbd
