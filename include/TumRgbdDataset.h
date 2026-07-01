#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace rgbd {

// One RGB frame paired with its closest depth frame
struct Frame {
    double rgb_timestamp = 0.0;
    double depth_timestamp = 0.0;
    std::string rgb_path;    // e.g. "rgb/1305031452.791720.png"
    std::string depth_path;  // e.g. "depth/1305031453.374112.png"
};

// Pinhole intrinsics, color camera
struct CameraIntrinsics {
    double fx, fy, cx, cy;
};

// Loads a TUM RGB-D sequence and matches color to depth by nearest timestamp
class TumRgbdDataset {
public:
    explicit TumRgbdDataset(const std::string& sequence_dir,
                            double max_time_diff = 0.02);

    size_t size() const { return frames_.size(); }
    bool empty() const { return frames_.empty(); }

    const Frame& frameAt(size_t i) const { return frames_.at(i); }
    const std::vector<Frame>& frames() const { return frames_; }

    cv::Mat color(size_t i) const;     // BGR, CV_8UC3
    cv::Mat depthRaw(size_t i) const;  // raw sensor units, CV_16UC1
    cv::Mat depthMeters(size_t i) const;  // meters, CV_32FC1 (0 = no reading)

    const CameraIntrinsics& intrinsics() const { return intrinsics_; }
    const std::string& sequenceDir() const { return sequence_dir_; }

    // Back-project frame i to a colored PLY
    void savePointCloudPLY(size_t i, const std::string& out_path) const;

    // TUM intrinsics picked from the sequence name (freiburg1/2/3), ROS default(525) otherwise
    static CameraIntrinsics intrinsicsForSequence(const std::string& dir);

    // TUM depth is uint16 scaled by 5000 (depth_m = pixel / 5000).
    static constexpr double kDepthScale = 5000.0;

private:
    struct Stamped {
        double timestamp;
        std::string path;
    };

    static std::vector<Stamped> parseIndexFile(const std::string& path);

    std::string sequence_dir_;
    CameraIntrinsics intrinsics_;
    std::vector<Frame> frames_;
};

}  // namespace rgbd
