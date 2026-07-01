#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include "TumRgbdDataset.h"
#include "BundleAdjustment.h"
#include <iostream>
#include <fstream>

struct Observation {
    int frame_idx;
    int point_idx;
    float x, y;
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <dataset_dir> [num_frames=30]\n";
        return 1;
    }

    std::string dataset_dir = argv[1];
    int num_frames = (argc > 2) ? std::stoi(argv[2]) : 30;

    rgbd::TumRgbdDataset dataset(dataset_dir);
    std::cout << "Loaded " << dataset.size() << " frames\n";
    num_frames = std::min(num_frames, (int)dataset.size());

    auto intr = dataset.intrinsics();
    cv::Mat K = (cv::Mat_<double>(3,3) <<
        intr.fx, 0, intr.cx,
        0, intr.fy, intr.cy,
        0, 0, 1);

    auto sift = cv::SIFT::create();

    std::vector<std::array<double,6>> all_poses(num_frames, {0,0,0,0,0,0});
    std::vector<std::array<double,3>> all_points3d;
    std::vector<cv::Vec3b> all_colors;
    std::vector<Observation> observations;

    // ── Load frame 0 ──────────────────────────────
    cv::Mat prev_img   = dataset.color(0);
    cv::Mat prev_depth = dataset.depthMeters(0);
    cv::Mat prev_gray;
    cv::cvtColor(prev_img, prev_gray, cv::COLOR_BGR2GRAY);
    std::vector<cv::KeyPoint> prev_kp;
    cv::Mat prev_desc;
    sift->detectAndCompute(prev_gray, cv::noArray(), prev_kp, prev_desc);

    // prev_pt_indices[i] = map point index for prev_kp[i], -1 if none
    std::vector<int> prev_pt_indices(prev_kp.size(), -1);

    // R_curr, t_curr: transform world → current camera
    // frame 0 is world origin, so R=I, t=0
    cv::Mat R_curr = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat t_curr = cv::Mat::zeros(3, 1, CV_64F);

    // ── Initialize Frame 0 map points ─────────────
    // Frame 0 = world origin, 相机坐标 = 世界坐标
    // 类似 Exercise 4 Procrustes: 先建立source点集，再做后续变换
    for (size_t i = 0; i < prev_kp.size(); i++) {
        cv::Point2f p = prev_kp[i].pt;
        float d = prev_depth.at<float>((int)p.y, (int)p.x);
        if (d <= 0.0f || d > 5.0f) continue;  // 过滤无效/过远深度

        double X = (p.x - intr.cx) * d / intr.fx;
        double Y = (p.y - intr.cy) * d / intr.fy;
        double Z = d;

        int pt_idx = (int)all_points3d.size();
        all_points3d.push_back({X, Y, Z});
        all_colors.push_back(prev_img.at<cv::Vec3b>((int)p.y, (int)p.x));
        observations.push_back({0, pt_idx, p.x, p.y});  // Frame 0的observation
        prev_pt_indices[i] = pt_idx;
    }
    std::cout << "Frame 0 initialized: " << all_points3d.size() << " map points\n";

    for (int fi = 1; fi < num_frames; fi++) {
        std::cout << "\n--- Frame " << fi << " ---\n";

        cv::Mat curr_img   = dataset.color(fi);
        cv::Mat curr_depth = dataset.depthMeters(fi);
        cv::Mat curr_gray;
        cv::cvtColor(curr_img, curr_gray, cv::COLOR_BGR2GRAY);
        std::vector<cv::KeyPoint> curr_kp;
        cv::Mat curr_desc;
        sift->detectAndCompute(curr_gray, cv::noArray(), curr_kp, curr_desc);

        // ── Match prev → curr ──────────────────────
        cv::FlannBasedMatcher matcher;
        std::vector<std::vector<cv::DMatch>> knn_matches;
        matcher.knnMatch(prev_desc, curr_desc, knn_matches, 2);

        std::vector<cv::DMatch> good_matches;
        for (auto& m : knn_matches)
            if (m[0].distance < 0.7f * m[1].distance)
                good_matches.push_back(m[0]);

        std::vector<cv::Point2f> pts1, pts2;
        for (auto& m : good_matches) {
            pts1.push_back(prev_kp[m.queryIdx].pt);
            pts2.push_back(curr_kp[m.trainIdx].pt);
        }

        // RANSAC mask via Essential Matrix
        std::vector<uchar> mask;
        cv::Mat E = cv::findEssentialMat(pts1, pts2, K, cv::RANSAC, 0.999, 1.0, mask);

        // ── Build 3D points and observations ───────
        std::vector<int> curr_pt_indices(curr_kp.size(), -1);

        // For PnP: world-space 3D ↔ curr 2D
        std::vector<cv::Point3f> obj_pts;
        std::vector<cv::Point2f> img_pts;

        for (size_t i = 0; i < mask.size(); i++) {
            if (!mask[i]) continue;
            int prev_idx = good_matches[i].queryIdx;
            int curr_idx = good_matches[i].trainIdx;
            cv::Point2f p1 = pts1[i];

            float d = prev_depth.at<float>((int)p1.y, (int)p1.x);
            if (d <= 0.0f) continue;

            // 3D in prev camera space
            double X_cam = (p1.x - intr.cx) * d / intr.fx;
            double Y_cam = (p1.y - intr.cy) * d / intr.fy;
            double Z_cam = d;

            int pt_idx;
            if (prev_pt_indices[prev_idx] >= 0) {
                // Reuse existing map point
                pt_idx = prev_pt_indices[prev_idx];
            } else {
                // Transform to world coords: world = R_curr^T * (cam - t_curr)
                cv::Mat pt_cam = (cv::Mat_<double>(3,1) << X_cam, Y_cam, Z_cam);
                cv::Mat pt_world = R_curr.t() * (pt_cam - t_curr);

                pt_idx = (int)all_points3d.size();
                all_points3d.push_back({
                    pt_world.at<double>(0),
                    pt_world.at<double>(1),
                    pt_world.at<double>(2)
                });
                all_colors.push_back(prev_img.at<cv::Vec3b>((int)p1.y, (int)p1.x));
                prev_pt_indices[prev_idx] = pt_idx;

                // Observation in prev frame
                observations.push_back({fi-1, pt_idx, p1.x, p1.y});
            }

            curr_pt_indices[curr_idx] = pt_idx;
            observations.push_back({fi, pt_idx, pts2[i].x, pts2[i].y});

            // Collect for PnP (world coords)
            auto& wp = all_points3d[pt_idx];
            obj_pts.push_back({(float)wp[0], (float)wp[1], (float)wp[2]});
            img_pts.push_back(pts2[i]);
        }

        std::cout << "  3D-2D pairs for PnP: " << obj_pts.size() << "\n";

        // ── Estimate pose ───────────────────────────
        if (fi == 1) {
            if (obj_pts.size() >= 6) {
                cv::Mat rvec, tvec;
                std::vector<int> pnp_inliers;
                bool ok = cv::solvePnPRansac(obj_pts, img_pts, K, cv::Mat(),
                                             rvec, tvec, false, 100, 4.0f, 0.99,
                                             pnp_inliers);
                if (ok && (int)pnp_inliers.size() >= 6) {
                    cv::Mat R;
                    cv::Rodrigues(rvec, R);
                    R_curr = R;
                    t_curr = tvec;
                    all_poses[fi] = {
                        rvec.at<double>(0), rvec.at<double>(1), rvec.at<double>(2),
                        tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2)
                    };
                    std::cout << "  Frame 1 PnP inliers: " << pnp_inliers.size() << "\n";
                } else {
                    cv::Mat R_rel, t_rel;
                    cv::recoverPose(E, pts1, pts2, K, R_rel, t_rel, mask);
                    R_curr = R_rel;
                    t_curr = t_rel;
                    cv::Mat rvec_rel;
                    cv::Rodrigues(R_rel, rvec_rel);
                    all_poses[fi] = {
                        rvec_rel.at<double>(0), rvec_rel.at<double>(1), rvec_rel.at<double>(2),
                        t_rel.at<double>(0), t_rel.at<double>(1), t_rel.at<double>(2)
                    };
                    std::cout << "  Frame 1 fallback recoverPose\n";
                }
            }
        } else {
            if ((int)obj_pts.size() >= 6) {
                cv::Mat rvec, tvec;
                std::vector<int> pnp_inliers;
                bool ok = cv::solvePnPRansac(obj_pts, img_pts, K, cv::Mat(),
                                             rvec, tvec, false, 100, 4.0f, 0.99,
                                             pnp_inliers);
                if (ok && (int)pnp_inliers.size() >= 6) {
                    cv::Mat R;
                    cv::Rodrigues(rvec, R);
                    R_curr = R;
                    t_curr = tvec;
                    all_poses[fi] = {
                        rvec.at<double>(0), rvec.at<double>(1), rvec.at<double>(2),
                        tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2)
                    };
                    std::cout << "  PnP inliers: " << pnp_inliers.size() << "\n";
                } else {
                    std::cout << "  PnP failed, keeping previous pose\n";
                }
            } else {
                std::cout << "  Too few pairs, skipping\n";
            }
        }

        prev_pt_indices = curr_pt_indices;
        prev_img   = curr_img;
        prev_depth = curr_depth;
        prev_gray  = curr_gray;
        prev_kp    = curr_kp;
        prev_desc  = curr_desc;
    }

    std::cout << "\nTotal 3D points:   " << all_points3d.size() << "\n";
    std::cout << "Total observations: " << observations.size() << "\n";

    std::vector<int> obs_count(all_points3d.size(), 0);
    for (auto& obs : observations) obs_count[obs.point_idx]++;
    int multi_obs = 0;
    for (int c : obs_count) if (c >= 2) multi_obs++;
    std::cout << "Points with 2+ obs: " << multi_obs << "\n";

    // ── Bundle Adjustment ─────────────────────────
    std::cout << "\nRunning Bundle Adjustment...\n";
    ceres::Problem problem;

    // Fix frame 0 (world origin)
    problem.AddParameterBlock(all_poses[0].data(), 6);
    problem.SetParameterBlockConstant(all_poses[0].data());

    for (auto& obs : observations) {
        if (obs_count[obs.point_idx] < 2) continue;
        ceres::CostFunction* cost = ReprojectionError::Create(
            obs.x, obs.y,
            intr.fx, intr.fy, intr.cx, intr.cy);
        problem.AddResidualBlock(
            cost,
            new ceres::HuberLoss(1.0),
            all_poses[obs.frame_idx].data(),
            all_points3d[obs.point_idx].data());
    }

    ceres::Solver::Options options;
    options.linear_solver_type        = ceres::SPARSE_SCHUR;
    options.minimizer_progress_to_stdout = true;
    options.max_num_iterations        = 500;
    options.function_tolerance        = 1e-4;   //收敛判断

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    std::cout << summary.BriefReport() << "\n";

    // ── Save PLY ──────────────────────────────────
    system("mkdir -p output");
    std::ofstream ply("output/sparse_map_ba.ply");
    ply << "ply\nformat ascii 1.0\n"
        << "element vertex " << all_points3d.size() << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        << "end_header\n";
    for (size_t i = 0; i < all_points3d.size(); i++) {
        ply << all_points3d[i][0] << " "
            << all_points3d[i][1] << " "
            << all_points3d[i][2] << " "
            << (int)all_colors[i][2] << " "
            << (int)all_colors[i][1] << " "
            << (int)all_colors[i][0] << "\n";
    }
    ply.close();
    std::cout << "Saved output/sparse_map_ba.ply\n";

    // ── Top-down 2D view ──────────────────────────
    int img_size = 800;
    float scale  = 200.0f;
    cv::Mat top_view(img_size, img_size, CV_8UC3, cv::Scalar(30, 30, 30));
    cv::Point2i center(img_size/2, img_size/2);

    for (size_t i = 0; i < all_points3d.size(); i++) {
        int px = center.x + (int)(all_points3d[i][0] * scale);
        int py = center.y + (int)(all_points3d[i][2] * scale);
        if (px < 0 || px >= img_size || py < 0 || py >= img_size) continue;
        cv::Vec3b c = all_colors[i];
        cv::circle(top_view, {px, py}, 1, cv::Scalar(c[0], c[1], c[2]), -1);
    }

    for (int i = 0; i < num_frames; i++) {
        int px = center.x + (int)(all_poses[i][3] * scale);
        int py = center.y + (int)(all_poses[i][5] * scale);
        if (px < 0 || px >= img_size || py < 0 || py >= img_size) continue;
        cv::circle(top_view, {px, py}, 5, cv::Scalar(0, 255, 0), -1);
        if (i > 0) {
            int px0 = center.x + (int)(all_poses[i-1][3] * scale);
            int py0 = center.y + (int)(all_poses[i-1][5] * scale);
            if (px0 >= 0 && px0 < img_size && py0 >= 0 && py0 < img_size)
                cv::line(top_view, {px0, py0}, {px, py}, cv::Scalar(0,255,0), 1);
        }
        cv::putText(top_view, std::to_string(i), {px+6, py},
                    cv::FONT_HERSHEY_SIMPLEX, 0.3, cv::Scalar(255,255,255), 1);
    }

    cv::imwrite("output/top_view_ba.png", top_view);
    std::cout << "Saved output/top_view_ba.png\n";

    return 0;
}