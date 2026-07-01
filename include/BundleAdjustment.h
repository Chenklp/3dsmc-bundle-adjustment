#pragma once
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <vector>
#include <array>

struct ReprojectionError {
    ReprojectionError(double obs_x, double obs_y, double fx, double fy, double cx, double cy)
        : obs_x_(obs_x), obs_y_(obs_y), fx_(fx), fy_(fy), cx_(cx), cy_(cy) {}

    template <typename T>
    bool operator()(const T* const pose, const T* const point, T* residuals) const {
        T p[3];
        ceres::AngleAxisRotatePoint(pose, point, p);
        p[0] += pose[3];
        p[1] += pose[4];
        p[2] += pose[5];
        T xp = p[0] / p[2];
        T yp = p[1] / p[2];
        residuals[0] = T(fx_) * xp + T(cx_) - T(obs_x_);
        residuals[1] = T(fy_) * yp + T(cy_) - T(obs_y_);
        return true;
    }

    static ceres::CostFunction* Create(double ox, double oy, double fx, double fy, double cx, double cy) {
        return new ceres::AutoDiffCostFunction<ReprojectionError, 2, 6, 3>(
            new ReprojectionError(ox, oy, fx, fy, cx, cy));
    }

    double obs_x_, obs_y_, fx_, fy_, cx_, cy_;
};