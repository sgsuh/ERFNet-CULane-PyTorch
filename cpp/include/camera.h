#pragma once

#include <optional>
#include <string>

#include <opencv2/core.hpp>

#include "lane_fit.h"

namespace erfnet {

struct CameraParams {
    cv::Size image_size{1920, 1080};
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double k1 = 0.0, k2 = 0.0, k3 = 0.0;  // Radial distortion
    double p1 = 0.0, p2 = 0.0;            // Tangential distortion
    double height = 0.0;                  // From the ground to the camera (m)
    double pitch = 0.0;                   // Positive if the camera looks down (degree)
};

// key=value file, see camera_example.cfg
CameraParams LoadCamera(const std::string& path);

// Converts image points to the ground. The road is assumed to be flat, and roll and yaw of the camera are ignored.
class GroundProjector {
public:
    explicit GroundProjector(const CameraParams& params);

    // x: forward, y: left from the camera (m). Empty if the point is not on the ground within max_distance.
    std::optional<cv::Point2d> ToGround(const cv::Point2d& image_point) const;

    // Pitch (degree) from the crossing point of two parallel straight lanes in image coordinates
    std::optional<double> EstimatePitch(const Line& left, const Line& right) const;

    const CameraParams& params() const { return params_; }

    static constexpr double kMaxDistance = 100.0;

private:
    // Coordinates on the plane at distance 1. Empty if the distortion model is not valid at the point.
    std::optional<cv::Point2d> Normalize(const cv::Point2d& image_point) const;

    CameraParams params_;
};

}  // namespace erfnet
