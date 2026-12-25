#pragma once

#include <array>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

namespace erfnet {

constexpr int kNumLanes = 4;  // L2, L1, R1, R2

// Points from top to bottom, 2 points for a straight line and a point per row for a curve
using Line = std::vector<cv::Point>;

using Lines = std::array<std::optional<Line>, kNumLanes>;

struct FitParams {
    int min_area = 50;         // Smaller fragments are removed
    double min_length = 80.0;  // Shorter lanes are rejected
    int thickness = 4;
    bool curve = false;        // Fit a curve to clearly bent lanes, otherwise all lanes are assumed to be straight
};

// C++ port of utils/lane_fit.py
// lane_map:  CV_8UC1, 0 is background and 1 ~ 4 are lanes
// lane_prob: CV_32FC1, probability of the lane selected in lane_map
Lines FitLanes(const cv::Mat& lane_map, const cv::Mat& lane_prob, const FitParams& params = {});

cv::Mat DrawLines(const Lines& lines, const cv::Size& size, int thickness);

}  // namespace erfnet
