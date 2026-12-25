#include <cstdlib>
#include <iostream>

#include <opencv2/imgproc.hpp>

#include "lane_detector.h"
#include "lane_fit.h"

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::cerr << __LINE__ << ": " << #condition << std::endl;           \
            return EXIT_FAILURE;                                                \
        }                                                                       \
    } while (0)

int main()
{
    const cv::Size size(960, 270);
    const cv::Mat prob(size, CV_32FC1, cv::Scalar(0.8f));
    cv::Mat map = cv::Mat::zeros(size, CV_8UC1);

    // No lane must be reported for an empty map
    for (const auto& line : erfnet::FitLanes(map, prob)) {
        CHECK(!line);
    }

    // A broken line is connected and extended to the bottom, and a far fragment is ignored
    cv::line(map, {500, 100}, {550, 150}, cv::Scalar(3), 4);
    cv::line(map, {570, 170}, {600, 200}, cv::Scalar(3), 4);
    cv::rectangle(map, {100, 20}, {104, 24}, cv::Scalar(3), cv::FILLED);
    // Too short
    cv::line(map, {300, 100}, {280, 120}, cv::Scalar(2), 4);

    const erfnet::Lines lines = erfnet::FitLanes(map, prob);
    CHECK(!lines[0] && !lines[1] && lines[2] && !lines[3]);
    CHECK(std::abs(lines[2]->front().y - 100) <= 3 && std::abs(lines[2]->front().x - 500) <= 3);
    CHECK(lines[2]->back().y == 269 && std::abs(lines[2]->back().x - 669) <= 3);

    const cv::Mat drawn = erfnet::DrawLines(lines, size, 4);
    CHECK(drawn.at<uchar>(160, 560) == 3 && drawn.at<uchar>(22, 102) == 0);

    // A curve is fitted only to the bent lane and only if it is enabled
    const auto curve_x = [](int y) { return 300.0 + 1.0 * y + 1500.0 / (y - 80); };
    std::vector<cv::Point> bent;

    for (int y = 90; y <= 220; ++y) {
        bent.emplace_back(cvRound(curve_x(y)), y);
    }

    map.setTo(0);
    cv::polylines(map, bent, false, cv::Scalar(3), 4);
    cv::line(map, {300, 100}, {100, 250}, cv::Scalar(2), 4);

    erfnet::FitParams params;
    CHECK(erfnet::FitLanes(map, prob, params)[2]->size() == 2);
    params.curve = true;
    const erfnet::Lines curves = erfnet::FitLanes(map, prob, params);
    CHECK(curves[1] && curves[1]->size() == 2);
    CHECK(curves[2] && curves[2]->size() > 100 && curves[2]->back().y == 269);

    for (const cv::Point& p : *curves[2]) {
        // The extended part is less accurate because the curvature is regularized
        CHECK(p.y < 100 || std::abs(p.x - curve_x(p.y)) <= (p.y <= 220 ? 5 : 12));
    }

    // The far end turns back only if the model supports it
    const auto turn_back = [](const erfnet::Line& line) {
        int x_min = line.front().x;

        for (const cv::Point& p : line) {
            x_min = std::min(x_min, p.x);
        }

        return line.front().x - x_min;
    };
    CHECK(turn_back(*curves[2]) > 20);

    // Only the tip of the hook is left, so the curve still turns back but most of the hook is not supported
    for (int y = 0; y < size.height; ++y) {
        for (int x = 0; x < size.width; ++x) {
            if (map.at<uchar>(y, x) == 3 && y < 112 && x < 520) {
                map.at<uchar>(y, x) = 0;
            }
        }
    }

    const erfnet::Lines trimmed = erfnet::FitLanes(map, prob, params);
    CHECK(trimmed[2] && trimmed[2]->size() > 100 && turn_back(*trimmed[2]) < 3);
    CHECK(std::abs(trimmed[2]->at(60).x - curve_x(trimmed[2]->at(60).y)) <= 8);

    // A bent lane which is vertical near the vehicle is not a hook, even if its middle part is not visible
    const auto vertical_x = [](int y) { return 262.0 + 1000.0 / (y - 130); };
    std::vector<cv::Point> far, near;

    for (int y = 140; y < size.height; ++y) {
        if (y <= 144 || y >= 240) {
            (y <= 144 ? far : near).emplace_back(cvRound(vertical_x(y)), y);
        }
    }

    map.setTo(0);
    cv::polylines(map, far, false, cv::Scalar(2), 4);
    cv::polylines(map, near, false, cv::Scalar(2), 4);
    const erfnet::Lines vertical = erfnet::FitLanes(map, prob, params);
    CHECK(vertical[1] && vertical[1]->size() > 100);

    // Lane map covers the lower half of the frame
    const erfnet::Line line = erfnet::ToFrame({{0, 0}, {959, 269}}, cv::Size(1920, 1080));
    CHECK(std::abs(line.front().x) <= 1 && std::abs(line.front().y - 540) <= 1);
    CHECK(std::abs(line.back().x - 1919) <= 1 && std::abs(line.back().y - 1079) <= 1);

    return EXIT_SUCCESS;
}
