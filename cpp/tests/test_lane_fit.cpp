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
    CHECK(std::abs(lines[2]->top.y - 100) <= 3 && std::abs(lines[2]->top.x - 500) <= 3);
    CHECK(lines[2]->bottom.y == 269 && std::abs(lines[2]->bottom.x - 669) <= 3);

    const cv::Mat drawn = erfnet::DrawLines(lines, size, 4);
    CHECK(drawn.at<uchar>(160, 560) == 3 && drawn.at<uchar>(22, 102) == 0);

    // Lane map covers the lower half of the frame
    const erfnet::Line line = erfnet::ToFrame({{0, 0}, {959, 269}}, cv::Size(1920, 1080));
    CHECK(std::abs(line.top.x) <= 1 && std::abs(line.top.y - 540) <= 1);
    CHECK(std::abs(line.bottom.x - 1919) <= 1 && std::abs(line.bottom.y - 1079) <= 1);

    return EXIT_SUCCESS;
}
