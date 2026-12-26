#include <cmath>
#include <cstdlib>
#include <iostream>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "camera.h"
#include "marking.h"

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::cerr << __LINE__ << ": " << #condition << std::endl;           \
            return EXIT_FAILURE;                                                \
        }                                                                       \
    } while (0)

int main(int argc, char** argv)
{
    CHECK(argc == 2);

    cv::Mat map = cv::Mat::zeros(270, 960, CV_8UC1);
    CHECK(erfnet::FindStopLines(map).empty() && erfnet::FindCrosswalks(map).empty());

    // A stop line hidden by a vehicle in the middle, and a stop line which is too small
    cv::line(map, {200, 180}, {350, 183}, cv::Scalar(erfnet::kMarkingStopLine), 5);
    cv::line(map, {450, 185}, {600, 188}, cv::Scalar(erfnet::kMarkingStopLine), 5);
    cv::line(map, {800, 60}, {820, 60}, cv::Scalar(erfnet::kMarkingStopLine), 3);

    // Two crosswalks at different distances
    for (int i = 0; i < 8; ++i) {
        cv::rectangle(map, {200 + 50 * i, 130}, {222 + 50 * i, 160}, cv::Scalar(erfnet::kMarkingCrosswalk), cv::FILLED);
        cv::rectangle(map, {380 + 20 * i, 60}, {389 + 20 * i, 65}, cv::Scalar(erfnet::kMarkingCrosswalk), cv::FILLED);
    }

    const std::vector<erfnet::Line> stop_lines = erfnet::FindStopLines(map);
    CHECK(stop_lines.size() == 1 && stop_lines[0].size() == 2);
    CHECK(std::abs(stop_lines[0][0].x - 200) <= 3 && std::abs(stop_lines[0][1].x - 600) <= 3);
    CHECK(std::abs(stop_lines[0][0].y - 182) <= 1 && std::abs(stop_lines[0][1].y - 190) <= 1);

    const std::vector<erfnet::Line> crosswalks = erfnet::FindCrosswalks(map);
    CHECK(crosswalks.size() == 2);

    for (const erfnet::Line& polygon : crosswalks) {
        const cv::Rect box = cv::boundingRect(polygon);
        CHECK(box == cv::Rect(200, 130, 373, 31) || box == cv::Rect(380, 60, 150, 6));
    }

    // Stop lines and crosswalks on the path of the vehicle
    CHECK(erfnet::IsOnPath(stop_lines[0], 480));
    CHECK(!erfnet::IsOnPath({{0, 180}, {440, 180}}, 480) && !erfnet::IsOnPath({{520, 180}, {900, 180}}, 480));
    CHECK(erfnet::IsOnPath({{520, 180}, {900, 180}}, 560) && !erfnet::IsOnPath({}, 480));
    CHECK(erfnet::IsOnPath({{200, 130}, {572, 130}, {572, 160}, {200, 160}}, 480));
    CHECK(!erfnet::IsOnPath({{600, 130}, {900, 130}, {900, 160}, {600, 160}}, 480));

    // Its bounding box is on the path, but the crosswalk itself is on the right
    CHECK(!erfnet::IsOnPath({{470, 60}, {600, 60}, {900, 160}, {700, 160}}, 440));

    // Ground points are projected to the image by OpenCV and converted back
    erfnet::CameraParams params = erfnet::LoadCamera(argv[1]);
    params.pitch = 2.0;
    erfnet::GroundProjector projector(params);
    const cv::Matx33d camera(params.fx, 0, params.cx, 0, params.fy, params.cy, 0, 0, 1);
    const cv::Vec<double, 5> distortion(params.k1, params.k2, params.p1, params.p2, params.k3);
    const cv::Vec3d rotation(params.pitch * CV_PI / 180.0, 0, 0);
    const auto to_image = [&](double forward, double left) {
        const std::vector<cv::Point3d> object = {{-left, params.height, forward}};
        std::vector<cv::Point2d> image;
        cv::projectPoints(object, rotation, cv::Vec3d(0, 0, 0), camera, distortion, image);
        return image[0];
    };

    for (const double forward : {8.0, 20.0, 50.0, 90.0}) {
        for (const double left : {-3.0, 0.0, 1.8}) {
            const std::optional<cv::Point2d> ground = projector.ToGround(to_image(forward, left));
            CHECK(ground && std::abs(ground->x - forward) < 0.01 && std::abs(ground->y - left) < 0.01);
        }
    }

    // Above the horizon and too far
    CHECK(!projector.ToGround({959, 300}) && !projector.ToGround(to_image(120, 0)));

    // Pitch from the lanes on both sides
    const erfnet::Line left = {to_image(40, 1.75), to_image(8, 1.75)};
    const erfnet::Line right = {to_image(40, -1.75), to_image(8, -1.75)};
    const std::optional<double> pitch = projector.EstimatePitch({std::nullopt, left, right, std::nullopt});
    CHECK(pitch && std::abs(*pitch - params.pitch) < 0.1);

    // The lane on the far right also reaches out of the image
    const cv::Point2d far = to_image(40, -5.25), near = to_image(14, -5.25);
    const erfnet::Line outside = {far, far + (near - far) * 2.0};
    CHECK(outside[1].x > params.image_size.width);
    const std::optional<double> clipped = projector.EstimatePitch({std::nullopt, left, std::nullopt, outside});
    CHECK(clipped && std::abs(*clipped - params.pitch) < 0.2);

    // One lane, a curve, and lanes which are not in the driving direction
    CHECK(!projector.EstimatePitch({std::nullopt, left, std::nullopt, std::nullopt}));
    CHECK(!projector.EstimatePitch({std::nullopt, left, erfnet::Line{right[0], right[0], right[1]}, std::nullopt}));
    const erfnet::Line turn_left = {to_image(40, 5.75), to_image(8, 2.55)};
    const erfnet::Line turn_right = {to_image(40, 2.25), to_image(8, -0.95)};
    CHECK(!projector.EstimatePitch({std::nullopt, turn_left, turn_right, std::nullopt}));

    // The median is not changed by a few wrong values
    erfnet::PitchEstimator estimator;

    for (int i = 0; i < erfnet::PitchEstimator::kMinCount - 1; ++i) {
        estimator.Add(i % 4 ? 1.23 : 9.0);
    }

    CHECK(!estimator.Get());
    estimator.Add(1.23);
    CHECK(estimator.Get() && std::abs(*estimator.Get() - 1.23) < 0.006);
    projector.SetPitch(*estimator.Get());
    CHECK(std::abs(projector.params().pitch - 1.23) < 0.006);

    // The distortion model of a wide camera is not valid near the corner
    erfnet::CameraParams wide = params;
    wide.fx = wide.fy = 1074;
    wide.k1 = -0.4094;
    wide.k2 = 0.2282;
    wide.k3 = -0.0848;
    CHECK(!erfnet::GroundProjector(wide).ToGround({1919, 1079}));

    return EXIT_SUCCESS;
}
