#include "camera.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace erfnet {
namespace {

constexpr double kMaxEstimatedPitch = 10.0;
constexpr double kMaxEstimatedYaw = 3.0;
constexpr double kPitchStep = 0.01;
constexpr double kMinLaneHeight = 0.06;  // Relative to the height of the image

std::string Trim(const std::string& text)
{
    const size_t first = text.find_first_not_of(" \t\r");

    if (first == std::string::npos) {
        return "";
    }

    return text.substr(first, text.find_last_not_of(" \t\r") - first + 1);
}

}  // namespace

CameraParams LoadCamera(const std::string& path)
{
    std::ifstream file(path);

    if (!file) {
        throw std::runtime_error("cannot open " + path);
    }

    CameraParams params;
    double width = 0.0, height = 0.0;
    const std::map<std::string, double*> required = {
        {"image_width", &width}, {"image_height", &height}, {"fx", &params.fx}, {"fy", &params.fy},
        {"cx", &params.cx},      {"cy", &params.cy},        {"camera_height", &params.height}};
    std::map<std::string, double*> keys = {
        {"radialdistort1", &params.k1},     {"radialdistort2", &params.k2},     {"radialdistort3", &params.k3},
        {"tangentialdistort1", &params.p1}, {"tangentialdistort2", &params.p2}, {"pitch", &params.pitch}};
    keys.insert(required.begin(), required.end());
    std::map<std::string, bool> found;
    std::string line;

    while (std::getline(file, line)) {
        line = Trim(line.substr(0, line.find('#')));
        const size_t equal = line.find('=');

        if (line.empty()) {
            continue;
        }

        const std::string key = Trim(line.substr(0, equal));
        const auto it = keys.find(key);

        // A misspelled key must not be ignored because the distance would be wrong
        if (equal == std::string::npos || it == keys.end()) {
            throw std::runtime_error("unknown line in " + path + ": " + line);
        }

        const std::string value = Trim(line.substr(equal + 1));
        size_t length = 0;

        try {
            *it->second = std::stod(value, &length);
        }
        catch (const std::exception&) {
            length = 0;
        }

        if (length == 0 || length != value.size() || !std::isfinite(*it->second)) {
            throw std::runtime_error("invalid value in " + path + ": " + line);
        }

        found[key] = true;
    }

    for (const auto& item : required) {
        if (!found[item.first]) {
            throw std::runtime_error(item.first + " is missing in " + path);
        }
    }

    params.image_size = cv::Size(cvRound(width), cvRound(height));

    return params;
}

GroundProjector::GroundProjector(const CameraParams& params) : params_(params)
{
    if (params_.fx <= 0.0 || params_.fy <= 0.0 || params_.height <= 0.0 || params_.image_size.empty()) {
        throw std::invalid_argument("focal length, camera height and image size must be positive");
    }

    SetPitch(params_.pitch);
}

std::optional<cv::Point2d> GroundProjector::Normalize(const cv::Point2d& image_point) const
{
    const cv::Matx33d camera(params_.fx, 0.0, params_.cx, 0.0, params_.fy, params_.cy, 0.0, 0.0, 1.0);
    const cv::Vec<double, 5> distortion(params_.k1, params_.k2, params_.p1, params_.p2, params_.k3);
    const std::vector<cv::Point2d> input = {image_point};
    std::vector<cv::Point2d> output, check;

    cv::undistortPoints(input, output, camera, distortion, cv::noArray(), cv::noArray(),
                        cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 50, 1e-9));

    // The iteration does not converge outside the valid area of the distortion model
    const cv::Point2d p = output[0];

    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
        return std::nullopt;
    }

    const std::vector<cv::Point3d> ray = {{p.x, p.y, 1.0}};
    cv::projectPoints(ray, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), camera, distortion, check);

    if (!(cv::norm(check[0] - image_point) < 0.5)) {
        return std::nullopt;
    }

    return p;
}

std::optional<cv::Point2d> GroundProjector::ToGround(const cv::Point2d& image_point) const
{
    const std::optional<cv::Point2d> p = Normalize(image_point);

    if (!p) {
        return std::nullopt;
    }

    const double pitch = params_.pitch * CV_PI / 180.0;
    const double down = std::sin(pitch) + p->y * std::cos(pitch);
    const double forward = std::cos(pitch) - p->y * std::sin(pitch);

    // At or above the horizon
    if (down <= 0.0 || forward <= 0.0 || params_.height * forward > kMaxDistance * down) {
        return std::nullopt;
    }

    const double scale = params_.height / down;

    return cv::Point2d(scale * forward, -scale * p->x);
}

std::optional<double> GroundProjector::EstimatePitch(const Lines& lines) const
{
    // x = a * y + b on the plane at distance 1
    struct Lane {
        double a, b;
    };

    std::vector<Lane> lanes;

    for (const std::optional<Line>& line : lines) {
        // Curved lanes do not cross at the horizon
        if (!line || line->size() != 2) {
            continue;
        }

        // Lines can reach out of the image, where the distortion model may not be valid
        cv::Point top = line->front(), bottom = line->back();

        if (!cv::clipLine(params_.image_size, top, bottom) ||
            bottom.y - top.y < kMinLaneHeight * params_.image_size.height) {
            continue;
        }

        const std::optional<cv::Point2d> p = Normalize(top);
        const std::optional<cv::Point2d> q = Normalize(bottom);

        if (p && q && q->y - p->y > 1e-3) {
            const double a = (q->x - p->x) / (q->y - p->y);
            lanes.push_back({a, q->x - a * q->y});
        }
    }

    std::vector<double> pitches;

    for (size_t i = 0; i < lanes.size(); ++i) {
        for (size_t j = i + 1; j < lanes.size(); ++j) {
            const double d = lanes[j].a - lanes[i].a;

            if (d < 0.3) {
                continue;
            }

            const double y = -(lanes[j].b - lanes[i].b) / d;
            const double pitch = -std::atan(y) * 180.0 / CV_PI;
            const double yaw = std::atan(lanes[i].a * y + lanes[i].b) * 180.0 / CV_PI;

            // Lanes are wrong or not parallel, or the vehicle is turning
            if (std::abs(pitch) < kMaxEstimatedPitch && std::abs(yaw) < kMaxEstimatedYaw) {
                pitches.push_back(pitch);
            }
        }
    }

    if (pitches.empty()) {
        return std::nullopt;
    }

    std::sort(pitches.begin(), pitches.end());
    const size_t half = pitches.size() / 2;

    return pitches.size() % 2 ? pitches[half] : (pitches[half - 1] + pitches[half]) / 2.0;
}

void GroundProjector::SetPitch(double pitch)
{
    if (!(std::abs(pitch) < 45.0)) {
        throw std::invalid_argument("pitch must be between -45 and 45 degrees");
    }

    params_.pitch = pitch;
}

PitchEstimator::PitchEstimator() : histogram_(cvRound(2.0 * kMaxEstimatedPitch / kPitchStep) + 1, 0) {}

void PitchEstimator::Add(double pitch)
{
    if (std::abs(pitch) <= kMaxEstimatedPitch) {
        ++histogram_[cvRound((pitch + kMaxEstimatedPitch) / kPitchStep)];
        ++count_;
    }
}

std::optional<double> PitchEstimator::Get() const
{
    if (count_ < kMinCount) {
        return std::nullopt;
    }

    int sum = 0;
    size_t i = 0;

    while ((sum += histogram_[i]) * 2 < count_) {
        ++i;
    }

    return i * kPitchStep - kMaxEstimatedPitch;
}

}  // namespace erfnet
