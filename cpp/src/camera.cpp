#include "camera.h"

#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

#include <opencv2/calib3d.hpp>

namespace erfnet {
namespace {

constexpr double kMaxEstimatedPitch = 10.0;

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

    if (std::abs(params_.pitch) >= 45.0) {
        throw std::invalid_argument("pitch must be between -45 and 45 degrees");
    }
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

std::optional<double> GroundProjector::EstimatePitch(const Line& left, const Line& right) const
{
    double a[2], b[2];
    const Line* lines[2] = {&left, &right};

    for (int i = 0; i < 2; ++i) {
        // Curved lanes do not cross at the horizon
        if (lines[i]->size() != 2) {
            return std::nullopt;
        }

        const std::optional<cv::Point2d> top = Normalize(lines[i]->front());
        const std::optional<cv::Point2d> bottom = Normalize(lines[i]->back());

        if (!top || !bottom || bottom->y - top->y < 1e-3) {
            return std::nullopt;
        }

        a[i] = (bottom->x - top->x) / (bottom->y - top->y);
        b[i] = bottom->x - a[i] * bottom->y;
    }

    if (a[1] - a[0] < 0.3) {
        return std::nullopt;
    }

    const double horizon = -(b[1] - b[0]) / (a[1] - a[0]);

    const double pitch = -std::atan(horizon) * 180.0 / CV_PI;

    // Lanes are wrong or not parallel
    if (std::abs(pitch) > kMaxEstimatedPitch) {
        return std::nullopt;
    }

    return pitch;
}

}  // namespace erfnet
