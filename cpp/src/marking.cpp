#include "marking.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>

#include <opencv2/imgproc.hpp>

namespace erfnet {
namespace {

constexpr int kMinArea = 30;

constexpr int kStopLineMinWidth = 40;
constexpr double kStopLineMaxSlope = 0.5;
constexpr double kStopLineMaxOffset = 5.0;

constexpr int kCrosswalkMinWidth = 60;
constexpr int kCrosswalkMinArea = 200;
constexpr double kCrosswalkMinOverlap = 0.3;

constexpr double kPathHalfWidth = 30.0;
constexpr double kPathMinOverlap = 0.3;

struct Blob {
    cv::Rect box;
    int area = 0;
    std::vector<cv::Point> points;
};

std::vector<Blob> FindBlobs(const cv::Mat& marking_map, Marking marking)
{
    CV_Assert(marking_map.type() == CV_8UC1);

    cv::Mat labels, stats, centroids;
    const int num = cv::connectedComponentsWithStats(marking_map == marking, labels, stats, centroids, 8, CV_32S);
    std::vector<Blob> blobs;

    for (int i = 1; i < num; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);

        if (area < kMinArea) {
            continue;
        }

        Blob blob;
        blob.area = area;
        blob.box = cv::Rect(stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                            stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT));
        cv::findNonZero(labels(blob.box) == i, blob.points);

        for (cv::Point& p : blob.points) {
            p += blob.box.tl();
        }

        blobs.push_back(std::move(blob));
    }

    return blobs;
}

int HorizontalGap(const cv::Rect& a, const cv::Rect& b)
{
    return std::max(a.x, b.x) - std::min(a.x + a.width, b.x + b.width);
}

// Merge all blobs which are linked directly or through other blobs
std::vector<Blob> GroupBlobs(const std::vector<Blob>& blobs, const std::function<bool(size_t, size_t)>& is_linked)
{
    std::vector<size_t> group(blobs.size());
    std::iota(group.begin(), group.end(), 0);

    for (size_t i = 0; i < blobs.size(); ++i) {
        for (size_t j = i + 1; j < blobs.size(); ++j) {
            if (group[i] != group[j] && is_linked(i, j)) {
                std::replace(group.begin(), group.end(), size_t(group[j]), size_t(group[i]));
            }
        }
    }

    std::vector<Blob> merged(blobs.size());

    for (size_t i = 0; i < blobs.size(); ++i) {
        Blob& target = merged[group[i]];
        target.box = target.area == 0 ? blobs[i].box : (target.box | blobs[i].box);
        target.area += blobs[i].area;
        target.points.insert(target.points.end(), blobs[i].points.begin(), blobs[i].points.end());
    }

    merged.erase(std::remove_if(merged.begin(), merged.end(), [](const Blob& b) { return b.area == 0; }), merged.end());

    return merged;
}

struct Edge {
    double slope = 0.0;
    double offset = 0.0;  // y at x = 0

    double At(double x) const { return slope * x + offset; }
};

// Fit y = slope * x + offset to the lowest pixel of each column
Edge FitNearEdge(const Blob& blob)
{
    std::vector<int> lowest(blob.box.width, -1);

    for (const cv::Point& p : blob.points) {
        int& y = lowest[p.x - blob.box.x];
        y = std::max(y, p.y);
    }

    std::vector<cv::Point2d> points;

    for (int i = 0; i < blob.box.width; ++i) {
        if (lowest[i] >= 0) {
            points.emplace_back(blob.box.x + i, lowest[i]);
        }
    }

    Edge edge;
    std::vector<double> dist(points.size(), 0.0);
    double limit = 1.0;

    for (int iteration = 0; iteration < 4; ++iteration) {
        double n = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;

        for (size_t i = 0; i < points.size(); ++i) {
            if (dist[i] <= limit) {
                const double x = points[i].x - blob.box.x;
                n += 1.0;
                sx += x;
                sy += points[i].y;
                sxx += x * x;
                sxy += x * points[i].y;
            }
        }

        const double det = n * sxx - sx * sx;
        edge.slope = det > 0.0 ? (n * sxy - sx * sy) / det : 0.0;
        edge.offset = (sy - edge.slope * sx) / n - edge.slope * blob.box.x;

        for (size_t i = 0; i < points.size(); ++i) {
            dist[i] = std::abs(edge.At(points[i].x) - points[i].y);
        }

        std::vector<double> sorted = dist;
        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
        limit = std::max(1.5, 2.5 * sorted[sorted.size() / 2]);
    }

    return edge;
}

}  // namespace

std::vector<Line> FindStopLines(const cv::Mat& marking_map)
{
    const std::vector<Blob> blobs = FindBlobs(marking_map, kMarkingStopLine);
    std::vector<Edge> edges;

    for (const Blob& blob : blobs) {
        edges.push_back(FitNearEdge(blob));
    }

    const std::vector<Blob> groups = GroupBlobs(blobs, [&](size_t i, size_t j) {
        const cv::Rect& a = blobs[i].box;
        const cv::Rect& b = blobs[j].box;
        const int gap = HorizontalGap(a, b);

        // The wider part is extended to the center of the other one
        const bool first = a.width >= b.width;
        const Edge& reference = first ? edges[i] : edges[j];
        const Edge& other = first ? edges[j] : edges[i];
        const cv::Rect& box = first ? b : a;
        const double x = box.x + box.width / 2.0;

        return gap > -5 && gap < std::max(a.width, b.width) &&
               std::abs(reference.At(x) - other.At(x)) < kStopLineMaxOffset;
    });

    std::vector<Line> lines;

    for (const Blob& group : groups) {
        if (group.box.width < kStopLineMinWidth) {
            continue;
        }

        const Edge edge = FitNearEdge(group);

        if (std::abs(edge.slope) > kStopLineMaxSlope) {
            continue;
        }

        const int left = group.box.x;
        const int right = group.box.x + group.box.width - 1;
        lines.push_back({{left, cvRound(edge.At(left))}, {right, cvRound(edge.At(right))}});
    }

    return lines;
}

std::vector<Line> FindCrosswalks(const cv::Mat& marking_map)
{
    const std::vector<Blob> blobs = FindBlobs(marking_map, kMarkingCrosswalk);

    const std::vector<Blob> groups = GroupBlobs(blobs, [&](size_t i, size_t j) {
        const cv::Rect& a = blobs[i].box;
        const cv::Rect& b = blobs[j].box;
        const int overlap = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);

        return overlap >= kCrosswalkMinOverlap * std::min(a.height, b.height) &&
               HorizontalGap(a, b) < std::max(a.width, b.width) + 10;
    });

    std::vector<Line> polygons;

    for (const Blob& group : groups) {
        if (group.box.width < kCrosswalkMinWidth || group.area < kCrosswalkMinArea) {
            continue;
        }

        Line hull;
        cv::convexHull(group.points, hull);
        polygons.push_back(std::move(hull));
    }

    return polygons;
}

bool IsOnPath(const Line& marking, double center_x)
{
    if (marking.size() < 2) {
        return false;
    }

    const auto is_covered = [&](double left, double right) {
        const double overlap = std::min(right, center_x + kPathHalfWidth) - std::max(left, center_x - kPathHalfWidth);

        return overlap >= kPathMinOverlap * 2.0 * kPathHalfWidth;
    };

    // Stop line
    if (marking.size() == 2) {
        return is_covered(std::min(marking[0].x, marking[1].x), std::max(marking[0].x, marking[1].x));
    }

    // A crosswalk can be slanted, so its width is checked at each row
    const cv::Rect box = cv::boundingRect(marking);

    for (int y = box.y; y < box.y + box.height; ++y) {
        double left = box.x + box.width;
        double right = box.x;

        for (size_t i = 0; i < marking.size(); ++i) {
            cv::Point a = marking[i];
            cv::Point b = marking[(i + 1) % marking.size()];

            if (a.y > b.y) {
                std::swap(a, b);
            }

            if (y < a.y || y > b.y) {
                continue;
            }

            const double x = a.y == b.y ? a.x : a.x + static_cast<double>(b.x - a.x) * (y - a.y) / (b.y - a.y);
            left = std::min({left, x, a.y == b.y ? static_cast<double>(b.x) : x});
            right = std::max({right, x, a.y == b.y ? static_cast<double>(b.x) : x});
        }

        if (is_covered(left, right)) {
            return true;
        }
    }

    return false;
}

}  // namespace erfnet
