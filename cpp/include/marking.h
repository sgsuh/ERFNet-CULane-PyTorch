#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "lane_fit.h"

namespace erfnet {

// Classes of the segmentation decoder
enum Marking : uchar { kMarkingNone = 0, kMarkingLane = 1, kMarkingStopLine = 2, kMarkingCrosswalk = 3 };

// Near edge of each stop line, 2 points from left to right. Parts separated by vehicles or lanes are connected.
// marking_map: CV_8UC1, values of Marking
std::vector<Line> FindStopLines(const cv::Mat& marking_map);

// Convex polygon of each crosswalk, stripes are grouped
std::vector<Line> FindCrosswalks(const cv::Mat& marking_map);

// Whether a stop line or a crosswalk crosses the path of the vehicle. The vehicle is assumed to go straight ahead, so
// the path is the column center_x. Detected lanes are not used, since they are often missing or wrong at intersections.
bool IsOnPath(const Line& marking, double center_x);

}  // namespace erfnet
