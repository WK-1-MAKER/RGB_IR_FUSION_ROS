#pragma once

#include <opencv2/core.hpp>

#include <cmath>
#include <cstddef>
#include <vector>

namespace ros_yolo
{
struct PlaneFilterConfig
{
    bool enabled = true;
    double distance_threshold = 0.03;
    double angle_tolerance_deg = 15.0;
    int max_iterations = 100;
    int max_planes_per_direction = 4;
    int min_inliers = 100;
    double component_tolerance = 0.5;
    double ground_max_z = -0.3;  // Plane height at the body origin, metres.
    double ceiling_min_z = 1.5;  // Horizontal planes above this height are ceiling candidates.
    double ground_min_span = 2.0;
    double ground_min_area = 4.0;
    double wall_min_width = 2.0;
    double wall_min_height = 1.5;
    double wall_min_area = 3.0;
};

void validatePlaneFilterConfig(const PlaneFilterConfig& config);
// Marks only inliers in connected, sufficiently large horizontal/vertical plane regions.
// Input/output indices refer to the complete body-frame point cloud before frustum filtering.
std::vector<bool> largePlanePointMask(const std::vector<cv::Vec3d>& points,
                                     const PlaneFilterConfig& config);

struct EuclideanClusterConfig
{
    double cluster_tolerance = 0.5;
    std::size_t min_cluster_size = 3;
    std::size_t max_cluster_size = 100000;
    double max_box_length = 1.0;  // Local Y extent, perpendicular to local X (metres).
    double max_box_width = 1.0;   // Local X extent, toward the body origin (metres).
    double max_box_height = 2.0;  // Local Z extent (metres).
};

struct AxisAlignedBounds
{
    cv::Vec3d minimum{0.0, 0.0, 0.0};
    cv::Vec3d maximum{0.0, 0.0, 0.0};
};

// Computes tight bounds along the axes of the points' coordinate frame.
AxisAlignedBounds axisAlignedBounds(const std::vector<cv::Vec3d>& points);

struct OrientedBounds
{
    cv::Vec3d origin{0.0, 0.0, 0.0};  // Cluster centroid in body coordinates.
    cv::Matx33d rotation = cv::Matx33d::eye();  // Local box axes expressed in body coordinates.
    AxisAlignedBounds local_bounds;

    cv::Vec3d corner(std::size_t index) const;
    cv::Vec3d center() const;
};

inline cv::Vec3d OrientedBounds::corner(std::size_t index) const
{
    const cv::Vec3d local((index & 1) ? local_bounds.maximum[0] : local_bounds.minimum[0],
                          (index & 2) ? local_bounds.maximum[1] : local_bounds.minimum[1],
                          (index & 4) ? local_bounds.maximum[2] : local_bounds.minimum[2]);
    return origin + rotation * local;
}

inline cv::Vec3d OrientedBounds::center() const
{
    return origin + rotation * ((local_bounds.minimum + local_bounds.maximum) * 0.5);
}

// Shared by observed clusters (centroid) and predicted boxes (filtered center).
inline bool sensorFacingRotation(const cv::Vec3d& origin, cv::Matx33d& rotation)
{
    const double distance = std::hypot(origin[0], origin[1]);
    if (!(distance > 0.0)) return false;
    const double x = -origin[0] / distance;
    const double y = -origin[1] / distance;
    rotation = cv::Matx33d(x, -y, 0.0, y, x, 0.0, 0.0, 0.0, 1.0);
    return true;
}

// Local +X points horizontally from the cluster centroid toward the body origin.
// Local +Z is body +Z, and +Y = +Z cross +X. Zero horizontal direction throws
// std::domain_error; empty/nonfinite input throws std::invalid_argument.
OrientedBounds sensorFacingBounds(const std::vector<cv::Vec3d>& points);

struct LidarLocalizationResult
{
    bool valid = false;
    cv::Vec3d centroid_body{0.0, 0.0, 0.0};
    std::vector<std::size_t> cluster_point_indices;
    OrientedBounds bounds_body;
};

class LidarLocalizer
{
public:
    explicit LidarLocalizer(const EuclideanClusterConfig& config);

    // All size-qualified clusters, nearest body-origin centroid first. Equal
    // distances use the smallest source offset as a deterministic tie-break.
    std::vector<LidarLocalizationResult> localizeCandidates(
        const std::vector<cv::Vec3d>& candidate_points,
        const std::vector<std::size_t>& source_offsets,
        const std::vector<std::size_t>& target_point_indices) const;

    // Compatibility wrapper returning the nearest qualified cluster.
    LidarLocalizationResult localize(const std::vector<cv::Vec3d>& candidate_points,
                                     const std::vector<std::size_t>& source_offsets,
                                     const std::vector<std::size_t>& target_point_indices) const;

private:
    EuclideanClusterConfig config_;
};
}  // namespace ros_yolo
