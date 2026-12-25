#include "ros_yolo/lidar_localizer.h"

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ros_yolo
{
void validatePlaneFilterConfig(const PlaneFilterConfig& config)
{
    const auto positive = [](double value) { return std::isfinite(value) && value > 0.0; };
    if (!positive(config.distance_threshold) || !positive(config.angle_tolerance_deg) ||
        config.angle_tolerance_deg >= 45.0 || config.max_iterations < 1 ||
        config.max_planes_per_direction < 1 || config.min_inliers < 3 ||
        !positive(config.component_tolerance) || !std::isfinite(config.ground_max_z) ||
        !std::isfinite(config.ceiling_min_z) || config.ceiling_min_z <= config.ground_max_z ||
        !positive(config.ground_min_span) || !positive(config.ground_min_area) ||
        !positive(config.wall_min_width) || !positive(config.wall_min_height) ||
        !positive(config.wall_min_area))
    {
        throw std::invalid_argument("invalid global plane filter configuration");
    }
}

std::vector<bool> largePlanePointMask(const std::vector<cv::Vec3d>& points,
                                     const PlaneFilterConfig& config)
{
    validatePlaneFilterConfig(config);
    std::vector<bool> removed(points.size(), false);
    if (!config.enabled || points.size() < static_cast<std::size_t>(config.min_inliers)) return removed;
    if (points.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("plane filter point count exceeds PCL index capacity");

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    std::vector<std::size_t> sourceIndices;
    cloud->points.reserve(points.size());
    sourceIndices.reserve(points.size());
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const float x = static_cast<float>(points[i][0]);
        const float y = static_cast<float>(points[i][1]);
        const float z = static_cast<float>(points[i][2]);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        cloud->points.emplace_back(x, y, z);
        sourceIndices.push_back(i);
    }
    cloud->width = static_cast<std::uint32_t>(cloud->size());
    cloud->height = 1;
    cloud->is_dense = true;
    const double angle = config.angle_tolerance_deg * CV_PI / 180.0;

    for (const bool horizontal : {true, false})
    {
        pcl::IndicesPtr active(new std::vector<int>());
        active->reserve(cloud->size());
        for (std::size_t i = 0; i < cloud->size(); ++i)
            if (!removed[sourceIndices[i]]) active->push_back(static_cast<int>(i));

        pcl::SACSegmentation<pcl::PointXYZ> segmentation;
        segmentation.setOptimizeCoefficients(true);
        segmentation.setMethodType(pcl::SAC_RANSAC);
        // PCL names describe the plane itself, not its normal.
        segmentation.setModelType(horizontal ? pcl::SACMODEL_PERPENDICULAR_PLANE : pcl::SACMODEL_PARALLEL_PLANE);
        segmentation.setAxis(Eigen::Vector3f::UnitZ());
        segmentation.setEpsAngle(angle);
        segmentation.setDistanceThreshold(config.distance_threshold);
        segmentation.setMaxIterations(config.max_iterations);
        segmentation.setInputCloud(cloud);
        for (int attempt = 0; attempt < config.max_planes_per_direction; ++attempt)
        {
            if (active->size() < static_cast<std::size_t>(config.min_inliers)) break;
            segmentation.setIndices(active);
            pcl::PointIndices inliers;
            pcl::ModelCoefficients coefficients;
            segmentation.segment(inliers, coefficients);
            if (inliers.indices.size() < static_cast<std::size_t>(config.min_inliers) ||
                coefficients.values.size() != 4) break;

            // Remove examined inliers only from this fitting pass, even if their region
            // is too small. Rejected regions remain in the output point cloud.
            std::vector<bool> examined(cloud->size(), false);
            for (const int index : inliers.indices) examined[index] = true;
            active->erase(std::remove_if(active->begin(), active->end(),
                [&](int index) { return examined[index]; }), active->end());

            cv::Vec3d normal(coefficients.values[0], coefficients.values[1], coefficients.values[2]);
            const double normalLength = cv::norm(normal);
            if (!std::isfinite(normalLength) || normalLength == 0.0) continue;
            normal *= 1.0 / normalLength;
            const double vertical = std::abs(normal[2]);
            bool ceiling = false;
            if (horizontal)
            {
                if (vertical < std::cos(angle)) continue;
                const double height = -coefficients.values[3] / (normalLength * normal[2]);
                if (!std::isfinite(height)) continue;
                ceiling = height >= config.ceiling_min_z;
                if (height > config.ground_max_z && !ceiling)
                {
                    continue;
                }
            }
            else if (vertical > std::sin(angle)) continue;

            // Split coplanar points spatially so disconnected small objects cannot
            // qualify as a large plane merely through their combined bounding span.
            pcl::PointCloud<pcl::PointXYZ>::Ptr plane(new pcl::PointCloud<pcl::PointXYZ>());
            plane->points.reserve(inliers.indices.size());
            for (const int index : inliers.indices) plane->points.push_back(cloud->points[index]);
            plane->width = static_cast<std::uint32_t>(plane->size());
            plane->height = 1;
            plane->is_dense = true;
            pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
            tree->setInputCloud(plane);
            pcl::EuclideanClusterExtraction<pcl::PointXYZ> extraction;
            extraction.setClusterTolerance(config.component_tolerance);
            extraction.setMinClusterSize(config.min_inliers);
            extraction.setMaxClusterSize(std::numeric_limits<int>::max());
            extraction.setSearchMethod(tree);
            extraction.setInputCloud(plane);
            std::vector<pcl::PointIndices> regions;
            extraction.extract(regions);

            cv::Vec3d u = horizontal ? cv::Vec3d(1.0, 0.0, 0.0) - normal * normal[0]
                                : cv::Vec3d(normal[1], -normal[0], 0.0);
            u *= 1.0 / cv::norm(u);
            const cv::Vec3d v = normal.cross(u);
            for (const auto& region : regions)
            {
                const cv::Vec3d origin = points[sourceIndices[inliers.indices[region.indices.front()]]];
                std::vector<cv::Point2f> projected;
                projected.reserve(region.indices.size());
                cv::Vec2d minimum(std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity());
                cv::Vec2d maximum(-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity());
                for (const int localIndex : region.indices)
                {
                    const cv::Vec3d delta = points[sourceIndices[inliers.indices[localIndex]]] - origin;
                    const cv::Vec2d p(delta.dot(u), delta.dot(v));
                    projected.emplace_back(static_cast<float>(p[0]), static_cast<float>(p[1]));
                    for (int axis = 0; axis < 2; ++axis)
                    {
                        minimum[axis] = std::min(minimum[axis], p[axis]);
                        maximum[axis] = std::max(maximum[axis], p[axis]);
                    }
                }
                std::vector<cv::Point2f> hull;
                cv::convexHull(projected, hull);
                const double area = std::abs(cv::contourArea(hull));
                if (horizontal)
                {
                    const cv::Size2f size = cv::minAreaRect(projected).size;
                    if (size.width < config.ground_min_span || size.height < config.ground_min_span ||
                        area < config.ground_min_area)
                    {
                        continue;
                    }
                }
                else if (maximum[0] - minimum[0] < config.wall_min_width ||
                         maximum[1] - minimum[1] < config.wall_min_height ||
                         area < config.wall_min_area)
                {
                    continue;
                }

                // Mark actual inliers only; never erase all points near an infinite plane.
                for (const int localIndex : region.indices)
                    removed[sourceIndices[inliers.indices[localIndex]]] = true;
            }
        }
    }
    return removed;
}

AxisAlignedBounds axisAlignedBounds(const std::vector<cv::Vec3d>& points)
{
    if (points.empty()) throw std::invalid_argument("cannot compute bounds of an empty point set");

    AxisAlignedBounds bounds;
    bounds.minimum = cv::Vec3d(std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity());
    bounds.maximum = cv::Vec3d(-std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity());
    for (const cv::Vec3d& point : points)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            if (!std::isfinite(point[axis]))
                throw std::invalid_argument("cannot compute bounds of non-finite points");
            bounds.minimum[axis] = std::min(bounds.minimum[axis], point[axis]);
            bounds.maximum[axis] = std::max(bounds.maximum[axis], point[axis]);
        }
    }
    return bounds;
}

cv::Vec3d OrientedBounds::corner(std::size_t index) const
{
    const cv::Vec3d local((index & 1) ? local_bounds.maximum[0] : local_bounds.minimum[0],
                          (index & 2) ? local_bounds.maximum[1] : local_bounds.minimum[1],
                          (index & 4) ? local_bounds.maximum[2] : local_bounds.minimum[2]);
    return origin + rotation * local;
}

cv::Vec3d OrientedBounds::center() const
{
    return origin + rotation * ((local_bounds.minimum + local_bounds.maximum) * 0.5);
}

OrientedBounds sensorFacingBounds(const std::vector<cv::Vec3d>& points)
{
    if (points.empty()) throw std::invalid_argument("cannot compute bounds of an empty point set");

    OrientedBounds bounds;
    for (const auto& point : points)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            if (!std::isfinite(point[axis]))
                throw std::invalid_argument("cannot compute bounds of non-finite points");
        }
        bounds.origin += point * (1.0 / static_cast<double>(points.size()));
    }
    const double horizontalDistance = std::hypot(bounds.origin[0], bounds.origin[1]);
    if (horizontalDistance == 0.0)
        throw std::domain_error("cluster centroid has no horizontal direction toward the body origin");

    const double x = -bounds.origin[0] / horizontalDistance;
    const double y = -bounds.origin[1] / horizontalDistance;
    // Columns are local X, Y = Z cross X, and Z expressed in body coordinates.
    bounds.rotation = cv::Matx33d(x, -y, 0.0,
                                  y,  x, 0.0,
                                0.0, 0.0, 1.0);
    std::vector<cv::Vec3d> localPoints;
    localPoints.reserve(points.size());
    for (const auto& point : points)
        localPoints.push_back(bounds.rotation.t() * (point - bounds.origin));
    bounds.local_bounds = axisAlignedBounds(localPoints);
    return bounds;
}

LidarLocalizer::LidarLocalizer(const EuclideanClusterConfig& config) : config_(config)
{
    if (!std::isfinite(config_.cluster_tolerance) || config_.cluster_tolerance <= 0.0 ||
        config_.min_cluster_size == 0 || config_.max_cluster_size < config_.min_cluster_size ||
        config_.max_cluster_size > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        !std::isfinite(config_.max_box_length) || config_.max_box_length <= 0.0 ||
        !std::isfinite(config_.max_box_width) || config_.max_box_width <= 0.0 ||
        !std::isfinite(config_.max_box_height) || config_.max_box_height <= 0.0)
    {
        throw std::invalid_argument("invalid Euclidean cluster configuration");
    }
}

std::vector<LidarLocalizationResult> LidarLocalizer::localizeCandidates(
    const std::vector<cv::Vec3d>& candidate_points,
    const std::vector<std::size_t>& source_offsets,
    const std::vector<std::size_t>& target_point_indices) const
{
    if (source_offsets.size() != candidate_points.size())
    {
        throw std::invalid_argument("candidate points and source offsets must have equal size");
    }
    std::vector<LidarLocalizationResult> result;
    if (target_point_indices.empty()) return result;

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    std::vector<std::size_t> localToCandidate;
    cloud->points.reserve(target_point_indices.size());
    localToCandidate.reserve(target_point_indices.size());
    for (const std::size_t candidateIndex : target_point_indices)
    {
        if (candidateIndex >= candidate_points.size())
        {
            throw std::out_of_range("target point index is outside the candidate point array");
        }
        const cv::Vec3d& point = candidate_points[candidateIndex];
        const float x = static_cast<float>(point[0]);
        const float y = static_cast<float>(point[1]);
        const float z = static_cast<float>(point[2]);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        cloud->points.emplace_back(x, y, z);
        localToCandidate.push_back(candidateIndex);
    }
    if (cloud->points.empty()) return result;
    cloud->width = static_cast<std::uint32_t>(cloud->points.size());
    cloud->height = 1;
    cloud->is_dense = true;

    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
    tree->setInputCloud(cloud);
    pcl::EuclideanClusterExtraction<pcl::PointXYZ> extraction;
    extraction.setClusterTolerance(config_.cluster_tolerance);
    extraction.setMinClusterSize(static_cast<int>(config_.min_cluster_size));
    extraction.setMaxClusterSize(static_cast<int>(config_.max_cluster_size));
    extraction.setSearchMethod(tree);
    extraction.setInputCloud(cloud);

    std::vector<pcl::PointIndices> clusters;
    extraction.extract(clusters);
    struct RankedCluster
    {
        double distance;
        std::size_t first_offset;
        LidarLocalizationResult localization;
    };
    std::vector<RankedCluster> candidates;
    for (const auto& cluster : clusters)
    {
        std::vector<cv::Vec3d> clusterPoints;
        clusterPoints.reserve(cluster.indices.size());
        std::size_t firstOffset = std::numeric_limits<std::size_t>::max();
        for (const int localIndex : cluster.indices)
        {
            const std::size_t candidateIndex = localToCandidate.at(localIndex);
            clusterPoints.push_back(candidate_points[candidateIndex]);
            firstOffset = std::min(firstOffset, source_offsets[candidateIndex]);
        }

        OrientedBounds bounds;
        try
        {
            bounds = sensorFacingBounds(clusterPoints);
        }
        catch (const std::domain_error&)
        {
            // 水平方向为零，无法定义包围框；跳过该簇，继续检查其他候选簇。
            continue;
        }
        const cv::Vec3d extent = bounds.local_bounds.maximum - bounds.local_bounds.minimum;
        // 长沿局部 Y，宽沿局部 X，高沿局部 Z；仅超过上限的簇被剔除。
        if (extent[1] > config_.max_box_length || extent[0] > config_.max_box_width ||
            extent[2] > config_.max_box_height)
        {
            continue;
        }

        LidarLocalizationResult candidate;
        candidate.valid = true;
        candidate.centroid_body = bounds.origin;
        candidate.bounds_body = bounds;
        candidate.cluster_point_indices.reserve(cluster.indices.size());
        for (const int localIndex : cluster.indices)
            candidate.cluster_point_indices.push_back(localToCandidate.at(localIndex));
        std::sort(candidate.cluster_point_indices.begin(), candidate.cluster_point_indices.end());

        // 保留全部合格簇；最近簇仅作为新轨迹或无世界状态轨迹的初始化候选。
        const double distance = std::hypot(std::hypot(bounds.origin[0], bounds.origin[1]), bounds.origin[2]);
        candidates.push_back(RankedCluster{distance, firstOffset, std::move(candidate)});
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const RankedCluster& a, const RankedCluster& b) {
        return a.distance < b.distance || (a.distance == b.distance && a.first_offset < b.first_offset);
    });
    result.reserve(candidates.size());
    for (auto& candidate : candidates) result.push_back(std::move(candidate.localization));
    return result;
}

LidarLocalizationResult LidarLocalizer::localize(
    const std::vector<cv::Vec3d>& candidate_points,
    const std::vector<std::size_t>& source_offsets,
    const std::vector<std::size_t>& target_point_indices) const
{
    auto candidates = localizeCandidates(candidate_points, source_offsets, target_point_indices);
    return candidates.empty() ? LidarLocalizationResult{} : std::move(candidates.front());
}
}  // namespace ros_yolo
