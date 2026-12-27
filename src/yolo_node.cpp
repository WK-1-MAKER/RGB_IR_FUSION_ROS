#include "ros_yolo/yolo_node.h"
#include "ros_yolo/frustum_filter.h"
#include "ros_yolo/camera_geometry.h"

#include <visualization_msgs/MarkerArray.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ros_yolo
{
namespace
{
cv::Matx33d matx33FromVector(const std::vector<double>& values)
{
    if (values.size() != 9)
    {
        throw std::runtime_error("Camera matrix must contain exactly 9 values.");
    }

    return cv::Matx33d(values[0], values[1], values[2],
                      values[3], values[4], values[5],
                      values[6], values[7], values[8]);
}

cv::Vec3d vec3FromVector(const std::vector<double>& values)
{
    if (values.size() != 3)
    {
        throw std::runtime_error("Camera translation must contain exactly 3 values.");
    }

    return cv::Vec3d(values[0], values[1], values[2]);
}

cv::Mat distortionFromVector(const std::vector<double>& values)
{
    if (values.size() != 5)
    {
        throw std::runtime_error("Camera distortion must contain exactly 5 values.");
    }

    return (cv::Mat_<double>(1, 5) << values[0], values[1], values[2], values[3], values[4]);
}

}  // namespace

YoloNode::BodyPose YoloNode::poseFromOdometry(const nav_msgs::Odometry& message)
{
    const auto& p = message.pose.pose.position;
    const auto& o = message.pose.pose.orientation;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
        !std::isfinite(o.x) || !std::isfinite(o.y) || !std::isfinite(o.z) || !std::isfinite(o.w))
        throw std::invalid_argument("odometry pose contains a non-finite value");
    Eigen::Quaterniond q(o.w, o.x, o.y, o.z);
    if (!std::isfinite(q.norm()) || q.norm() <= 1e-12)
        throw std::invalid_argument("odometry orientation has zero norm");
    q.normalize();
    const Eigen::Matrix3d matrix = q.toRotationMatrix();
    BodyPose pose;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col) pose.rotation(row, col) = matrix(row, col);
    pose.translation = cv::Vec3d(p.x, p.y, p.z);
    return pose;
}

YoloNode::YoloNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
    : nh_(nh), pnh_(pnh), it_(nh_)
{
    pnh_.param<std::string>("model_path", modelPath_, "");
    pnh_.param<std::string>("class_names_path", classNamesPath_, "");
    pnh_.param<std::string>("rgb_topic", rgbTopic_, "/camera/color/image_raw");
    pnh_.param<std::string>("ir_topic", irTopic_, "/pub_ir");
    pnh_.param<std::string>("output_topic", outputTopic_, "/two_stream/image_annotated");
    pnh_.param<std::string>("lidar_topic", lidarTopic_, "/fusion/points");
    pnh_.param<std::string>("odometry_topic", odometryTopic_, "/Odometry");
    pnh_.param<std::string>("filtered_point_cloud_topic",
                            filteredPointCloudTopic_,
                            "/fusion/points_filtered");
    pnh_.param<std::string>("plane_filtered_point_cloud_topic",
                            planeFilteredPointCloudTopic_,
                            "/fusion/points_plane_filtered");
    pnh_.param<std::string>("cluster_bounding_boxes_topic",
                            clusterBoundingBoxesTopic_,
                            "/fusion/cluster_boxes");
    int syncQueueSize = 10;
    pnh_.param<int>("sync_queue_size", syncQueueSize, 10);
    if (syncQueueSize < 1)
        throw std::runtime_error("sync_queue_size must be positive.");
    syncQueueSize_ = static_cast<std::size_t>(syncQueueSize);

    pnh_.param<bool>("use_gpu", useGPU_, true);
    pnh_.param<bool>("show_window", showWindow_, false);
    pnh_.param<bool>("triangulate", triangulate_, true);
    pnh_.param<bool>("camera_only", cameraOnly_, false);

    pnh_.param<double>("conf_threshold", confThreshold_, 0.30);
    pnh_.param<double>("iou_threshold", iouThreshold_, 0.40);
    pnh_.param<double>("cluster_tolerance", clusterTolerance_, 0.5);
    pnh_.param<int>("cluster_min_size", clusterMinSize_, 3);
    pnh_.param<int>("cluster_max_size", clusterMaxSize_, 100000);
    pnh_.param<double>("track_buffer_seconds", trackBufferSeconds_, 1.0);
    pnh_.param<double>("world_measurement_timeout_seconds", worldMeasurementTimeoutSeconds_, 1.0);
    if (!std::isfinite(clusterTolerance_) || clusterTolerance_ <= 0.0 ||
        clusterMinSize_ < 1 || clusterMaxSize_ < clusterMinSize_ ||
        !std::isfinite(trackBufferSeconds_) || trackBufferSeconds_ <= 0.0 ||
        !std::isfinite(worldMeasurementTimeoutSeconds_) || worldMeasurementTimeoutSeconds_ <= 0.0)
    {
        throw std::runtime_error("invalid localization/tracking parameters");
    }
    EuclideanClusterConfig clusterConfig;
    clusterConfig.cluster_tolerance = clusterTolerance_;
    clusterConfig.min_cluster_size = static_cast<std::size_t>(clusterMinSize_);
    clusterConfig.max_cluster_size = static_cast<std::size_t>(clusterMaxSize_);
    std::string bboxSizeConfigPath;
    pnh_.param<std::string>("bbox_size_config", bboxSizeConfigPath, "");
    if (bboxSizeConfigPath.empty())
        throw std::runtime_error("bbox_size_config must point to config/bbox_size.yaml");
    const YAML::Node bboxSizeConfig = YAML::LoadFile(bboxSizeConfigPath);
    if (!bboxSizeConfig["cluster_max_box_length"] ||
        !bboxSizeConfig["cluster_max_box_width"] ||
        !bboxSizeConfig["cluster_max_box_height"])
    {
        throw std::runtime_error("bbox_size_config requires cluster_max_box_length, "
                                 "cluster_max_box_width, and cluster_max_box_height");
    }
    clusterConfig.max_box_length = bboxSizeConfig["cluster_max_box_length"].as<double>();
    clusterConfig.max_box_width = bboxSizeConfig["cluster_max_box_width"].as<double>();
    clusterConfig.max_box_height = bboxSizeConfig["cluster_max_box_height"].as<double>();
    lidarLocalizer_ = std::make_unique<LidarLocalizer>(clusterConfig);
    pnh_.param<bool>("plane_filter_enabled", planeFilterConfig_.enabled, true);
    pnh_.param<double>("plane_distance_threshold", planeFilterConfig_.distance_threshold, 0.03);
    pnh_.param<double>("plane_angle_tolerance_deg", planeFilterConfig_.angle_tolerance_deg, 15.0);
    pnh_.param<int>("plane_max_iterations", planeFilterConfig_.max_iterations, 100);
    pnh_.param<int>("plane_max_planes_per_direction", planeFilterConfig_.max_planes_per_direction, 4);
    pnh_.param<int>("plane_min_inliers", planeFilterConfig_.min_inliers, 100);
    pnh_.param<double>("plane_component_tolerance", planeFilterConfig_.component_tolerance, 0.5);
    pnh_.param<double>("plane_ground_max_z", planeFilterConfig_.ground_max_z, -0.3);
    pnh_.param<double>("plane_ceiling_min_z", planeFilterConfig_.ceiling_min_z, 1.5);
    pnh_.param<double>("plane_ground_min_span", planeFilterConfig_.ground_min_span, 2.0);
    pnh_.param<double>("plane_ground_min_area", planeFilterConfig_.ground_min_area, 4.0);
    pnh_.param<double>("plane_wall_min_width", planeFilterConfig_.wall_min_width, 2.0);
    pnh_.param<double>("plane_wall_min_height", planeFilterConfig_.wall_min_height, 1.5);
    pnh_.param<double>("plane_wall_min_area", planeFilterConfig_.wall_min_area, 3.0);
    validatePlaneFilterConfig(planeFilterConfig_);
    ByteTrack3DConfig trackerConfig;
    pnh_.param<bool>("save_tracker", trackerConfig.record_diagnostics, false);
    if (trackerConfig.record_diagnostics)
    {
        std::string savePath;
        pnh_.param<std::string>("sace_tracker_path", savePath, "");
        trackerRecorder_ = std::make_unique<TrackerRecorder>(savePath);
        ROS_INFO_STREAM("Tracker records will be saved in " << trackerRecorder_->sessionPath());
    }
    pnh_.param<double>("world_weight", trackerConfig.world_weight, trackerConfig.world_weight);
    pnh_.param<double>("size_measurement_std", trackerConfig.size_measurement_std, trackerConfig.size_measurement_std);
    pnh_.param<double>("size_process_std", trackerConfig.size_process_std, trackerConfig.size_process_std);
    trackerConfig.track_buffer_seconds = trackBufferSeconds_;
    trackerConfig.world_measurement_timeout_seconds = worldMeasurementTimeoutSeconds_;
    trackerConfig.return_unconfirmed_tracks = true;
    tracker_ = std::make_unique<BYTETracker3D>(trackerConfig);

    pnh_.param<std::string>("config_path", config_path_, "");
    pnh_.param<std::string>("model_dir", model_dir_, "");

    configs_ = std::make_unique<Configs>(config_path_, model_dir_);
    loadCameraCalibration();
    compute_H();
    stereoLocalizer_ = std::make_unique<StereoLocalizer>(kRgb_, kIr_, rIrRgb_, tIrRgb_, rBodyRgb_, tBodyRgb_);

    int inputWidth = 640;
    int inputHeight = 640;
    
    pnh_.param<int>("input_width", inputWidth, 640);
    pnh_.param<int>("input_height", inputHeight, 640);

    classNames_ = utils::loadNames(classNamesPath_);
    if (classNames_.empty())
    {
        throw std::runtime_error("Class names file is empty or invalid: " + classNamesPath_);
    }

    detector_ = std::make_unique<YoloDetector>(modelPath_, useGPU_, cv::Size(inputWidth, inputHeight));
    imagePub_ = it_.advertise(outputTopic_, 1);
    if (!cameraOnly_)
    {
        filteredPointCloudPub_ = nh_.advertise<sensor_msgs::PointCloud2>(filteredPointCloudTopic_, 100);
        planeFilteredPointCloudPub_ = nh_.advertise<sensor_msgs::PointCloud2>(planeFilteredPointCloudTopic_, 1);
        frustumRaysPub_ = nh_.advertise<visualization_msgs::MarkerArray>("/fusion/frustum_rays", 1);
        clusterBoundingBoxesPub_ = nh_.advertise<visualization_msgs::MarkerArray>(clusterBoundingBoxesTopic_, 1);
    }

    if (triangulate_)
    {
        superpoint_ = std::make_shared<SuperPoint>(configs_->superpoint_config);
        superpointLightglue_ = std::make_shared<SuperPointLightGlue>(configs_->superpoint_lightglue_config);

        if (!superpoint_->build()) {
            throw std::runtime_error("Failed to build SuperPoint TensorRT engine.");
        }

        if (!superpointLightglue_->build()) {
            throw std::runtime_error("Failed to build SuperPoint-LightGlue TensorRT engine.");
        }
    }

    rgbSub_ = nh_.subscribe(rgbTopic_, static_cast<uint32_t>(syncQueueSize_), &YoloNode::rgbCallback, this);
    irSub_ = nh_.subscribe(irTopic_, static_cast<uint32_t>(syncQueueSize_), &YoloNode::irCallback, this);
    odometrySub_ = nh_.subscribe(odometryTopic_, static_cast<uint32_t>(syncQueueSize_),
                                 &YoloNode::odometryCallback, this);
    if (!cameraOnly_)
        lidarSub_ = nh_.subscribe(lidarTopic_, static_cast<uint32_t>(syncQueueSize_),
                                  &YoloNode::lidarCallback, this);
    ROS_INFO_STREAM("ros_yolo subscribed RGB: " << rgbTopic_);
    ROS_INFO_STREAM("ros_yolo subscribed IR : " << irTopic_);
    ROS_INFO_STREAM("ros_yolo camera_only: " << std::boolalpha << cameraOnly_);
    if (!cameraOnly_)
    {
        ROS_INFO_STREAM("ros_yolo subscribed cloud: " << lidarTopic_);
        ROS_INFO_STREAM("ros_yolo filtered cloud: " << filteredPointCloudTopic_);
        ROS_INFO_STREAM("ros_yolo plane-filtered cloud: " << planeFilteredPointCloudTopic_);
        ROS_INFO_STREAM("ros_yolo cluster boxes: " << clusterBoundingBoxesTopic_ << " (input cloud frame)");
    }
    ROS_INFO_STREAM("ros_yolo output topic  : " << outputTopic_);

    if (!cameraOnly_ && planeFilterConfig_.enabled)
        planeFilterThread_ = std::thread(&YoloNode::planeFilterLoop, this);
    processingThread_ = std::thread(&YoloNode::processingLoop, this);
}

YoloNode::~YoloNode()
{
    rgbSub_.shutdown();
    irSub_.shutdown();
    lidarSub_.shutdown();
    odometrySub_.shutdown();
    {
        std::lock_guard<std::mutex> lock(inputMutex_);
        stopping_ = true;
    }
    inputCondition_.notify_all();
    if (processingThread_.joinable())
    {
        processingThread_.join();
    }
    {
        std::lock_guard<std::mutex> lock(planeFilterMutex_);
        planeFilterStopping_ = true;
    }
    planeFilterCondition_.notify_all();
    if (planeFilterThread_.joinable())
    {
        planeFilterThread_.join();
    }
}

std::shared_future<sensor_msgs::PointCloud2ConstPtr> YoloNode::enqueuePlaneFilter(
    const sensor_msgs::PointCloud2ConstPtr& cloudMsg)
{
    if (!cloudMsg) return {};
    auto promise = std::make_shared<std::promise<sensor_msgs::PointCloud2ConstPtr>>();
    auto result = promise->get_future().share();
    {
        std::lock_guard<std::mutex> lock(planeFilterMutex_);
        if (planeFilterStopping_)
            throw std::runtime_error("plane filter thread is stopping");
        planeFilterQueue_.push_back(PlaneFilterJob{cloudMsg, std::move(promise)});
    }
    planeFilterCondition_.notify_one();
    return result;
}

void YoloNode::planeFilterLoop()
{
    while (true)
    {
        PlaneFilterJob job;
        {
            std::unique_lock<std::mutex> lock(planeFilterMutex_);
            planeFilterCondition_.wait(lock, [this]() {
                return planeFilterStopping_ || !planeFilterQueue_.empty();
            });
            if (planeFilterStopping_ && planeFilterQueue_.empty()) return;
            job = std::move(planeFilterQueue_.front());
            planeFilterQueue_.pop_front();
        }

        try
        {
            sensor_msgs::PointCloud2ConstPtr filtered(
                new sensor_msgs::PointCloud2(filterLargePlanes(*job.cloud, planeFilterConfig_)));
            job.result->set_value(std::move(filtered));
        }
        catch (...)
        {
            job.result->set_exception(std::current_exception());
        }
    }
}

void YoloNode::processingLoop()
{
    while (true)
    {
        nav_msgs::OdometryConstPtr anchor;
        sensor_msgs::ImageConstPtr rgb;
        sensor_msgs::ImageConstPtr ir;
        sensor_msgs::PointCloud2ConstPtr lidar;
        {
            std::unique_lock<std::mutex> lock(inputMutex_);
            inputCondition_.wait(lock, [this]() { return stopping_ || !odometryQueue_.empty(); });
            if (stopping_) return;
            const PendingOdometry pending = odometryQueue_.front();
            odometryQueue_.pop_front();
            const auto matchAfter = pending.receivedAt + std::chrono::milliseconds(90);
            // Release the cache lock while waiting so sensor callbacks can keep filling it.
            inputCondition_.wait_until(lock, matchAfter, [this]() { return stopping_; });
            if (stopping_) return;
            anchor = pending.message;

            const auto nearestWithin = [](const auto& cache,
                                          std::uint64_t referenceNanoseconds,
                                          std::uint64_t maxDeltaNanoseconds) {
                using MessagePtr = typename std::decay<decltype(cache.front())>::type;
                MessagePtr best;
                std::uint64_t bestDelta = std::numeric_limits<std::uint64_t>::max();
                std::uint64_t bestNanoseconds = std::numeric_limits<std::uint64_t>::max();
                for (const auto& candidate : cache)
                {
                    if (candidate->header.stamp.isZero()) continue;
                    const std::uint64_t candidateNanoseconds = candidate->header.stamp.toNSec();
                    const std::uint64_t delta = candidateNanoseconds >= referenceNanoseconds
                        ? candidateNanoseconds - referenceNanoseconds
                        : referenceNanoseconds - candidateNanoseconds;
                    if (delta < bestDelta || (delta == bestDelta && candidateNanoseconds < bestNanoseconds))
                    {
                        best = candidate;
                        bestDelta = delta;
                        bestNanoseconds = candidateNanoseconds;
                    }
                }
                return bestDelta < maxDeltaNanoseconds ? best : MessagePtr();
            };
            if (!anchor->header.stamp.isZero())
            {
                const std::uint64_t anchorNanoseconds = anchor->header.stamp.toNSec();
                rgb = nearestWithin(rgbCache_, anchorNanoseconds, 50000000);
                ir = nearestWithin(irCache_, anchorNanoseconds, 40000000);
                if (!cameraOnly_)
                {
                    lidar = nearestWithin(lidarCache_, anchorNanoseconds, 10000000);
                }
            }
        }

        const ros::Time anchorStamp = anchor->header.stamp;
        if (anchorStamp.isZero())
        {
            ROS_WARN("Skipping Odometry anchor with zero timestamp.");
            continue;
        }
        if (!lastAnchorTimestamp_.isZero())
        {
            if (anchorStamp == lastAnchorTimestamp_)
            {
                ROS_WARN_STREAM("Skipping duplicate Odometry anchor " << anchorStamp << ".");
                continue;
            }
            if (anchorStamp < lastAnchorTimestamp_)
            {
                tracker_->reset();
                ROS_WARN("Odometry timestamp moved backward; starting a new tracking session.");
            }
        }
        lastAnchorTimestamp_ = anchorStamp;
        if (!rgb || !ir || (!cameraOnly_ && !lidar))
        {
            std::ostringstream reason;
            reason << "Skipping Odometry anchor " << anchorStamp << ": no matching";
            bool first = true;
            if (!cameraOnly_ && !lidar)
            {
                reason << " LiDAR (< 10 ms from Odometry)";
                first = false;
            }
            if (!rgb)
            {
                reason << (first ? " " : ", ") << "RGB (< 50 ms from Odometry)";
                first = false;
            }
            if (!ir)
            {
                reason << (first ? " " : ", ") << "IR (< 40 ms from Odometry)";
            }
            reason << " message.";
            ROS_WARN_STREAM(reason.str());
            continue;
        }
        if (anchor->header.frame_id != "camera_init")
        {
            ROS_WARN_STREAM("Skipping Odometry anchor " << anchorStamp << ": frame_id is '"
                            << anchor->header.frame_id << "', expected 'camera_init'.");
            continue;
        }

        BodyPose worldFromBody;
        try
        {
            worldFromBody = poseFromOdometry(*anchor);
        }
        catch (const std::exception& e)
        {
            ROS_WARN_STREAM("Skipping Odometry anchor " << anchorStamp << ": invalid pose: " << e.what());
            continue;
        }

        // 统计实际帧处理耗时，不包含传感器匹配和队列等待。
        const auto processingStartedAt = std::chrono::steady_clock::now();
        try
        {
            std::shared_future<sensor_msgs::PointCloud2ConstPtr> planeFilteredCloud;
            if (planeFilterConfig_.enabled && lidar)
                planeFilteredCloud = enqueuePlaneFilter(lidar);
            processImagePair(rgb, ir, lidar, planeFilteredCloud, anchorStamp, worldFromBody);
        }
        catch (const cv_bridge::Exception& e)
        {
            ROS_ERROR_STREAM("Image conversion failed: " << e.what());
        }
        catch (const cv::Exception& e)
        {
            ROS_ERROR_STREAM("OpenCV processing failed: " << e.what());
        }
        catch (const std::exception& e)
        {
            ROS_ERROR_STREAM("Odometry anchor " << anchorStamp << " processing failed: " << e.what());
        }
        catch (...)
        {
            ROS_ERROR("Frame processing failed with an unknown exception.");
        }
        const auto processingFinishedAt = std::chrono::steady_clock::now();
        const double elapsedMilliseconds =
            std::chrono::duration<double, std::milli>(processingFinishedAt - processingStartedAt).count();
        ROS_INFO_STREAM(" processing time: "
                        << std::fixed << std::setprecision(3) << elapsedMilliseconds << " ms");
    }
}

void YoloNode::loadCameraCalibration()
{
    if (!configs_)
    {
        throw std::runtime_error("Cannot load camera calibration before config is initialized.");
    }

    const CameraCalibrationConfig& cameraConfig = configs_->camera_config;
    kRgb_ = matx33FromVector(cameraConfig.rgb.intrinsic);
    kIr_ = matx33FromVector(cameraConfig.ir.intrinsic);
    distRgb_ = distortionFromVector(cameraConfig.rgb.distortion);
    distIr_ = distortionFromVector(cameraConfig.ir.distortion);

    const CameraTransform rgbLidar(
        matx33FromVector(cameraConfig.rgb.rotation),
        vec3FromVector(cameraConfig.rgb.translation));
    const CameraTransform irRgbCalibration(
        matx33FromVector(cameraConfig.ir.rotation),
        vec3FromVector(cameraConfig.ir.translation));
    const BodyCameraTransforms bodyCameras =
        bodyCameraTransformsFromRgbLidarAndIrRgb(rgbLidar, irRgbCalibration);

    rBodyRgb_ = bodyCameras.bodyRgb.rotation;
    tBodyRgb_ = bodyCameras.bodyRgb.translation;
    rBodyIr_ = bodyCameras.bodyIr.rotation;
    tBodyIr_ = bodyCameras.bodyIr.translation;

    const CameraTransform rgbBody = inverseTransform(bodyCameras.bodyRgb);
    const CameraTransform irBody = inverseTransform(bodyCameras.bodyIr);
    const CameraTransform irRgb = composeTransforms(irBody, bodyCameras.bodyRgb);

    rRgbBody_ = rgbBody.rotation;
    tRgbBody_ = rgbBody.translation;
    rIrBody_ = irBody.rotation;
    tIrBody_ = irBody.translation;
    rIrRgb_ = irRgb.rotation;
    tIrRgb_ = irRgb.translation;

}

cv::Mat YoloNode::toBgrImage(const sensor_msgs::ImageConstPtr& msg)
{
    cv_bridge::CvImageConstPtr cvPtr;
    if (msg->encoding == sensor_msgs::image_encodings::BGR8 || msg->encoding == sensor_msgs::image_encodings::RGB8)
    {
        cvPtr = cv_bridge::toCvShare(msg, "bgr8");
        return cvPtr->image.clone();
    }

    if (msg->encoding == sensor_msgs::image_encodings::MONO8)
    {
        cvPtr = cv_bridge::toCvShare(msg, "mono8");
        cv::Mat bgr;
        cv::cvtColor(cvPtr->image, bgr, cv::COLOR_GRAY2BGR);
        return bgr;
    }

    cvPtr = cv_bridge::toCvShare(msg, "bgr8");
    return cvPtr->image.clone();
}

void YoloNode::compute_H()
{
    const double refDepth = 10.0;
    const cv::Vec3d n(0.0, 0.0, 1.0);
    const cv::Matx33d tOuter(
        tIrRgb_[0] * n[0], tIrRgb_[0] * n[1], tIrRgb_[0] * n[2],
        tIrRgb_[1] * n[0], tIrRgb_[1] * n[1], tIrRgb_[1] * n[2],
        tIrRgb_[2] * n[0], tIrRgb_[2] * n[1], tIrRgb_[2] * n[2]);

    H_ = kIr_ * (rIrRgb_ + tOuter * (1.0 / refDepth)) * kRgb_.inv(cv::DECOMP_SVD);
    // H_ maps RGB image coordinates into IR image coordinates for alignment.
}

void YoloNode::rgbCallback(const sensor_msgs::ImageConstPtr& message)
{
    std::lock_guard<std::mutex> lock(inputMutex_);
    rgbCache_.push_back(message);
    if (rgbCache_.size() > syncQueueSize_)
    {
        rgbCache_.pop_front();
    }
}

void YoloNode::irCallback(const sensor_msgs::ImageConstPtr& message)
{
    std::lock_guard<std::mutex> lock(inputMutex_);
    irCache_.push_back(message);
    if (irCache_.size() > syncQueueSize_)
    {
        irCache_.pop_front();
    }
}

void YoloNode::lidarCallback(const sensor_msgs::PointCloud2ConstPtr& message)
{
    std::lock_guard<std::mutex> lock(inputMutex_);
    lidarCache_.push_back(message);
    if (lidarCache_.size() > syncQueueSize_)
    {
        lidarCache_.pop_front();
    }
}

void YoloNode::odometryCallback(const nav_msgs::OdometryConstPtr& message)
{
    const auto receivedAt = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(inputMutex_);
        odometryQueue_.push_back(PendingOdometry{message, receivedAt});
        if (odometryQueue_.size() > syncQueueSize_)
        {
            odometryQueue_.pop_front();
        }
    }
    inputCondition_.notify_one();
}

BatchedPointCloudResult YoloNode::filterAndPublishPointClouds(
    const std::vector<Detection>& detections,
    const sensor_msgs::PointCloud2ConstPtr& cloudMsg,
    const std::shared_future<sensor_msgs::PointCloud2ConstPtr>& planeFilteredCloud,
    std::vector<BodyFrustum>& frustums)
{
    frustums.assign(detections.size(), BodyFrustum{});
    BatchedPointCloudResult empty;
    empty.target_point_indices.resize(detections.size());
    if (!cloudMsg) return empty;

    // RGB 外参已将射线转到 body 系；与输入点云共用 header，显示长度不影响过滤范围。
    visualization_msgs::MarkerArray markers;
    visualization_msgs::Marker clear;
    clear.header = cloudMsg->header;
    clear.action = visualization_msgs::Marker::DELETEALL;
    markers.markers.push_back(clear);

    try
    {
        for (std::size_t i = 0; i < detections.size(); ++i)
        {
            BodyFrustum frustum{};
            if (buildBodyFrustum(detections[i].box, kRgb_, rBodyRgb_, tBodyRgb_, frustum))
            {
                frustums[i] = frustum;
                visualization_msgs::Marker marker;
                marker.header = clear.header;
                marker.ns = "frustum_rays";
                marker.id = static_cast<int>(markers.markers.size() - 1);
                marker.type = visualization_msgs::Marker::LINE_LIST;
                marker.action = visualization_msgs::Marker::ADD;
                marker.pose.orientation.w = 1.0;
                marker.scale.x = 0.03;
                marker.color.g = 1.0;
                marker.color.a = 1.0;
                marker.lifetime = ros::Duration(0);  // 暂停 rosbag 时保留，下一帧通过 DELETEALL 更新。
                const cv::Vec3d& originBody = frustums[i].origin;
                for (const auto& ray : frustums[i].rays)
                {
                    geometry_msgs::Point start, end;
                    start.x = originBody[0];
                    start.y = originBody[1];
                    start.z = originBody[2];
                    const cv::Vec3d tip = originBody + 30.0 * ray;
                    end.x = tip[0];
                    end.y = tip[1];
                    end.z = tip[2];
                    marker.points.push_back(start);
                    marker.points.push_back(end);
                }
                markers.markers.push_back(marker);
            }
        }
    }
    catch (const std::exception& e)
    {
        ROS_WARN_STREAM_THROTTLE(2.0, "Cannot build body frustums: " << e.what());
    }
    frustumRaysPub_.publish(markers);

    BatchedPointCloudResult result;
    try
    {
        if (planeFilterConfig_.enabled)
        {
            if (!planeFilteredCloud.valid())
                throw std::runtime_error("missing plane-filter result for the current LiDAR frame");
            const sensor_msgs::PointCloud2ConstPtr& cleaned = planeFilteredCloud.get();
            if (!cleaned)
                throw std::runtime_error("plane filter returned an empty message pointer");
            ROS_INFO_STREAM_THROTTLE(2.0, "Global plane filter: "
                << static_cast<std::uint64_t>(cloudMsg->width) * cloudMsg->height
                << " -> " << cleaned->width << " points");
            planeFilteredPointCloudPub_.publish(cleaned);
            result = filterPointCloudBatch(*cleaned, frustums);
        }
        else
        {
            planeFilteredPointCloudPub_.publish(cloudMsg);
            result = filterPointCloudBatch(*cloudMsg, frustums);
        }
        // 每帧只发布并集；空结果也发布，以清除 RViz 中上一帧的点云。
        filteredPointCloudPub_.publish(result.filtered_cloud);
    }
    catch (const std::exception& e)
    {
        ROS_WARN_STREAM_THROTTLE(2.0, "Cannot filter PointCloud2: " << e.what());
        result.target_point_indices.resize(detections.size());
    }
    return result;
}

void YoloNode::processImagePair(const sensor_msgs::ImageConstPtr& rgbMsg,
                                const sensor_msgs::ImageConstPtr& irMsg,
                                const sensor_msgs::PointCloud2ConstPtr& lidarMsg,
                                const std::shared_future<sensor_msgs::PointCloud2ConstPtr>& planeFilteredCloud,
                                const ros::Time& frameStamp,
                                const BodyPose& worldFromBody)
{
    cv::Mat rgbImage = toBgrImage(rgbMsg);
    cv::Mat irImage = toBgrImage(irMsg);

    if (rgbImage.empty())
    {
        ROS_WARN("Received empty RGB image frame.");
        return;
    }

    if (irImage.empty())
    {
        ROS_WARN("Received empty IR image frame.");
        return;
    }

    cv::Mat rgbUndistorted;
    cv::Mat irUndistorted;
    cv::undistort(rgbImage, rgbUndistorted, cv::Mat(kRgb_), distRgb_, cv::Mat(kRgb_));
    cv::undistort(irImage, irUndistorted, cv::Mat(kIr_), distIr_, cv::Mat(kIr_));
    rgbImage = rgbUndistorted;
    irImage = irUndistorted;

    cv::Mat rgbAligned;  //配准后的RGB图像
    cv::warpPerspective(rgbImage,
                        rgbAligned,
                        cv::Mat(H_),
                        irImage.size(),
                        cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT,
                        cv::Scalar(0, 0, 0));

    if (rgbAligned.empty())
    {
        ROS_WARN_THROTTLE(2.0, "RGB-IR alignment failed, skip frame.");
        return;
    }

    try
    {
        stereoLocalizer_->updateRectification(rgbImage.size());
    }
    catch (const cv::Exception& e)
    {
        stereoLocalizer_->disableRectification();
        ROS_WARN_STREAM_THROTTLE(1.0, "Rectification disabled for this frame (OpenCV): " << e.what());
    }
    catch (const std::exception& e)
    {
        stereoLocalizer_->disableRectification();
        ROS_WARN_STREAM_THROTTLE(1.0, "Rectification disabled for this frame: " << e.what());
    }

    std::future<FeatureMatchResult> featureMatchFuture;
    if (triangulate_)
    {
        featureMatchFuture = std::async(std::launch::async, [this, &rgbImage, &irImage]() {
            return extractAndMatchFeatures(rgbImage, irImage);
        });
    }

    std::vector<Detection> detections = detector_->detect(  //目标检测推理
        rgbAligned,
        irImage,
        static_cast<float>(confThreshold_),
        static_cast<float>(iouThreshold_));
    
    // 将检测结果从配准图像坐标系映射回原始RGB图像坐标系，以便后续与特征点匹配和三角测量使用
    // Detection包含类别ID，置信度，边界框坐标信息
    std::vector<Detection> detectionsOnRgb = remapDetectionsToOriginalRgb(detections, rgbImage.size());

    std::vector<BodyFrustum> frustums;
    const BatchedPointCloudResult pointCloud =
        filterAndPublishPointClouds(detectionsOnRgb, lidarMsg, planeFilteredCloud, frustums);

    const ByteTrack3DFrame trackingFrame{worldFromBody, CameraTransform(rRgbBody_, tRgbBody_),
                                         kRgb_, rgbImage.size()};
    std::vector<ByteTrack3DDetection> trackerInput;
    trackerInput.reserve(detectionsOnRgb.size());
    std::vector<OrientedBounds> bodyBounds(detectionsOnRgb.size());
    std::vector<bool> validBodyBounds(detectionsOnRgb.size(), false);
    std::vector<std::vector<LidarLocalizationResult>> localizationCandidates(detectionsOnRgb.size());
    for (std::size_t i = 0; i < detectionsOnRgb.size(); ++i)
    {
        ByteTrack3DDetection detection;
        detection.box = detectionsOnRgb[i].box;
        detection.score = detectionsOnRgb[i].conf;
        detection.class_id = detectionsOnRgb[i].classId;

        if (lidarMsg && i < pointCloud.target_point_indices.size())
        {
            try
            {
                auto candidates = lidarLocalizer_->localizeCandidates(pointCloud.candidate_points,
                                                                      pointCloud.source_offsets,
                                                                      pointCloud.target_point_indices[i]);
                // Keep the original near-to-far order and the same indices for RViz.
                for (const auto& localized : candidates)
                    detection.candidate_boxes.push_back(trackingFrame.worldBox(localized.bounds_body));
                localizationCandidates[i] = std::move(candidates);
                if (!localizationCandidates[i].empty())
                {
                    // 未返回轨迹的检测保持原有最近簇可视化，不赋予跟踪编号。
                    bodyBounds[i] = localizationCandidates[i].front().bounds_body;
                    validBodyBounds[i] = true;
                }
            }
            catch (const std::exception& e)
            {
                ROS_WARN_STREAM_THROTTLE(2.0, "LiDAR localization failed for detection " << i << ": " << e.what());
            }
        }
        trackerInput.push_back(std::move(detection));
    }
    const auto tracked = tracker_->update(trackerInput, frameStamp.toSec(), trackingFrame);
    std::vector<TrackAnnotation> trackAnnotations(detectionsOnRgb.size());
    std::vector<const ByteTrack3DResult*> tracksByDetection(detectionsOnRgb.size(), nullptr);
    for (const auto& track : tracked)
    {
        if (track.detection_index >= trackAnnotations.size()) continue;
        const auto& candidates = localizationCandidates[track.detection_index];
        if (track.selected_candidate_index < candidates.size())
        {
            // 可视化必须与最终匹配实际用于更新轨迹的候选簇一致。
            bodyBounds[track.detection_index] = candidates[track.selected_candidate_index].bounds_body;
            validBodyBounds[track.detection_index] = true;
        }
        tracksByDetection[track.detection_index] = &track;
        auto& annotation = trackAnnotations[track.detection_index];
        annotation.track_id = track.track_id;
        annotation.world_position_valid = std::isfinite(track.position.x) && std::isfinite(track.position.y);
        if (annotation.world_position_valid) annotation.world_position = track.position;
    }
    std::ostringstream trackLog;
    trackLog << std::fixed << std::setprecision(3);
    bool hasTrackedTargets = false;
    for (std::size_t i = 0; i < tracksByDetection.size(); ++i)
    {
        const auto* track = tracksByDetection[i];
        if (!track) continue;

        if (hasTrackedTargets) trackLog << '\n';
        trackLog << "id=" << track->track_id;
        hasTrackedTargets = true;
        if (std::isfinite(track->position.x) && std::isfinite(track->position.y) &&
            std::isfinite(track->velocity.x) && std::isfinite(track->velocity.y))
        {
            trackLog << " X=" << track->position.x << " m Y=" << track->position.y
                     << " m Vx=" << track->velocity.x << " m/s Vy=" << track->velocity.y << " m/s";
        }
        else
        {
            trackLog << " X=NA Y=NA Vx=NA Vy=NA";
        }
    }
    if (hasTrackedTargets) ROS_INFO_STREAM(trackLog.str());
    if (lidarMsg)
        publishClusterBoundingBoxes(bodyBounds, validBodyBounds, trackAnnotations, lidarMsg->header);

    std::vector<cv::Point3f> perDetectionWeightedPoints(
        detectionsOnRgb.size(),
        cv::Point3f(std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN()));

    if (triangulate_)
    {
        FeatureMatchResult featureResult = featureMatchFuture.get();
        auto& rgbFeatures = featureResult.rgbFeatures;
        auto& irFeatures = featureResult.irFeatures;
        auto& rgbScores = featureResult.rgbScores;
        auto& irScores = featureResult.irScores;
        auto& matches = featureResult.matches;
        const std::vector<cv::DMatch> fullImageMatches = matches;

        const double scale_x0 = static_cast<double>(rgbImage.cols) /
                                static_cast<double>(configs_->superpoint_lightglue_config.image_width);
        const double scale_y0 = static_cast<double>(rgbImage.rows) /
                                static_cast<double>(configs_->superpoint_lightglue_config.image_height);
        const double scale_x1 = static_cast<double>(irImage.cols) /
                                static_cast<double>(configs_->superpoint_lightglue_config.image_width);
        const double scale_y1 = static_cast<double>(irImage.rows) /
                                static_cast<double>(configs_->superpoint_lightglue_config.image_height);

        filterMatchesByDetections(rgbFeatures,
                                  irFeatures,
                                  detectionsOnRgb,
                                  detections,
                                  scale_x0,
                                  scale_y0,
                                  scale_x1,
                                  scale_y1,
                                  matches);

    cv::Mat img0_original = rgbImage;
    cv::Mat img1_original = irImage;
    cv::Mat match_image;
    std::vector<cv::KeyPoint> keypoints0, keypoints1;
    for (size_t i = 0; i < rgbFeatures.cols(); ++i) {
        double score = rgbScores(0, i);
        double x = rgbFeatures(0, i) * scale_x0;
        double y = rgbFeatures(1, i) * scale_y0;
        keypoints0.emplace_back(x, y, 8, -1, score);
    }
    for (size_t i = 0; i < irFeatures.cols(); ++i) {
        double score = irScores(0, i);
        double x = irFeatures(0, i) * scale_x1;
        double y = irFeatures(1, i) * scale_y1;
        keypoints1.emplace_back(x, y, 8, -1, score); //特征点大小设置为8，方向和响应暂时不使用，保留原始得分作为响应值
    }

    // Filter matches and localize detections in the stereo module.
    const StereoLocalizationResult localization = stereoLocalizer_->localize(
        keypoints0, keypoints1, matches, detectionsOnRgb);
    matches = localization.filteredMatches;
    perDetectionWeightedPoints = localization.pointsBody;

    if (showWindow_)
    {
        cv::drawMatches(img0_original, keypoints0, img1_original, keypoints1, fullImageMatches, match_image,
                        cv::Scalar(0, 255, 0), cv::Scalar(255, 0, 0), std::vector<char>(),
                        cv::DrawMatchesFlags::DEFAULT);
        cv::imshow("match_image_original_resolution", match_image);
        cv::waitKey(1);
    }
    //----------------------------------------------------------------

    std::vector<std::string> perTargetLogs;
    perTargetLogs.reserve(perDetectionWeightedPoints.size());
    for (size_t i = 0; i < perDetectionWeightedPoints.size(); ++i)
    {
        const cv::Point3f& point = perDetectionWeightedPoints[i];
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
        {
            continue;
        }

        const int classId = detectionsOnRgb[i].classId;
        const std::string className = classId >= 0 && classId < static_cast<int>(classNames_.size())
            ? classNames_[classId]
            : "unknown";
        std::ostringstream oss;
        oss << "class=" << className << ", weighted3d=["
            << point.x << ", " << point.y << ", " << point.z << "]";
        perTargetLogs.push_back(oss.str());
    }
    if (!perTargetLogs.empty())
    {
        std::ostringstream log;
        log << "Frame targets(" << perTargetLogs.size() << "): ";
        for (size_t i = 0; i < perTargetLogs.size(); ++i)
        {
            if (i > 0)
            {
                log << " | ";
            }
            log << perTargetLogs[i];
        }
        ROS_INFO_STREAM(log.str());
    }
    //-------------------------------------------------------------
    }

    utils::visualizeDetection(rgbImage, detectionsOnRgb, classNames_, perDetectionWeightedPoints,
                              trackAnnotations);
    if (showWindow_)
    {
        cv::imshow("two_stream_annotated", rgbImage);
        cv::waitKey(1);
    }
    publishCvImage(rgbImage, rgbMsg->header.stamp);
    if (trackerRecorder_)
    {
        try
        {
            // Save exactly the annotated pixels just published, with both timestamps.
            std::ostringstream anchorStampText, rgbStampText;
            anchorStampText << frameStamp;
            rgbStampText << rgbMsg->header.stamp;
            trackerRecorder_->save(rgbImage, anchorStampText.str(), rgbStampText.str(),
                                   tracker_->diagnostics(), trackerInput, tracked, trackingFrame);
        }
        catch (const std::exception& e)
        {
            ROS_ERROR_STREAM("Failed to save tracker frame " << frameStamp << ": " << e.what());
        }
    }

}

void YoloNode::publishClusterBoundingBoxes(const std::vector<OrientedBounds>& bounds,
                                           const std::vector<bool>& valid,
                                           const std::vector<TrackAnnotation>& tracks,
                                           const std_msgs::Header& cloudHeader)
{
    if (cameraOnly_) return;

    visualization_msgs::MarkerArray markers;
    visualization_msgs::Marker clear;
    clear.header = cloudHeader;
    clear.action = visualization_msgs::Marker::DELETEALL;
    markers.markers.push_back(clear);

    const std::size_t count = std::min(bounds.size(), std::min(valid.size(), tracks.size()));
    for (std::size_t i = 0; i < count; ++i)
    {
        if (!valid[i]) continue;
        const OrientedBounds& box = bounds[i];
        const cv::Vec3d center = box.center();

        visualization_msgs::Marker boxMarker;
        boxMarker.header = clear.header;
        boxMarker.ns = "cluster_boxes";
        boxMarker.id = static_cast<int>(2 * i);
        boxMarker.type = visualization_msgs::Marker::LINE_LIST;
        boxMarker.action = visualization_msgs::Marker::ADD;
        boxMarker.pose.orientation.w = 1.0;
        boxMarker.scale.x = 0.02;  // Line width only; corner coordinates remain exact.
        boxMarker.color.r = 0.1;
        boxMarker.color.g = 0.55;
        boxMarker.color.b = 1.0;
        boxMarker.color.a = 1.0;
        // Connect each corner to its three neighbours, emitting each edge once.
        // Flat clusters retain their exact bounds without expanding the box.
        for (int corner = 0; corner < 8; ++corner)
        {
            for (int axis = 0; axis < 3; ++axis)
            {
                if (corner & (1 << axis)) continue;
                for (const int endpoint : {corner, corner | (1 << axis)})
                {
                    const cv::Vec3d vertex = box.corner(endpoint);
                    geometry_msgs::Point point;
                    point.x = vertex[0];
                    point.y = vertex[1];
                    point.z = vertex[2];
                    boxMarker.points.push_back(point);
                }
            }
        }
        boxMarker.lifetime = ros::Duration(0);
        markers.markers.push_back(boxMarker);

        if (tracks[i].track_id <= 0) continue;
        visualization_msgs::Marker label;
        label.header = clear.header;
        label.ns = "cluster_box_ids";
        label.id = static_cast<int>(2 * i + 1);
        label.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
        label.action = visualization_msgs::Marker::ADD;
        label.pose.position.x = center[0];
        label.pose.position.y = center[1];
        label.pose.position.z = box.corner(4)[2] + 0.25;
        label.pose.orientation.w = 1.0;
        label.scale.z = 0.3;
        label.color.r = 1.0;
        label.color.g = 1.0;
        label.color.b = 1.0;
        label.color.a = 1.0;
        label.text = std::to_string(tracks[i].track_id);
        label.lifetime = ros::Duration(0);
        markers.markers.push_back(label);
    }
    clusterBoundingBoxesPub_.publish(markers);
}

std::vector<Detection> YoloNode::remapDetectionsToOriginalRgb(const std::vector<Detection>& detections,
                                                              const cv::Size& rgbSize) const
{
    std::vector<Detection> remapped;
    remapped.reserve(detections.size());

    // Detections are produced in the IR/aligned image frame, so map their box
    // corners back into the original RGB image frame for feature association.
    const cv::Mat hIrToRgb = cv::Mat(H_.inv(cv::DECOMP_SVD));
    for (const auto& det : detections)
    {
        const cv::Rect& box = det.box;
        if (box.width <= 1 || box.height <= 1)
        {
            continue;
        }

        std::vector<cv::Point2f> corners(4);
        corners[0] = cv::Point2f(static_cast<float>(box.x), static_cast<float>(box.y));
        corners[1] = cv::Point2f(static_cast<float>(box.x + box.width), static_cast<float>(box.y));
        corners[2] = cv::Point2f(static_cast<float>(box.x + box.width), static_cast<float>(box.y + box.height));
        corners[3] = cv::Point2f(static_cast<float>(box.x), static_cast<float>(box.y + box.height));

        std::vector<cv::Point2f> mappedCorners;
        cv::perspectiveTransform(corners, mappedCorners, hIrToRgb);

        cv::Rect mappedBox = cv::boundingRect(mappedCorners);
        const cv::Rect imageRect(0, 0, rgbSize.width, rgbSize.height);
        mappedBox &= imageRect;
        if (mappedBox.width <= 1 || mappedBox.height <= 1)
        {
            continue;
        }

        Detection mappedDet;
        mappedDet.box = mappedBox;
        mappedDet.conf = det.conf;
        mappedDet.classId = det.classId;
        remapped.emplace_back(mappedDet);
    }

    return remapped;
}

YoloNode::FeatureMatchResult YoloNode::extractAndMatchFeatures(const cv::Mat& rgbImage,
                                                               const cv::Mat& irImage)
{
    const int width = configs_->superpoint_lightglue_config.image_width;
    const int height = configs_->superpoint_lightglue_config.image_height;
    cv::Mat rgbGray, irGray;
    if (rgbImage.channels() == 3)
    {
        cv::cvtColor(rgbImage, rgbGray, cv::COLOR_BGR2GRAY);
    }
    else
    {
        rgbGray = rgbImage;
    }
    if (irImage.channels() == 3)
    {
        cv::cvtColor(irImage, irGray, cv::COLOR_BGR2GRAY);
    }
    else
    {
        irGray = irImage;
    }

    cv::Mat rgbInfer, irInfer;
    cv::resize(rgbGray, rgbInfer, cv::Size(width, height));
    cv::resize(irGray, irInfer, cv::Size(width, height));

    FeatureMatchResult result;
    if (!superpoint_->infer(rgbInfer, result.rgbFeatures, result.rgbScores) ||
        !superpoint_->infer(irInfer, result.irFeatures, result.irScores))
    {
        return FeatureMatchResult{};
    }
    if (result.rgbFeatures.cols() > 0 && result.irFeatures.cols() > 0)
    {
        superpointLightglue_->matching_points(result.rgbFeatures, result.irFeatures, result.matches);
    }
    return result;
}

void YoloNode::filterMatchesByDetections(
    const Eigen::Matrix<double, 258, Eigen::Dynamic>& rgbFeatures,
    const Eigen::Matrix<double, 258, Eigen::Dynamic>& irFeatures,
    const std::vector<Detection>& rgbDetections,
    const std::vector<Detection>& irDetections,
    double rgbScaleX,
    double rgbScaleY,
    double irScaleX,
    double irScaleY,
    std::vector<cv::DMatch>& matches) const
{
    const auto insideAnyDetection = [](const Eigen::Matrix<double, 258, Eigen::Dynamic>& features,
                                       int featureIndex,
                                       double scaleX,
                                       double scaleY,
                                       const std::vector<Detection>& detections) {
        if (featureIndex < 0 || featureIndex >= features.cols()) return false;
        const cv::Point point(
            static_cast<int>(std::lround(features(0, featureIndex) * scaleX)),
            static_cast<int>(std::lround(features(1, featureIndex) * scaleY)));
        for (const auto& detection : detections)
        {
            if (detection.box.contains(point)) return true;
        }
        return false;
    };

    matches.erase(std::remove_if(matches.begin(), matches.end(),
                                 [&](const cv::DMatch& match) {
                                     return !insideAnyDetection(rgbFeatures, match.queryIdx,
                                                                rgbScaleX, rgbScaleY, rgbDetections) ||
                                            !insideAnyDetection(irFeatures, match.trainIdx,
                                                                irScaleX, irScaleY, irDetections);
                                 }),
                  matches.end());
}

void YoloNode::publishCvImage(const cv::Mat& image, const ros::Time& stamp)
{
    std_msgs::Header header;
    header.stamp = stamp;
    sensor_msgs::ImagePtr outMsg = cv_bridge::CvImage(header, "bgr8", image).toImageMsg();
    imagePub_.publish(outMsg);
}
}  // namespace ros_yolo
