#pragma once

#include "ros_yolo/camera_geometry.h"

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ros_yolo
{

struct ByteTrack3DConfig
{
    double track_high_threshold = 0.60;
    double track_low_threshold = 0.10;
    double new_track_threshold = 0.60;
    int track_buffer = 30;
    // Negative values derive seconds-based expiry from track_buffer. The node
    // supplies explicit values when running from ROS sensor timestamps.
    double track_buffer_seconds = -1.0;
    double world_measurement_timeout_seconds = -1.0;
    double match_threshold = 0.80;
    bool fuse_score = true;
    // Expose allocated IDs for current new tracks before temporal confirmation.
    bool return_unconfirmed_tracks = false;
    bool record_diagnostics = false;

    double measurement_std = 0.30;
    double acceleration_std = 0.10;
    double initial_velocity_std = 1.00;
    double image_acceleration_std = 0.01;
    double aspect_acceleration_std = 0.1;
    double initial_image_velocity_scale = 0.0625;
    double world_weight = 1.0;
    double world_gate = 3.0;  // Euclidean world-XY gate in metres.
    double size_measurement_std = 0.15;  // metres
    double size_process_std = 0.05;      // metres / sqrt(second)
};

struct OrientedBounds;

struct ByteTrack3DBox
{
    cv::Vec3d center{0, 0, 0};  // World XYZ, metres.
    cv::Vec3d extent{0, 0, 0};  // Sensor-facing local X (radial), Y (transverse), Z.
};

struct ByteTrack3DFrame
{
    CameraTransform world_from_body;
    CameraTransform rgb_from_body;
    cv::Matx33d intrinsics = cv::Matx33d::eye();  // Undistorted RGB.
    cv::Size image_size;  // Empty disables projection for legacy callers.

    ByteTrack3DBox worldBox(const OrientedBounds& bounds) const;
    cv::Rect2d project(const ByteTrack3DBox& box) const;
};

// Independent of the detector and ROS messages. box is (left, top, width, height)
// in pixels. position is optional fixed-reference world-plane XY in meters;
// either non-finite component makes the entire observation missing.
struct ByteTrack3DDetection
{
    cv::Rect2d box;
    double score = 0.0;
    int class_id = 0;
    cv::Point2d position{std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::quiet_NaN()};
    // Optional world-XY cluster centroids, ordered by increasing distance to the
    // body origin before the world transform. Nonempty candidates take precedence
    // over position. Each coordinate must be finite. New/unlocalized tracks use
    // the first candidate; localized tracks select independently for each pair.
    std::vector<cv::Point2d> candidate_positions;
    // Full boxes take precedence over XY inputs, with the same nearest-first order.
    std::vector<ByteTrack3DBox> candidate_boxes;
};

struct ByteTrack3DResult
{
    cv::Rect2d box;
    int track_id = 0;
    double score = 0.0;
    int class_id = 0;
    std::size_t detection_index = 0;
    cv::Point2d position{std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::quiet_NaN()};
    // World-plane velocity in meters per second; NaN when world state is unavailable.
    cv::Point2d velocity{std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::quiet_NaN()};
    // Index into this frame's candidate_boxes or candidate_positions. max() means no
    // candidate was consumed (missing observation or legacy position input).
    std::size_t selected_candidate_index = std::numeric_limits<std::size_t>::max();

    bool has_world_box = false;
    ByteTrack3DBox world_box;  // Posterior, or prediction if this frame has no box.

    // Python column order: x1,y1,x2,y2,track_id,score,class_id,detection_index,X,Y.
    std::array<double, 10> toArray() const;
};

// Copies made after prediction and before any observation update.
struct ByteTrack3DPrediction
{
    int track_id = 0;
    std::string state;
    cv::Rect2d image_box;  // Actual association box, in current RGB pixels.
    bool image_box_from_world = false;
    bool has_world_xy = false;
    bool has_world_box = false;
    ByteTrack3DBox world_box;  // Only XY is valid when has_world_box is false.
    cv::Vec3d velocity{0, 0, 0};
};

struct ByteTrack3DPairDiagnostic
{
    int stage = 0;
    int track_id = 0;
    std::size_t detection_index = 0;
    std::size_t candidate_index = std::numeric_limits<std::size_t>::max();
    bool uses_world_distance = false;
    double distance = std::numeric_limits<double>::quiet_NaN();
    double overlap = 0.0;
    double cost = 0.0;
    double assignment_threshold = 0.0;
    bool gate_rejected = false;
    bool matched = false;
};

struct ByteTrack3DDecision
{
    std::size_t detection_index = 0;
    int track_id = 0;  // Zero means no track was assigned.
    int stage = 0;
    std::string action = "unassigned";  // matched, reactivated, created, unassigned.
    std::size_t candidate_index = std::numeric_limits<std::size_t>::max();
    bool returned = false;  // False if suppressed by confirmation or deduplication.
};

struct ByteTrack3DDiagnostics
{
    int frame_id = 0;
    double timestamp_seconds = 0.0;
    double world_weight = 0.0;
    double world_gate = 0.0;
    std::vector<ByteTrack3DPrediction> predictions;
    std::vector<ByteTrack3DPairDiagnostic> pairs;
    std::vector<ByteTrack3DDecision> decisions;
    std::vector<int> removed_ids;
};

class BYTETracker3D
{
public:
    explicit BYTETracker3D(const ByteTrack3DConfig& config = ByteTrack3DConfig());
    ~BYTETracker3D();

    BYTETracker3D(const BYTETracker3D&) = delete;
    BYTETracker3D& operator=(const BYTETracker3D&) = delete;

    // Compatibility wrapper: advances one synthetic second per call.
    std::vector<ByteTrack3DResult> update(const std::vector<ByteTrack3DDetection>& detections);
    // Call once per sensor timestamp, including update({}, timestamp) for empty
    // frames. Velocities are per second. Invalid input throws std::invalid_argument
    // before advancing any state. Non-positive image box extents are silently dropped.
    // Currently matched tracks are returned in track-pool order. By default only
    // confirmed tracks are returned; return_unconfirmed_tracks also exposes new tracks.
    // detection_index is the original zero-based row in detections.
    // This stateful object is intended for use from a single thread.
    std::vector<ByteTrack3DResult> update(const std::vector<ByteTrack3DDetection>& detections,
                                          double timestamp_seconds);
    std::vector<ByteTrack3DResult> update(const std::vector<ByteTrack3DDetection>& detections,
                                          double timestamp_seconds, const ByteTrack3DFrame& frame);
    // Clear image/world trajectories and restart this instance's IDs at 1.
    void reset();
    int frameId() const;
    std::vector<int> removedTrackIds() const;  // Removed in the latest update only.
    const ByteTrack3DDiagnostics& diagnostics() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ros_yolo
