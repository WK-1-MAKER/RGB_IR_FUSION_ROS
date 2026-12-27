#pragma once

#include "ros_yolo/byte_tracker_3d.h"

#include <set>
#include <string>

namespace ros_yolo
{
// Called only by the processing thread. Each instance creates a fresh session.
class TrackerRecorder
{
public:
    explicit TrackerRecorder(const std::string& root);
    const std::string& sessionPath() const { return session_path_; }
    // Save one composite PNG, with the original published image on the left.
    // Empty detection frames update the ID history without creating files.
    void save(const cv::Mat& annotated, const std::string& anchor_stamp,
              const std::string& rgb_stamp, const ByteTrack3DDiagnostics& diagnostics,
              const std::vector<ByteTrack3DDetection>& detections,
              const std::vector<ByteTrack3DResult>& results, const ByteTrack3DFrame& frame);

private:
    void startSession();
    std::string root_, session_path_;
    std::set<int> known_ids_;
    int last_frame_ = 0;
};
}  // namespace ros_yolo
