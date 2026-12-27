#include "ros_yolo/tracker_recorder.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace ros_yolo
{
namespace
{
void makeDirectories(const std::string& path)
{
    if (path.empty()) throw std::invalid_argument("sace_tracker_path must not be empty");
    for (std::size_t end = 1; end <= path.size(); ++end)
    {
        if (end != path.size() && path[end] != '/') continue;
        const auto part = path.substr(0, end);
        if (::mkdir(part.c_str(), 0755) != 0 && errno != EEXIST)
            throw std::runtime_error("Cannot create " + part + ": " + std::strerror(errno));
        struct stat info;
        if (::stat(part.c_str(), &info) != 0 || !S_ISDIR(info.st_mode))
            throw std::runtime_error("Not a directory: " + part);
    }
}

std::string value(double number)
{
    if (!std::isfinite(number)) return "NA";
    std::ostringstream text;
    text << std::fixed << std::setprecision(4) << number;
    return text.str();
}

std::string candidateIndex(std::size_t index)
{
    return index == std::numeric_limits<std::size_t>::max() ? "none" : std::to_string(index);
}

std::string boxText(const cv::Rect2d& box)
{
    return "[" + value(box.x) + ", " + value(box.y) + ", " + value(box.width) + ", " + value(box.height) + "]";
}

std::string vectorText(const cv::Vec3d& vector, bool xyValid = true, bool zValid = true)
{
    return "[" + (xyValid ? value(vector[0]) : "NA") + ", " +
           (xyValid ? value(vector[1]) : "NA") + ", " +
           (xyValid && zValid ? value(vector[2]) : "NA") + "]";
}

struct TextLine
{
    std::string text;
    cv::Scalar color;
};

constexpr int panelWidth = 1180;
constexpr int margin = 16;
constexpr int lineHeight = 22;
constexpr double fontScale = 0.48;
const cv::Scalar normal(220, 220, 220), heading(255, 215, 90), winner(110, 235, 140), rejected(110, 150, 255);

// Wrap using the rendered pixel width, preserving every field even with many IDs.
void append(std::vector<TextLine>& lines, std::string text, const cv::Scalar& color = normal)
{
    do
    {
        std::size_t end = text.size();
        int baseline;
        while (end > 1 && cv::getTextSize(text.substr(0, end), cv::FONT_HERSHEY_SIMPLEX,
                                        fontScale, 1, &baseline).width > panelWidth - margin * 2)
            --end;
        lines.push_back({text.substr(0, end), color});
        text.erase(0, end);
    } while (!text.empty());
}
}  // namespace

TrackerRecorder::TrackerRecorder(const std::string& root) : root_(root)
{
    makeDirectories(root_);
    startSession();
}

void TrackerRecorder::startSession()
{
    std::string pattern = root_ + "/session_XXXXXX";
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    const char* created = ::mkdtemp(buffer.data());
    if (!created) throw std::runtime_error("Cannot create tracker session: " + std::string(std::strerror(errno)));
    session_path_ = created;
    known_ids_.clear();
    last_frame_ = 0;
    std::ofstream readme(session_path_ + "/README.txt");
    readme.exceptions(std::ios::failbit | std::ios::badbit);
    readme <<
        "每个有检测的处理帧保存一张 frame_帧号_锚点时间戳.png 合成大图。\n"
        "左上角为 image_annotated 发布的原始像素，保持原始分辨率，无损 PNG。\n"
        "右侧为跟踪信息。内容较多时画布自动增高，所有字段都会保留。\n"
        "anchor 是跟踪时刻，RGB 是发布图像时间戳，二者可能不同。\n"
        "Predictions 为关联前预测到当前时刻的活跃/Lost/未确认轨迹。\n"
        "XYZ/velocity/extent 使用世界坐标、米和米每秒。XY-only 的 Z 为 NA。\n"
        "image xywh 是实际参与 IoU 的当前 RGB 预测框，单位为像素。\n"
        "source=world projection 为三维框重投影，source=image filter 为像素滤波。\n"
        "Known IDs 包括已经移除的历史 ID，只有仍保留的轨迹有当前预测。\n"
        "Detections 包含检测框、所有候选簇以及最终轨迹 ID。索引从 0 开始。\n"
        "action 为 matched/reactivated/created/unassigned，returned 表示最终是否输出。\n"
        "posterior 为更新后的世界位置和尺寸，区别于关联前的 Predictions。\n"
        "Pairs 为各阶段实际计算的逐轨迹/逐检测代价。MATCH 为关联赢家。\n"
        "stage 1 为 confirmed+Lost 对高分检测，2 为剩余活跃轨迹对低分检测，\n"
        "stage 3 为未确认轨迹对剩余高分检测。新建轨迹的 stage 为 0。\n"
        "dXY 为欧氏距离，NA 表示二维回退或无效值。GATE REJECT 表示超出空间门控。\n"
        "cost=NA 表示不可行代价，candidate=none 表示未消费候选簇。\n"
        "空检测帧仍更新跟踪器和历史 ID，但不保存图像。\n"
        "节点重启或跟踪时钟回退重置时会创建独立 session，避免覆盖和 ID 混淆。\n";
    readme.close();
}

void TrackerRecorder::save(const cv::Mat& annotated, const std::string& anchor_stamp,
                           const std::string& rgb_stamp, const ByteTrack3DDiagnostics& trace,
                           const std::vector<ByteTrack3DDetection>& detections,
                           const std::vector<ByteTrack3DResult>& results, const ByteTrack3DFrame& frame)
{
    if (trace.frame_id <= 0 || trace.decisions.size() != detections.size())
        throw std::invalid_argument("Tracker diagnostics do not match detections");
    if (trace.frame_id <= last_frame_) startSession();
    last_frame_ = trace.frame_id;
    auto frameKnownIds = known_ids_;
    for (const auto& prediction : trace.predictions) frameKnownIds.insert(prediction.track_id);
    for (const auto& decision : trace.decisions) if (decision.track_id) frameKnownIds.insert(decision.track_id);
    for (const auto id : trace.removed_ids) frameKnownIds.insert(id);
    if (detections.empty())
    {
        known_ids_ = std::move(frameKnownIds);
        return;
    }
    if (annotated.empty() || annotated.type() != CV_8UC3)
        throw std::invalid_argument("Tracker image must be nonempty BGR8");

    std::vector<TextLine> lines;
    append(lines, "FRAME " + std::to_string(trace.frame_id) + "   anchor=" + anchor_stamp, heading);
    append(lines, "RGB=" + rgb_stamp + "   world_weight=" + value(trace.world_weight) +
                  "   gate=" + value(trace.world_gate) + " m");
    append(lines, "World XYZ in m | velocity in m/s | image boxes [x,y,width,height] in px");
    append(lines, "Body origin in world=" + vectorText(frame.world_from_body.translation));
    std::string ids = "Known IDs (including retired):";
    for (int id : frameKnownIds) ids += " " + std::to_string(id);
    append(lines, ids);
    ids = "Removed this frame:";
    for (int id : trace.removed_ids) ids += " " + std::to_string(id);
    append(lines, ids);
    append(lines, "");
    append(lines, "PREDICTIONS BEFORE ASSOCIATION (" + std::to_string(trace.predictions.size()) + ")", heading);
    if (trace.predictions.empty()) append(lines, "  No existing tracks.");
    for (const auto& prediction : trace.predictions)
    {
        append(lines, "ID " + std::to_string(prediction.track_id) + "  " + prediction.state +
                      "  predicted XYZ=" + vectorText(prediction.world_box.center, prediction.has_world_xy,
                                                       prediction.has_world_box));
        append(lines, "  velocity=" + vectorText(prediction.velocity, prediction.has_world_xy, prediction.has_world_box) +
                      (prediction.has_world_box ? "  extent=" + vectorText(prediction.world_box.extent) : ""));
        append(lines, "  image xywh=" + boxText(prediction.image_box) +
                      "  source=" + (prediction.image_box_from_world ? "world projection" : "image filter") +
                      (prediction.image_box.width > 0 && prediction.image_box.height > 0 ? "" : " (invalid)"));
    }
    append(lines, "");
    append(lines, "DETECTIONS AND FINAL RESULTS (" + std::to_string(detections.size()) + ")", heading);
    for (std::size_t i = 0; i < detections.size(); ++i)
    {
        const auto& detection = detections[i];
        const auto& decision = trace.decisions.at(i);
        append(lines, "Det " + std::to_string(i) + " class=" + std::to_string(detection.class_id) +
                      " score=" + value(detection.score) + " image xywh=" + boxText(detection.box));
        append(lines, "  " + decision.action + " -> ID " + (decision.track_id ? std::to_string(decision.track_id) : "none") +
                      " stage=" + std::to_string(decision.stage) + " candidate=" + candidateIndex(decision.candidate_index) +
                      " returned=" + (decision.returned ? "yes" : "no"), decision.track_id ? winner : normal);
        const bool fullBoxes = !detection.candidate_boxes.empty();
        const auto count = fullBoxes ? detection.candidate_boxes.size() : detection.candidate_positions.size();
        for (std::size_t j = 0; j < count; ++j)
        {
            const cv::Vec3d center = fullBoxes ? detection.candidate_boxes[j].center :
                cv::Vec3d(detection.candidate_positions[j].x, detection.candidate_positions[j].y, 0);
            append(lines, "  candidate " + std::to_string(j) + " XYZ=" + vectorText(center, true, fullBoxes) +
                          (fullBoxes ? " extent=" + vectorText(detection.candidate_boxes[j].extent) : ""));
        }
        if (count == 0)
            append(lines, "  legacy XY=" + vectorText({detection.position.x, detection.position.y, 0}, true, false));
        for (const auto& result : results)
            if (result.detection_index == i)
                append(lines, "  posterior XYZ=" + (result.has_world_box ? vectorText(result.world_box.center) :
                              vectorText({result.position.x, result.position.y, 0}, true, false)) +
                              " velocity XY=" + vectorText({result.velocity.x, result.velocity.y, 0}, true, false));
    }
    append(lines, "");
    append(lines, "PAIR COSTS (" + std::to_string(trace.pairs.size()) + ")", heading);
    append(lines, "Stages: 1=confirmed+lost/high  2=active/low  3=unconfirmed/high");
    if (trace.pairs.empty()) append(lines, "  No candidate track/detection pairs.");
    for (const auto& pair : trace.pairs)
        append(lines, "S" + std::to_string(pair.stage) + " ID " + std::to_string(pair.track_id) +
                      " -> Det " + std::to_string(pair.detection_index) + " candidate=" + candidateIndex(pair.candidate_index) +
                      " dXY=" + value(pair.distance) + " IoU=" + value(pair.overlap) +
                      " cost=" + value(pair.cost) + " limit=" + value(pair.assignment_threshold) +
                      (pair.matched ? " MATCH" : (pair.gate_rejected ? " GATE REJECT" : "")),
                      pair.matched ? winner : (pair.gate_rejected ? rejected : normal));

    const int height = std::max(annotated.rows, margin * 2 + static_cast<int>(lines.size()) * lineHeight);
    cv::Mat combined(height, annotated.cols + panelWidth, CV_8UC3, cv::Scalar(24, 24, 24));
    annotated.copyTo(combined(cv::Rect(0, 0, annotated.cols, annotated.rows)));
    for (std::size_t i = 0; i < lines.size(); ++i)
        cv::putText(combined, lines[i].text, cv::Point(annotated.cols + margin,
                    margin + static_cast<int>(i + 1) * lineHeight - 5), cv::FONT_HERSHEY_SIMPLEX,
                    fontScale, lines[i].color, 1, cv::LINE_AA);

    std::ostringstream name;
    name << session_path_ << "/frame_" << std::setw(6) << std::setfill('0') << trace.frame_id << '_' << anchor_stamp;
    const auto path = name.str() + ".png";
    const auto temporary = name.str() + ".tmp.png";
    try
    {
        if (!cv::imwrite(temporary, combined)) throw std::runtime_error("Cannot save tracker image");
        if (::rename(temporary.c_str(), path.c_str()) != 0)
            throw std::runtime_error("Cannot finalize tracker image: " + std::string(std::strerror(errno)));
        known_ids_ = std::move(frameKnownIds);
    }
    catch (...)
    {
        std::remove(temporary.c_str());
        throw;
    }
}
}  // namespace ros_yolo
