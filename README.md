# two_stream

`two_stream` 是一个 ROS1（catkin）C++ 包，用于部署可见光/红外双流 YOLOv8
目标检测和定位模型。检测器支持 ONNX Runtime 与 TensorRT 两种推理后端，
SuperPoint 和 LightGlue 保持原有实现不变。

## 编译

```bash
cd /home/SENSETIME/wenkai/RGB_IR_FUSION_ROS_YOLOv8
source /opt/ros/noetic/setup.bash
catkin_make -DCMAKE_BUILD_TYPE=Release
```

依赖版本：

- ONNX Runtime GPU 1.18.0
- TensorRT 8.6.1.6
- CUDA 11.8

## 选择检测后端

启动文件仍使用同一个 `model_path` 参数，根据文件扩展名选择后端：

- `.onnx`：使用 ONNX Runtime，适合作为跨机器回退方案；
- `.engine`：使用 TensorRT 直接反序列化已有 engine，不会在节点运行时构建 engine。

默认使用包内 ONNX 模型：

```bash
roslaunch two_stream yolo_topic.launch
```

使用包内 FP16 TensorRT engine：

```bash
roslaunch two_stream yolo_topic.launch \
  model_path:=$(rospack find two_stream)/models/aifi-best-fp16.engine
```

也可以把 `model_path` 指向包外的绝对路径。TensorRT engine 与 GPU 架构、
TensorRT/CUDA 版本相关；如果 engine 无法在目标机器上反序列化，请显式切换到
`.onnx` 模型，程序不会静默回退，也不会现场重建 engine。

## 部署范围

两种后端共用原有图像预处理、YOLOv8 rank-3 输出解码、NMS、ROS 话题和三维定位
流程，仅模型执行层不同。当前部署面向本仓库的双输入模型，TensorRT engine 必须包含
`images_rgb`、`images_ir` 和 `output` 三个 binding，输入输出支持 FP32 或 FP16。


## 检测框视锥体过滤点云

节点独立订阅 RGB、IR、Odometry 和（非 `camera_only` 模式下的）`PointCloud2`。
每条 Odometry 消息触发一次处理：从各传感器缓存中按 `header.stamp` 选择最近帧，
只有所有必需传感器都通过严格时间门限时才进入检测和跟踪。回调只缓存消息和排队
Odometry；推理与跟踪在唯一处理线程中串行执行。

启动文件提供以下私有参数：

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `lidar_topic` | `/fusion/points` | 输入 `sensor_msgs/PointCloud2` |
| `filtered_point_cloud_topic` | `/fusion/points_filtered` | 逐帧输出各视锥体的并集点云 |
| `odometry_topic` | `/Odometry` | 处理时间锚点，要求 `frame_id=camera_init` |
| `camera_only` | `false` | 开启后只订阅 RGB、IR、Odometry |
| `sync_queue_size` | `10` | 每路传感器缓存和 Odometry 队列容量 |

传感器时间戳必须与 Odometry 使用相同时间基准。匹配门限为 RGB `<50 ms`、IR
`<40 ms`、LiDAR `<10 ms`；差值等于门限也会拒绝。任一路无合格帧时跳过该
Odometry 锚点并打印原因，成功匹配不打印同步日志。缓存不按时间清理，队列或缓存满时
直接丢弃最旧消息，不打印溢出日志。跟踪时间和 LiDAR 位姿
均使用该锚点的时间戳和 pose。

检测框先从配准图像映射回已去畸变 RGB 图像，再用 RGB 内参反投影四角。
对每条单位射线 `d_rgb`，使用配置中的 RGB 到 body 外参得到
`d_body = R_body_rgb * d_rgb`，公共起点为 `t_body_rgb`。
由相邻射线构造四个侧面，保留侧面以内且位于 RGB 相机前方的点。
输入点云必须已在配置的 body 坐标系中，节点不执行 TF 变换。
原始字节（包括 intensity、ring 等），整理为 `height=1` 的非组织点云。
支持 FLOAT32/FLOAT64 的 x/y/z、行填充和大小端数据。
标准 PointCloud2 暂不携带目标 ID。该功能独立于 `triangulate` 开关。

## 根据预测轨迹选择 LiDAR 候选簇

每个检测框保留视锥内所有通过尺寸筛选的欧式聚类簇。候选按质心到自车原点的
三维距离升序排列，距离相同时按源点云最小字节偏移排序。跟踪位置取每个簇
的定向包围盒中心 `bounds_body.center()`，通过 Odometry 转到世界坐标系
`camera_init`。点云分布不对称时，该中心与排序用的簇质心可能不同。

### 三维框预测与二维关联

九维卡尔曼状态包含世界 XYZ、对应的三个速度和包围盒的径向、横向、垂直尺寸。
中心按实际帧间隔匀速预测。尺寸预测时保持上次估计值，各轴方差随时间增加
`size_process_std² × Δt`。匹配成功后只用最终选中的包围盒校正状态。仅有
二维观测时，三维状态只做预测，三维观测时间不会刷新。

| ROS 私有参数 | launch 默认值 | 作用 |
|---|---:|---|
| `size_measurement_std` | 0.15 m | 越大越不信任单帧尺寸观测 |
| `size_process_std` | 0.05 m/√s | 越大越快适应尺寸变化 |
| `world_measurement_timeout_seconds` | 5 s | 距上一次三维观测超过该时间后停用三维预测 |

每帧将预测中心用当前 Odometry 位姿变换回自车系，令包围盒局部 X 轴水平指向
自车原点，Z 轴与自车 Z 轴一致。通过 body 到 RGB 的外参和 RGB 内参投影八个
顶点，裁剪到去畸变 RGB 图像范围后，使用外接矩形计算关联 IoU。投影在画外、
跨越相机平面或退化时，IoU 为零。无历史三维框、三维框已过期或调用方未提供
投影信息时，使用原有像素卡尔曼预测。输入点云只覆盖目标局部时，投影框可能偏小。

### 选簇与门控

对每一对预测轨迹和检测框，使用当前时刻的预测世界 XY 及其协方差，选择马氏
距离平方最小的候选簇。该距离只执行一次 `world_gate` 门控，通过后直接用于
原有关联代价。默认 `world_gate=9.21034`，`world_weight=1.0`。所有候选都超出
门限时禁止这一对关联，包括只有一个候选的情况。此时不增加额外的 IoU 补匹配。
轨迹或检测本身缺少世界位置时，使用上述二维预测框计算 IoU 代价。

选簇结果只属于当前轨迹和检测框这一对，同一检测框在与不同轨迹比较时可以选中
不同的簇。匈牙利分配完成后才使用获配候选更新世界位置。保留原有阶段顺序，
已确认活跃轨迹及 Lost 轨迹先匹配高置信度检测，剩余活跃轨迹匹配低置信度检测，
未确认轨迹匹配剩余高置信度检测。新轨迹以及世界状态已失效的轨迹使用最近候选
初始化位置。首次出现时已经被遮挡的目标仍可能初始化到遮挡物。

跟踪输出的 `selected_candidate_index` 指向本帧该检测框的候选列表，用于显示
实际选中簇的自车系包围盒。未返回轨迹的检测保留最近簇的无编号可视化。
`ByteTrack3DResult::has_world_box` 为真时，`world_box` 提供滤波后的世界中心及
局部尺寸，`box` 继续返回像素滤波框。调用 `update(detections, timestamp, frame)`
提供当前帧位姿、RGB 外参、内参和图像尺寸。三维输入按 `candidate_boxes`、
`candidate_positions`、`position` 的优先级读取，兼容原有 XY 接口。

从 ROS 工作区根目录运行候选簇与跟踪回归测试。

```bash
source /opt/ros/noetic/setup.bash
catkin_make run_tests_two_stream -j2
catkin_test_results build/test_results/two_stream
```
