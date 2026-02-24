# 自动驾驶3D Occupancy Prediction：运动目标表示与GT标注

## 1. 概述

3D Occupancy Prediction（简称OCC）是自动驾驶感知领域的核心技术之一。与传统的3D目标检测（输出稀疏的3D Bounding Box）不同，OCC通过**体素化（voxelization）**的方式对整个3D驾驶场景进行**稠密的语义占用预测**，能够表示任意形状的物体（包括不规则障碍物），本质上是对3D空间中每个体素进行"是否被占用"以及"被什么类别占用"的分类。

本文档围绕两个核心问题展开：

1. **OCC如何表示运动目标（Moving Objects）？**
2. **训练OCC模型时，GT（Ground Truth）如何标注？**

---

## 2. OCC的3D空间表示基础

### 2.1 体素网格（Voxel Grid）

OCC将感兴趣的3D空间（如以自车为中心的 [-40m, 40m] × [-40m, 40m] × [-1m, 5.4m]）划分为规则的体素网格。以Occ3D-nuScenes为例：

| 参数 | 值 |
|------|-----|
| 空间范围 | [-40, 40] × [-40, 40] × [-1, 5.4] m |
| 体素分辨率 | 0.4m × 0.4m × 0.4m |
| 网格尺寸 | 200 × 200 × 16 |
| 语义类别 | 17类（含free） |

每个体素存储：
- **占用状态**：occupied / free / unknown
- **语义标签**：如 car, pedestrian, bicycle, barrier, driveable_surface, vegetation 等
- **可见性掩码**：LiDAR可见、Camera可见、二者均可见

### 2.2 体素语义类别

典型的语义类别包括：

```
0: free（空闲）          9: traffic_cone
1: barrier               10: trailer
2: bicycle               11: truck
3: bus                    12: driveable_surface
4: car                    13: other_flat
5: construction_vehicle   14: sidewalk
6: motorcycle             15: terrain
7: pedestrian             16: manmade
8: traffic_cone           17: vegetation
```

---

## 3. OCC如何表示运动目标

### 3.1 静态占用（Static Occupancy）

最基础的OCC只预测**当前帧**每个体素的占用状态和语义，不区分运动与静止。此时运动目标（如行驶中的车辆、行走的行人）仅通过其**当前时刻在体素网格中的占用位置和语义类别**来表示。

**局限性**：无法区分同一类别的运动和静止目标，也无法预测目标未来的运动趋势。

### 3.2 Occupancy Flow（占用流场）

为了表示运动信息，业界引入了**Occupancy Flow**的概念——为每个被占用的体素赋予一个**3D速度向量 (vx, vy, vz)**，表示该体素在当前时刻的运动速度。

```
体素表示 = {占用状态, 语义类别, 速度向量(vx, vy, vz)}
```

**关键方法：**

| 方法 | 特点 |
|------|------|
| **UniOcc (2025)** | 统一benchmark，提供per-voxel flow标注，支持nuScenes/Waymo |
| **Let Occ Flow (2024)** | 自监督方式，通过可微渲染+光流监督学习3D体素流场 |
| **GaussianFlowOcc (2025)** | 基于3D高斯表示，为每个高斯估计时序流场 |

#### Occupancy Flow 的计算方式

对于**前景运动目标**（如车辆、行人），per-voxel flow的计算：

```
flow_i = T_{t->t+1}^{agent} · p_i - p_i
```

其中：
- `p_i` 为体素 i 在当前帧的3D坐标
- `T_{t->t+1}^{agent}` 为该目标从 t 到 t+1 帧的刚体变换矩阵
- `flow_i` 即为该体素的3D位移向量

对于**静态背景**：

```
flow_i = T_{t->t+1}^{ego} · p_i - p_i
```

在自车（ego）坐标系下，静态目标的flow应为零向量（或接近零）。

### 3.3 4D Occupancy（时空占用）

更进一步，4D Occupancy将时间维度纳入表示，同时预测**多个时间步**的占用状态：

```
输出 = {Occ_t, Occ_{t+1}, Occ_{t+2}, ..., Occ_{t+T}}
```

代表性工作：
- **Occ4D / OccWorld**：预测未来多帧的占用状态变化
- **TrackOcc (2025)**：端到端4D全景占用跟踪，同时完成语义分割和目标追踪
- **ST-GS (2025)**：时空高斯方法融合多帧信息

### 3.4 Panoptic Occupancy（全景占用）

全景占用在语义标签的基础上，进一步为每个前景体素分配**实例ID**：

```
体素表示 = {占用状态, 语义类别, 实例ID, [速度向量]}
```

这使得OCC可以：
- 区分不同的运动目标实例
- 追踪同一目标在不同帧中的位置变化
- 结合flow信息推断每个实例的运动轨迹

---

## 4. OCC GT 标注方法

### 4.1 标注流程总览

OCC的GT标注通常**不依赖纯人工标注**（纯人工标注3D体素代价极高），而是采用**自动化/半自动化管线**，基于多帧LiDAR点云+3D标注框生成稠密的体素GT。

```
┌─────────────────────────────────────────────────────────┐
│                    OCC GT 标注流程                        │
│                                                         │
│  多帧LiDAR点云  ──→  动静分离  ──→  多帧聚合稠密化       │
│       +              (ego-motion    (separate for       │
│  3D标注框/语义       compensation)   static/dynamic)     │
│       +                   │                             │
│  位姿信息                  ▼                             │
│                     空洞填补 & 表面重建                    │
│                           │                             │
│                           ▼                             │
│                     体素化 + 语义赋值                      │
│                           │                             │
│                           ▼                             │
│                     遮挡推理 & 可见性标注                   │
│                           │                             │
│                           ▼                             │
│                     图像引导精炼                           │
│                           │                             │
│                           ▼                             │
│                     最终稠密体素GT                         │
└─────────────────────────────────────────────────────────┘
```

### 4.2 Step 1: 动静分离（Dynamic-Static Decomposition）

**核心挑战**：多帧LiDAR聚合时，如果不区分动态和静态物体，运动目标的点云会在轨迹方向上产生"拖影"（smearing）。

**解决方案**：

1. **利用3D标注框区分动静**：
   - 落在标注框内且属于"可运动类别"（car, pedestrian, cyclist等）的点归为**动态前景**
   - 其余点归为**静态背景**

2. **分别处理**：
   - **静态背景**：基于ego pose直接将多帧点云变换到统一坐标系聚合
   - **动态前景**：每个运动目标单独处理，基于其各帧标注框的位姿变换，聚合该目标自身的多帧点云

```python
# 伪代码：动静分离 + 多帧聚合
class OccGTGenerator:
    def separate_dynamic_static(self, points, bboxes):
        """将点云分为动态前景和静态背景"""
        dynamic_mask = np.zeros(len(points), dtype=bool)
        for bbox in bboxes:
            if bbox.category in MOVABLE_CLASSES:
                in_box = bbox.contains(points)
                dynamic_mask |= in_box
        static_points = points[~dynamic_mask]
        dynamic_points = points[dynamic_mask]
        return static_points, dynamic_points

    def aggregate_static(self, frames, ego_poses):
        """静态背景多帧聚合：ego-motion补偿"""
        aggregated = []
        ref_pose = ego_poses[0]
        for frame, pose in zip(frames, ego_poses):
            transform = ref_pose.inverse() @ pose
            aligned = transform_points(frame.static_points, transform)
            aggregated.append(aligned)
        return np.concatenate(aggregated)

    def aggregate_dynamic_object(self, obj_points_per_frame, obj_poses):
        """单个运动目标多帧聚合：目标自身坐标系对齐"""
        aggregated = []
        ref_pose = obj_poses[0]
        for pts, pose in zip(obj_points_per_frame, obj_poses):
            transform = ref_pose.inverse() @ pose
            aligned = transform_points(pts, transform)
            aggregated.append(aligned)
        return np.concatenate(aggregated)
```

### 4.3 Step 2: 体素稠密化（Voxel Densification）

单帧LiDAR点云非常稀疏（约30万点），直接体素化后大量体素无标注。稠密化策略包括：

#### (a) 多帧聚合（Multi-sweep Aggregation）
- 通常聚合过去和未来各 N 帧（如前后各10帧，共约20帧）
- 动静分离后分别聚合

#### (b) KNN标签传播
- 对于聚合后仍然空洞的区域，用KNN（K近邻）从已有标注点传播语义标签到邻近空体素

#### (c) 表面重建（Surface Reconstruction）
- **Poisson重建**（SurroundOcc采用）：基于聚合后的稠密点云进行泊松表面重建，生成连续网格
- **VDBFusion**（Occ3D采用）：基于TSDF的实时融合，生成连续的隐式表面
- 重建后再进行体素化采样

```
稀疏点云 → 多帧聚合(~20帧) → 表面重建(Poisson/VDB) → 网格体素化 → 稠密体素GT
```

### 4.4 Step 3: 语义标签赋值

体素稠密化后，需要为每个体素分配语义标签：

1. **直接继承**：体素中包含的点云已有语义标签（来自LiDAR语义分割标注或3D框类别），直接投票决定
2. **最近邻传播**：无标签体素从最近的有标签体素继承
3. **投票机制**：一个体素内多个点的标签不一致时，采用多数投票

### 4.5 Step 4: 遮挡推理（Occlusion Reasoning）

**为什么需要遮挡推理？**
- LiDAR只能观测到物体**朝向传感器的表面**，被遮挡的区域无法直接获得GT
- 不合理地将被遮挡区域标为 free 会引入错误的训练信号

**方法：Ray-casting**

从LiDAR和Camera的位置出发，沿观测方向投射射线：
- 射线到达物体表面前的空间标记为 **free**
- 射线命中物体的体素标记为 **occupied**
- 射线未经过的区域标记为 **unknown**（不参与训练loss计算）

```
   LiDAR/Camera
       │
       │ ray
       ▼
  free free free [occupied] unknown unknown unknown
```

Occ3D的处理策略：
- 同时从**LiDAR视角**和**Camera视角**进行ray-casting
- 只有LiDAR和Camera**都能观测到**的体素才参与训练和评估
- 生成 `mask_lidar` 和 `mask_camera` 两个可见性掩码

### 4.6 Step 5: 图像引导精炼（Image-guided Refinement）

将稠密体素投影到各相机图像上，进行一致性校验：
- 检查体素的语义标签与图像语义分割是否一致
- 去除因LiDAR-Camera标定误差导致的错位体素
- 可以利用图像的高分辨率信息补充LiDAR无法捕获的细节

### 4.7 Occupancy Flow GT 标注

对于需要flow监督的方法，per-voxel flow GT的生成：

```python
class FlowGTGenerator:
    def compute_foreground_flow(self, voxel_centers, agent_pose_t, agent_pose_t1):
        """计算前景运动目标的per-voxel flow"""
        # agent_pose_t: 目标在t帧的位姿 (4x4)
        # agent_pose_t1: 目标在t+1帧的位姿 (4x4)
        # 计算从t到t+1的变换
        transform = np.linalg.inv(agent_pose_t) @ agent_pose_t1
        # 变换后的体素位置
        voxel_t1 = (transform[:3, :3] @ voxel_centers.T).T + transform[:3, 3]
        # flow = 位移
        flow = voxel_t1 - voxel_centers
        return flow  # (N, 3)

    def compute_background_flow(self, voxel_centers, ego_pose_t, ego_pose_t1):
        """计算静态背景在ego坐标系下的flow（理论上为0）"""
        # 在ego坐标系下，静态物体的flow反映自车运动
        # 如果输出在ego系，则静态flow = 0
        return np.zeros_like(voxel_centers)
```

---

## 5. 主流数据集与标注方案对比

| 数据集/方案 | 标注方法 | 运动表示 | 体素尺寸 | 特点 |
|-------------|----------|----------|----------|------|
| **Occ3D-nuScenes** | 多帧LiDAR + VDBFusion + Ray-casting | 仅语义占用 | 0.4m | 可见性掩码，NeurIPS 2023 |
| **SurroundOcc** | 多帧LiDAR + Poisson重建 | 仅语义占用 | 0.5m | 多尺度GT |
| **OpenOccupancy** | 多帧LiDAR + 增强稠密化 | 语义占用 | 0.2m | 更细分辨率 |
| **UniOcc (2025)** | 统一pipeline + Flow标注 | 语义 + per-voxel flow | 可配置 | 多数据集统一，含flow GT |
| **Occ3D-Waymo** | 官方稠密标注 | 语义占用 | 可配置 | Waymo官方支持 |

---

## 6. 实际工程中的关键问题

### 6.1 计算与存储开销

| 项目 | 典型值 |
|------|--------|
| 单帧GT体素数 | 200×200×16 = 640,000 |
| 每体素存储 | 语义(1B) + 占用(1B) + 可见性(1B) + flow(12B) ≈ 15B |
| 单帧GT大小 | ~10MB（压缩后~1-2MB） |
| 标注生成速度 | ~5-10s/帧（含表面重建） |

### 6.2 标注质量评估

- **覆盖率（Coverage）**：有标签体素占总占用体素的比例
- **一致性（Consistency）**：相邻帧GT的时序一致性
- **精度（Accuracy）**：与人工抽检标注的一致度
- **无标签评估（UniOcc）**：利用不依赖GT的评估指标，如投影一致性

### 6.3 常见问题与解决方案

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 运动目标"拖影" | 多帧聚合未做动静分离 | 基于标注框区分动静，分别聚合 |
| 远处体素稀疏 | LiDAR点密度随距离衰减 | 表面重建 + KNN传播 |
| 遮挡区域错标 | 未做可见性推理 | Ray-casting + 可见性掩码 |
| 动态目标形状不完整 | 单帧扫描角度有限 | 目标坐标系下多帧聚合 |
| LiDAR-Camera不一致 | 标定误差 | 图像引导精炼 |

---

## 7. 代码参考与资源

### 开源实现

| 项目 | 链接 | 说明 |
|------|------|------|
| Occ3D | https://github.com/Tsinghua-MARS-Lab/Occ3D | GT生成pipeline |
| SurroundOcc | https://github.com/weiyithu/SurroundOcc | Poisson重建方案 |
| OpenOccupancy | https://github.com/JeffWang987/OpenOccupancy | 细粒度标注 |
| UniOcc | https://arxiv.org/abs/2503.24381 | 统一benchmark含flow |

### 推荐论文

1. **Occ3D** (NeurIPS 2023): "A Large-Scale 3D Occupancy Prediction Benchmark for Autonomous Driving"
2. **SurroundOcc** (ICCV 2023): "Multi-Camera 3D Occupancy Prediction for Autonomous Driving"
3. **UniOcc** (2025): "A Unified Benchmark for Occupancy Forecasting and Prediction"
4. **Let Occ Flow** (2024): "Self-Supervised 3D Occupancy Flow Prediction"
5. **TrackOcc** (2025): "Camera-based 4D Panoptic Occupancy Tracking"

---

## 8. 总结

| 维度 | 方案 |
|------|------|
| **运动目标表示** | 基础：语义占用 → 进阶：+Occupancy Flow → 高阶：+实例ID+4D预测 |
| **GT标注核心** | 多帧LiDAR聚合（动静分离）→ 表面重建稠密化 → 遮挡推理 → 图像精炼 |
| **关键技术** | 动静分离、ego-motion补偿、VDBFusion/Poisson重建、Ray-casting |
| **发展趋势** | 从纯语义占用 → 含运动信息的4D全景占用 → 自监督/弱监督减少标注依赖 |
