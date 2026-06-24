# Lane-to-Costmap: Homography IPM → PointCloud2 → Costmap

## Mục tiêu

Biến vạch kẻ đường (lane markings) thành **"bức tường ảo"** trong Costmap, để các planner (TEB/MPPI) tự động giữ xe đi giữa làn mà **không cần PID steering thủ công**.

### Pipeline tổng quan

```mermaid
graph LR
    A["/camera/image_raw<br/>(640×480 BGR)"] --> B["lane_to_costmap node"]
    B --> |"1. Detect yellow lane"| C["Binary Mask"]
    C --> |"2. Homography IPM"| D["Bird's-Eye View<br/>(BEV pixel → ground meter)"]
    D --> |"3. Pixel → 3D point"| E["PointCloud2<br/>(base_link frame)"]
    E --> |"4. obstacle_layer"| F["Costmap2D"]
    F --> G["TEB / MPPI Planner<br/>tránh vạch kẻ đường"]
```

## Thông số robot hiện tại (từ URDF)

| Tham số | Giá trị | Nguồn |
|---------|---------|-------|
| Camera offset X (trước chassis) | 0.14 m | `generate_urdf.py` L22 |
| Camera offset Z (trên chassis) | 0.02 m | `generate_urdf.py` L23 |
| Chassis height above ground | `wheel_radius + 0.01 = 0.06 m` | `generate_urdf.py` L70 |
| **Camera height tổng** | **0.06 + 0.02 = 0.08 m** | Tính |
| Camera tilt (pitch down) | 0.5236 rad ≈ **30°** | `generate_urdf.py` L159 |
| Camera HFOV | 1.047 rad ≈ **60°** | `generate_urdf.py` L210 |
| Image size | 640 × 480 | `generate_urdf.py` L211 |
| Optical frame | `camera_link_optical` | `generate_urdf.py` L221 |

## Proposed Changes

---

### Component 1: New Node — `lane_to_costmap`

#### [NEW] [lane_to_costmap.py](file:///home/vinux/dev_ws/src/my_robot_vision/my_robot_vision/lane_to_costmap.py)

Node ROS2 mới trong package `my_robot_vision`, thực hiện:

**1. Subscribe** `/camera/image_raw` (sensor_msgs/Image)

**2. Detect lane** — tái sử dụng pipeline HSV yellow mask giống `lane_follower.py`
- Chỉ lấy ROI phần dưới ảnh (60%–100% height)
- Gaussian blur + HSV filter → binary mask

**3. Inverse Perspective Mapping (Homography)**
- Chọn 4 điểm nguồn (src) trên ảnh gốc (hình thang trong ROI — đường gần camera)
- Map sang 4 điểm đích (dst) trên mặt phẳng Bird's-Eye View
- Tính ma trận `H = cv2.getPerspectiveTransform(src, dst)`
- Warp mask sang BEV: `bev_mask = cv2.warpPerspective(mask, H, (bev_w, bev_h))`

**4. BEV pixel → 3D point (base_link frame)**
- Mỗi pixel trắng (x_bev, y_bev) trong BEV mask → tọa độ thực (X, Y, Z=0) trên mặt đất
- Công thức: `X = cam_x + (bev_h - y_bev) * scale`, `Y = (bev_w/2 - x_bev) * scale`
- Tham số `scale` (m/pixel) tính từ kích thước BEV thực tế

**5. Publish PointCloud2** trên topic `/lane_points` (frame: `base_link`)
- Sử dụng `sensor_msgs_py.point_cloud2.create_cloud_xyz32()`
- Z = 0.15 (tạo "bức tường" cao 15cm trên mặt đất)
- Downsample: chỉ lấy mỗi N pixel để giảm tải

**6. ROS2 Parameters** (tunable at runtime):
```yaml
lane_to_costmap:
  ros__parameters:
    # BEV / Homography
    bev_width: 200          # pixels
    bev_height: 200         # pixels 
    bev_ground_width: 0.6   # meters - chiều rộng thực tế BEV cover
    bev_ground_length: 0.8  # meters - chiều dài phía trước
    
    # Lane detection HSV
    hsv_low: [15, 40, 40]
    hsv_high: [45, 255, 255]
    
    # PointCloud
    wall_height: 0.15       # meters - chiều cao "tường ảo"
    downsample_step: 3      # lấy 1 pixel / 3
    
    # Camera (từ URDF, nhưng tunable)
    cam_x_offset: 0.14
    cam_z_height: 0.08
    cam_pitch: 0.5236
```

> [!IMPORTANT]
> Node này sẽ **thay thế** chức năng điều khiển của `lane_follower.py`. Sau khi tích hợp, xe sẽ được điều khiển bởi Nav2 planner thay vì PID trực tiếp. Tuy nhiên `lane_follower.py` vẫn được giữ nguyên — bạn có thể chọn chạy node nào.

---

### Component 2: Package Registration

#### [MODIFY] [setup.py](file:///home/vinux/dev_ws/src/my_robot_vision/setup.py)

Thêm entry point mới:
```python
'lane_to_costmap = my_robot_vision.lane_to_costmap:main',
```

#### [MODIFY] [package.xml](file:///home/vinux/dev_ws/src/my_robot_vision/package.xml)

Thêm dependency:
```xml
<exec_depend>sensor_msgs_py</exec_depend>
<exec_depend>std_msgs</exec_depend>
```

---

### Component 3: Launch File

#### [NEW] [lane_costmap.launch.py](file:///home/vinux/dev_ws/src/my_robot_vision/launch/lane_costmap.launch.py)

Launch file khởi động:
1. `lane_to_costmap` node (với `use_sim_time=true`)

---

### Component 4: Nav2 Costmap Config (tham khảo)

#### [NEW] [costmap_params.yaml](file:///home/vinux/dev_ws/src/my_robot_bringup/config/costmap_params.yaml)

Config mẫu cho Nav2 local costmap sử dụng PointCloud2 obstacle layer:

```yaml
local_costmap:
  local_costmap:
    ros__parameters:
      update_frequency: 5.0
      publish_frequency: 2.0
      global_frame: odom
      robot_base_frame: base_link
      rolling_window: true
      width: 3.0
      height: 3.0
      resolution: 0.02
      plugins: ["obstacle_layer", "inflation_layer"]
      
      obstacle_layer:
        plugin: "nav2_costmap_2d::ObstacleLayer"
        enabled: true
        observation_sources: lane_points
        lane_points:
          topic: /lane_points
          data_type: PointCloud2
          marking: true
          clearing: true
          max_obstacle_height: 0.5
          min_obstacle_height: 0.0
          obstacle_max_range: 2.0
          obstacle_min_range: 0.05
          raytrace_max_range: 2.5
          raytrace_min_range: 0.0
          
      inflation_layer:
        plugin: "nav2_costmap_2d::InflationLayer"
        cost_scaling_factor: 5.0
        inflation_radius: 0.1
```

> [!NOTE]
> File config Nav2 này chỉ là **tham khảo**. Để hoạt động đầy đủ với TEB/MPPI, bạn cần cài Nav2 stack và cấu hình thêm. Hiện tại node `lane_to_costmap` hoạt động **độc lập** — publish PointCloud2 lên topic `/lane_points`, có thể visualize trên RViz2.

## Open Questions

> [!IMPORTANT]  
> **1. Bạn đã cài Nav2 (navigation2) chưa?**  
> Node `lane_to_costmap` sẽ publish PointCloud2 hoạt động độc lập. Nhưng để thực sự nạp vào Costmap → Planner, bạn cần `nav2_costmap_2d`. Nếu chưa cài, tôi sẽ chỉ tạo node publish PointCloud2 + config mẫu để bạn tích hợp sau.

> [!IMPORTANT]
> **2. Giữ hay thay `lane_follower.py`?**  
> - **Phương án A**: Giữ nguyên `lane_follower.py`, tạo node mới hoàn toàn riêng biệt → bạn chọn chạy cái nào.
> - **Phương án B**: Tích hợp Homography + PointCloud2 publish vào chính `lane_follower.py` → 1 node vừa PID steering vừa publish cloud.
> 
> Tôi recommend **Phương án A** (tách riêng) để giữ code sạch.

> [!NOTE]
> **3. Màu vạch kẻ đường trong Gazebo**  
> Hiện tại pipeline detect yellow lane (`HSV [15,40,40]–[45,255,255]`). Nếu track Gazebo dùng vạch trắng hoặc màu khác, cần điều chỉnh HSV range. Bạn xác nhận vạch kẻ đường trong world Gazebo của bạn là màu gì?

## Verification Plan

### Automated Tests
1. `colcon build --packages-select my_robot_vision` — build thành công
2. Chạy Gazebo + `lane_to_costmap` node
3. `ros2 topic echo /lane_points --no-arr` — xác nhận có PointCloud2 data
4. RViz2: Add PointCloud2 display, frame `base_link` → quan sát điểm 3D nằm trên mặt đường

### Manual Verification
- Mở RViz2, thêm PointCloud2 (`/lane_points`) và Camera (`/camera/image_raw`)
- Xác nhận các điểm 3D align đúng vị trí vạch kẻ đường trên mặt đất
- Nếu có Nav2: xác nhận costmap hiển thị vạch kẻ đường như vật cản
