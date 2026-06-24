# Walkthrough: Lane Follower + Homography IPM (Integrated)

## Tổng quan

Đã tích hợp **Homography IPM + PointCloud2** trực tiếp vào `lane_follower.py` — **1 node duy nhất** vừa PID steering vừa publish đám mây điểm 3D.

```mermaid
graph LR
    A["/camera/image_raw"] --> B["lane_follower node"]
    B --> |"PID steering"| C["/cmd_vel"]
    B --> |"Yellow HSV"| D["Yellow Mask<br/>(boundary)"]
    B --> |"Green HSV"| E["Green Mask<br/>(forbidden)"]
    D --> F["Combined Obstacle Mask"]
    E --> F
    F --> |"Homography warp"| G["Bird's-Eye View"]
    G --> |"pixel → 3D"| H["PointCloud2<br/>/lane_points"]
    H --> I["Nav2 Costmap<br/>(obstacle_layer)"]
```

## Detect 2 loại vật cản

| Màu | Ý nghĩa | HSV Range (default) |
|-----|----------|---------------------|
| 🟡 Yellow | Ranh giới làn — không vượt qua | `[15,40,40]–[45,255,255]` |
| 🟢 Green | Vùng cấm — không được vào | `[35,40,40]–[85,255,255]` |

Cả 2 được gộp thành `obstacle_mask` → warp BEV → publish PointCloud2.

## Changes Made

### Modified

```diff:lane_follower.py
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np

class DashboardLaneFollower(Node):
    def __init__(self):
        super().__init__('lane_follower')
        self.bridge = CvBridge()
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10)
        
        self.declare_parameter('kp', 0.004)
        self.declare_parameter('kd', 0.002)
        self.declare_parameter('speed', 0.15)
        
        self.last_error = 0
        self.get_logger().info("Multi-View Debug Dashboard started.")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Bridge Error: {e}")
            return

        # --- 1. COMPUTER VISION PIPELINE ---
        h, w, _ = cv_image.shape
        roi_h_start = int(h * 0.6)
        roi = cv_image[roi_h_start:h, 0:w]
        
        # Gaussian Blur
        blurred = cv2.GaussianBlur(roi, (5, 5), 0)
        
        # Yellow Mask (HSV)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([15, 40, 40]), np.array([45, 255, 255]))
        
        # Canny Edges (Grayscale)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # --- 2. CONTROL LOGIC ---
        M = cv2.moments(mask)
        twist = Twist()
        
        if M['m00'] > 0:
            cx = int(M['m10']/M['m00'])
            current_error = cx - w/2
            
            kp = self.get_parameter('kp').get_parameter_value().double_value
            kd = self.get_parameter('kd').get_parameter_value().double_value
            speed = self.get_parameter('speed').get_parameter_value().double_value

            steering = -(current_error * kp + (current_error - self.last_error) * kd)
            twist.linear.x = speed
            twist.angular.z = steering
            self.last_error = current_error

            # Draw HUD on the main image
            cv2.line(cv_image, (int(w/2), 0), (int(w/2), h), (255, 0, 0), 2)
            cv2.line(cv_image, (int(w/2), roi_h_start + 10), (cx, roi_h_start + 10), (0, 0, 255), 3)
            
            # Semi-transparent background for text
            overlay = cv_image.copy()
            cv2.rectangle(overlay, (5, 5), (320, 150), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, cv_image, 0.4, 0, cv_image)
            
            # Put Debug info
            cv2.putText(cv_image, f"Steer: {steering:.3f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(cv_image, f"Error: {current_error:.1f}", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(cv_image, f"Kp: {kp:.4f}  Kd: {kd:.4f}", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(cv_image, f"Speed: {speed:.2f}", (15, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(cv_image, f"PID Output: {(current_error * kp + (current_error - self.last_error) * kd):.3f}", (15, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2)
        else:
            twist.linear.x = 0.0
            twist.angular.z = 0.4
            cv2.putText(cv_image, "SEARCHING FOR LANE...", (w//3, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        self.publisher.publish(twist)

        # --- 3. DASHBOARD ASSEMBLY ---
        # Convert single-channel images to BGR so we can stack them
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        # Resize small views to half-width
        small_w = w // 2
        small_h = int(h * 0.4)
        mask_small = cv2.resize(mask_bgr, (small_w, small_h))
        edges_small = cv2.resize(edges_bgr, (small_w, small_h))
        
        # Add labels to the small views
        cv2.putText(mask_small, "Yellow Mask", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(edges_small, "Canny Edges", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Combine bottom views horizontally
        bottom_row = np.hstack((mask_small, edges_small))
        
        # Combine top (Original) and bottom row vertically
        # Ensure they have the same width
        top_view = cv2.resize(cv_image, (w, h))
        dashboard = np.vstack((top_view, bottom_row))

        cv2.imshow("Lane Follower DEBUG DASHBOARD", dashboard)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = DashboardLaneFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
===
#!/usr/bin/env python3
"""
Lane Follower + Homography IPM + PointCloud2
=============================================
1 node duy nhất thực hiện:
  - PID lane following (giữ xe đi giữa làn bằng /cmd_vel)
  - Homography IPM → Bird's-Eye View
  - Publish PointCloud2 (/lane_points) cho Nav2 Costmap

Detect 2 loại vật cản:
  - YELLOW lines  → ranh giới làn (không được vượt qua)
  - GREEN zones   → vùng cấm (không được vào)

Cả 2 đều được chiếu thành điểm 3D "bức tường ảo" trên /lane_points.
Khi nạp vào Nav2 Costmap obstacle_layer, planner (TEB/MPPI) sẽ coi
vạch kẻ đường + vùng cấm như vật cản và tự động tránh.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np
import struct


class DashboardLaneFollower(Node):
    def __init__(self):
        super().__init__('lane_follower')
        self.bridge = CvBridge()

        # --- Publishers ---
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.cloud_pub = self.create_publisher(PointCloud2, '/lane_points', 10)

        # --- Subscriber ---
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10)

        # --- PID Parameters ---
        self.declare_parameter('kp', 0.004)
        self.declare_parameter('kd', 0.002)
        self.declare_parameter('speed', 0.15)

        # --- Homography / BEV Parameters ---
        self.declare_parameter('bev_width', 200)
        self.declare_parameter('bev_height', 200)
        self.declare_parameter('bev_ground_width', 0.6)    # meters
        self.declare_parameter('bev_ground_length', 0.8)    # meters

        # --- PointCloud Parameters ---
        self.declare_parameter('wall_height', 0.15)         # meters
        self.declare_parameter('downsample_step', 3)

        # --- Camera geometry (from URDF) ---
        self.declare_parameter('cam_x_offset', 0.14)        # m forward
        self.declare_parameter('cam_z_height', 0.08)         # m above ground

        # --- HSV Yellow (lane boundary) ---
        self.declare_parameter('yellow_h_low', 15)
        self.declare_parameter('yellow_s_low', 40)
        self.declare_parameter('yellow_v_low', 40)
        self.declare_parameter('yellow_h_high', 45)
        self.declare_parameter('yellow_s_high', 255)
        self.declare_parameter('yellow_v_high', 255)

        # --- HSV Green (forbidden zone) ---
        self.declare_parameter('green_h_low', 35)
        self.declare_parameter('green_s_low', 40)
        self.declare_parameter('green_v_low', 40)
        self.declare_parameter('green_h_high', 85)
        self.declare_parameter('green_s_high', 255)
        self.declare_parameter('green_v_high', 255)

        # --- Enable/Disable features ---
        self.declare_parameter('publish_cloud', True)
        self.declare_parameter('detect_green', True)
        self.declare_parameter('show_debug', True)

        # --- State ---
        self.last_error = 0
        self._H = None
        self._last_img_shape = None
        self._src_pts = None

        self.get_logger().info(
            '🚀 Lane Follower + Homography IPM started. '
            'PID → /cmd_vel  |  PointCloud2 → /lane_points')

    # ==================================================================
    # Parameter helpers
    # ==================================================================
    def _pi(self, name):
        return self.get_parameter(name).get_parameter_value().integer_value

    def _pf(self, name):
        return self.get_parameter(name).get_parameter_value().double_value

    def _pb(self, name):
        return self.get_parameter(name).get_parameter_value().bool_value

    # ==================================================================
    # Homography matrix (cached)
    # ==================================================================
    def _compute_homography(self, img_h, img_w, roi_h_start):
        """
        Compute perspective transform: ROI trapezoid → BEV rectangle.
        Source = trapezoid on the road (near camera).
        Destination = top-down rectangle.
        """
        bev_w = self._pi('bev_width')
        bev_h = self._pi('bev_height')
        roi_h = img_h - roi_h_start

        margin_bottom = int(img_w * 0.05)
        margin_top = int(img_w * 0.30)

        src = np.float32([
            [margin_bottom, roi_h - 1],           # bottom-left
            [img_w - margin_bottom, roi_h - 1],    # bottom-right
            [img_w - margin_top, 0],                # top-right
            [margin_top, 0],                        # top-left
        ])

        dst = np.float32([
            [0, bev_h - 1],
            [bev_w - 1, bev_h - 1],
            [bev_w - 1, 0],
            [0, 0],
        ])

        H = cv2.getPerspectiveTransform(src, dst)
        return H, src

    # ==================================================================
    # BEV mask → 3D points in base_link frame
    # ==================================================================
    def _bev_to_3d_points(self, bev_mask):
        """
        White pixels in BEV → (X, Y, Z) in base_link.
        BEV y=0 far, y=bev_h close.  BEV x=0 right, x=bev_w left.
        base_link: X forward, Y left, Z up.
        """
        bev_h, bev_w = bev_mask.shape[:2]
        step = self._pi('downsample_step')
        wall_z = self._pf('wall_height')
        cam_x = self._pf('cam_x_offset')
        ground_w = self._pf('bev_ground_width')
        ground_l = self._pf('bev_ground_length')

        sx = ground_l / bev_h   # m per pixel forward
        sy = ground_w / bev_w   # m per pixel lateral

        ys, xs = np.where(bev_mask > 0)
        if len(xs) == 0:
            return []

        # Downsample
        idx = np.arange(0, len(xs), step)
        xs, ys = xs[idx], ys[idx]

        X = cam_x + (bev_h - ys).astype(np.float32) * sx
        Y = (bev_w / 2.0 - xs).astype(np.float32) * sy

        return np.column_stack([X, Y, np.full_like(X, wall_z)]).tolist()

    # ==================================================================
    # Build PointCloud2 message
    # ==================================================================
    def _make_pointcloud2(self, points, stamp):
        header = Header()
        header.stamp = stamp
        header.frame_id = 'base_link'

        fields = [
            PointField(name='x', offset=0,
                       datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4,
                       datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8,
                       datatype=PointField.FLOAT32, count=1),
        ]

        point_step = 12
        data = bytearray()
        for p in points:
            data.extend(struct.pack('fff', p[0], p[1], p[2]))

        msg = PointCloud2()
        msg.header = header
        msg.height = 1
        msg.width = len(points)
        msg.fields = fields
        msg.is_bigendian = False
        msg.point_step = point_step
        msg.row_step = point_step * len(points)
        msg.data = bytes(data)
        msg.is_dense = True
        return msg

    # ==================================================================
    # Main callback
    # ==================================================================
    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Bridge Error: {e}")
            return

        # --- 1. COMPUTER VISION PIPELINE ---
        h, w, _ = cv_image.shape
        roi_h_start = int(h * 0.6)
        roi = cv_image[roi_h_start:h, 0:w]

        blurred = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Yellow mask (lane boundary — do not cross)
        yellow_low = np.array([self._pi('yellow_h_low'),
                               self._pi('yellow_s_low'),
                               self._pi('yellow_v_low')])
        yellow_high = np.array([self._pi('yellow_h_high'),
                                self._pi('yellow_s_high'),
                                self._pi('yellow_v_high')])
        yellow_mask = cv2.inRange(hsv, yellow_low, yellow_high)

        # Green mask (forbidden zone — do not enter)
        green_mask = np.zeros_like(yellow_mask)
        if self._pb('detect_green'):
            green_low = np.array([self._pi('green_h_low'),
                                  self._pi('green_s_low'),
                                  self._pi('green_v_low')])
            green_high = np.array([self._pi('green_h_high'),
                                   self._pi('green_s_high'),
                                   self._pi('green_v_high')])
            green_mask = cv2.inRange(hsv, green_low, green_high)

        # Combined obstacle mask (yellow + green = "walls")
        obstacle_mask = cv2.bitwise_or(yellow_mask, green_mask)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        obstacle_mask = cv2.morphologyEx(obstacle_mask, cv2.MORPH_CLOSE, kernel)
        obstacle_mask = cv2.morphologyEx(obstacle_mask, cv2.MORPH_OPEN, kernel)

        # --- 2. PID CONTROL LOGIC (uses yellow_mask only for steering) ---
        M = cv2.moments(yellow_mask)
        twist = Twist()

        if M['m00'] > 0:
            cx = int(M['m10'] / M['m00'])
            current_error = cx - w / 2

            kp = self._pf('kp')
            kd = self._pf('kd')
            speed = self._pf('speed')

            steering = -(current_error * kp +
                         (current_error - self.last_error) * kd)
            twist.linear.x = speed
            twist.angular.z = steering
            self.last_error = current_error

            # Draw HUD on the main image
            cv2.line(cv_image, (int(w/2), 0), (int(w/2), h),
                     (255, 0, 0), 2)
            cv2.line(cv_image, (int(w/2), roi_h_start + 10),
                     (cx, roi_h_start + 10), (0, 0, 255), 3)

            # Semi-transparent background for text
            overlay = cv_image.copy()
            cv2.rectangle(overlay, (5, 5), (350, 175), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, cv_image, 0.4, 0, cv_image)

            cv2.putText(cv_image, f"Steer: {steering:.3f}",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2)
            cv2.putText(cv_image, f"Error: {current_error:.1f}",
                        (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2)
            cv2.putText(cv_image, f"Kp: {kp:.4f}  Kd: {kd:.4f}",
                        (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
            cv2.putText(cv_image, f"Speed: {speed:.2f}",
                        (15, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
            pid_out = current_error * kp + (current_error - self.last_error) * kd
            cv2.putText(cv_image, f"PID: {pid_out:.3f}",
                        (15, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 100, 100), 2)
        else:
            twist.linear.x = 0.0
            twist.angular.z = 0.4
            cv2.putText(cv_image, "SEARCHING FOR LANE...",
                        (w // 3, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 0, 255), 3)

        self.publisher.publish(twist)

        # --- 3. HOMOGRAPHY IPM → BIRD'S-EYE VIEW ---
        cache_key = (h, w)
        if self._H is None or self._last_img_shape != cache_key:
            self._H, self._src_pts = self._compute_homography(
                h, w, roi_h_start)
            self._last_img_shape = cache_key
            self.get_logger().info(
                f'Homography computed for {w}×{h} image')

        bev_w = self._pi('bev_width')
        bev_h = self._pi('bev_height')
        bev_mask = cv2.warpPerspective(
            obstacle_mask, self._H, (bev_w, bev_h))

        # --- 4. BEV → 3D POINTS → PUBLISH POINTCLOUD2 ---
        num_points = 0
        if self._pb('publish_cloud'):
            points = self._bev_to_3d_points(bev_mask)
            num_points = len(points)
            if num_points > 0:
                cloud_msg = self._make_pointcloud2(
                    points, msg.header.stamp)
                self.cloud_pub.publish(cloud_msg)

        # --- 5. DASHBOARD ASSEMBLY ---
        if self._pb('show_debug'):
            # Draw trapezoid on main image
            if self._src_pts is not None:
                pts = self._src_pts.copy()
                pts[:, 1] += roi_h_start
                pts_int = pts.astype(np.int32)
                cv2.polylines(cv_image, [pts_int], True,
                              (0, 255, 0), 2)

            # Cloud point count on HUD
            cv2.putText(cv_image, f"Cloud: {num_points} pts",
                        (15, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 200, 255), 2)

            # Bottom row: Yellow mask | Green mask | BEV
            small_w = w // 3
            small_h = int(h * 0.35)

            # Yellow mask view (cyan tint)
            y_bgr = cv2.cvtColor(yellow_mask, cv2.COLOR_GRAY2BGR)
            y_bgr[:, :, 0] = cv2.add(y_bgr[:, :, 0],
                                       yellow_mask // 2)
            y_small = cv2.resize(y_bgr, (small_w, small_h))
            cv2.putText(y_small, 'Yellow (boundary)',
                        (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 255), 1)

            # Green mask view (green tint)
            g_bgr = cv2.cvtColor(green_mask, cv2.COLOR_GRAY2BGR)
            g_bgr[:, :, 1] = cv2.add(g_bgr[:, :, 1],
                                       green_mask // 2)
            g_small = cv2.resize(g_bgr, (small_w, small_h))
            cv2.putText(g_small, 'Green (forbidden)',
                        (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 0), 1)

            # BEV view (green tint)
            bev_bgr = cv2.cvtColor(bev_mask, cv2.COLOR_GRAY2BGR)
            bev_bgr[:, :, 1] = cv2.add(bev_bgr[:, :, 1],
                                         bev_mask // 2)
            bev_small = cv2.resize(bev_bgr, (small_w, small_h))
            cv2.putText(bev_small, "Bird's-Eye View",
                        (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 0), 1)

            bottom_row = np.hstack((y_small, g_small, bev_small))
            top_view = cv2.resize(cv_image,
                                  (bottom_row.shape[1], h))
            dashboard = np.vstack((top_view, bottom_row))

            cv2.imshow("Lane Follower + IPM Dashboard", dashboard)
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = DashboardLaneFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

```

**Key additions to `lane_follower.py`:**
- Import `PointCloud2`, `PointField`, `Header`, `struct`
- Publisher `/lane_points` (PointCloud2, frame `base_link`)
- HSV params for both yellow + green (12 tunable params)
- `_compute_homography()` — cached perspective transform
- `_bev_to_3d_points()` — BEV pixel → base_link meters
- `_make_pointcloud2()` — manual struct packing
- Dashboard: 3-panel bottom (Yellow | Green | BEV)

### New files (from previous step, still available)

| File | Purpose |
|------|---------|
| [lane_to_costmap.py](file:///home/vinux/dev_ws/src/my_robot_vision/my_robot_vision/lane_to_costmap.py) | Standalone node (alternative — same pipeline, no PID) |
| [lane_costmap.launch.py](file:///home/vinux/dev_ws/src/my_robot_vision/launch/lane_costmap.launch.py) | Launch for standalone node |
| [costmap_params.yaml](file:///home/vinux/dev_ws/src/my_robot_bringup/config/costmap_params.yaml) | Nav2 config reference |

## Cách sử dụng

```bash
# Terminal 1: Gazebo
ros2 launch my_robot_gazebo gazebo_track.launch.py

# Terminal 2: Lane follower (PID + PointCloud2)
source ~/dev_ws/install/setup.bash
ros2 run my_robot_vision lane_follower
```

### Tune HSV at runtime

```bash
# Adjust yellow detection
ros2 param set /lane_follower yellow_h_low 10
ros2 param set /lane_follower yellow_h_high 50

# Enable/disable green zone detection
ros2 param set /lane_follower detect_green false

# Adjust wall height
ros2 param set /lane_follower wall_height 0.2

# Disable cloud publishing (PID only mode)
ros2 param set /lane_follower publish_cloud false
```

### Verify PointCloud2

```bash
ros2 topic echo /lane_points --no-arr
# or open RViz2 → Add PointCloud2 → topic: /lane_points
```

## Build & Verification

```
$ colcon build --packages-select my_robot_vision
Summary: 1 package finished [0.76s]  ✅
```
