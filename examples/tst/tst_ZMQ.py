# FINAL: CoppeliaSim Remote API + ROS 2 Camera Publisher (RGBD Sensor Support)
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

# --------------------------
# CONFIG (YOUR RGBD CAMERA PATHS!)
# --------------------------
CAMERA1_PATH = "/Asti/rgbd1"  # Your first RGBD camera
CAMERA2_PATH = "/Asti/realman_75_r/rgbd2"  # Your second RGBD camera
PUBLISH_FPS = 10


class CoppeliaSimCameraPublisher(Node):
    def __init__(self):
        super().__init__("coppeliasim_camera_publisher")

        # 1. Connect to CoppeliaSim Remote API
        self.client = RemoteAPIClient()
        self.sim = self.client.getObject('sim')
        self.get_logger().info("✅ Connected to CoppeliaSim Remote API!")

        # --------------------------
        # Check simulation state
        # --------------------------
        self.simulation_running = self.sim.getSimulationState() != self.sim.simulation_stopped
        if not self.simulation_running:
            self.get_logger().error("❌ COPPELIASIM SIMULATION IS NOT RUNNING! Click ▶️ button!")
        else:
            self.get_logger().info("✅ CoppeliaSim simulation is RUNNING!")

        # --------------------------
        # Get RGBD camera handles + resolution
        # --------------------------
        self.get_logger().info(f"🔍 Trying to find RGBD Camera 1: {CAMERA1_PATH}")
        self.get_logger().info(f"🔍 Trying to find RGBD Camera 2: {CAMERA2_PATH}")

        # Camera 1 (RGBD)
        try:
            self.cam1_handle = self.sim.getObject(CAMERA1_PATH)
            self.get_logger().info(f"✅ Found RGBD Camera 1: {CAMERA1_PATH} (handle: {self.cam1_handle})")
            # Get resolution (works for RGBD sensors too)
            self.cam1_res = self.sim.getVisionSensorResolution(self.cam1_handle)
            self.get_logger().info(f"📐 RGBD Camera 1 resolution: {self.cam1_res[0]}x{self.cam1_res[1]}")
        except Exception as e:
            self.get_logger().error(f"❌ RGBD Camera 1 NOT FOUND: {CAMERA1_PATH}")
            self.get_logger().error(f"   Error: {str(e)[:100]}")
            self.cam1_handle = None
            self.cam1_res = [1280, 720]

        # Camera 2 (RGBD)
        try:
            self.cam2_handle = self.sim.getObject(CAMERA2_PATH)
            self.get_logger().info(f"✅ Found RGBD Camera 2: {CAMERA2_PATH} (handle: {self.cam2_handle})")
            self.cam2_res = self.sim.getVisionSensorResolution(self.cam2_handle)
            self.get_logger().info(f"📐 RGBD Camera 2 resolution: {self.cam2_res[0]}x{self.cam2_res[1]}")
        except Exception as e:
            self.get_logger().error(f"❌ RGBD Camera 2 NOT FOUND: {CAMERA2_PATH}")
            self.get_logger().error(f"   Error: {str(e)[:100]}")
            self.cam2_handle = None
            self.cam2_res = [1280, 720]

        # 2. Initialize ROS 2 publishers (color + depth for each RGBD camera)
        self.cv_bridge = CvBridge()
        # Camera 1: Color + Depth
        self.cam1_color_pub = self.create_publisher(Image, "/camera1/color/image_raw", 10)
        self.cam1_depth_pub = self.create_publisher(Image, "/camera1/depth/image_raw", 10)
        # Camera 2: Color + Depth
        self.cam2_color_pub = self.create_publisher(Image, "/camera2/color/image_raw", 10)
        self.cam2_depth_pub = self.create_publisher(Image, "/camera2/depth/image_raw", 10)

        self.last_publish_time = time.time()
        self.get_logger().info("\n✅ RGBD Camera Setup Complete! Publishing:")
        self.get_logger().info("   - /camera1/color/image_raw (RGB)")
        self.get_logger().info("   - /camera1/depth/image_raw (Depth)")
        self.get_logger().info("   - /camera2/color/image_raw (RGB)")
        self.get_logger().info("   - /camera2/depth/image_raw (Depth)")

    def capture_rgbd_frames(self):

        if self.sim.getSimulationState() == self.sim.simulation_stopped:
            return

        for cam_handle, color_pub, depth_pub, cam_name in [
            (self.cam1_handle, self.cam1_color_pub, self.cam1_depth_pub, "camera1"),
            (self.cam2_handle, self.cam2_color_pub, self.cam2_depth_pub, "camera2"),
        ]:

            if not cam_handle:
                continue

            try:
                # =====================================
                # 1️⃣ COLOR IMAGE
                # getVisionSensorCharImage → (buffer, resX, resY)
                # =====================================
                color_buffer, resX, resY = self.sim.getVisionSensorCharImage(cam_handle)

                expected_color_size = resX * resY * 3

                if len(color_buffer) == expected_color_size:

                    color_np = np.frombuffer(color_buffer, dtype=np.uint8)
                    color_np = color_np.reshape(resY, resX, 3)

                    # ZMQ returns RGB already
                    color_msg = self.cv_bridge.cv2_to_imgmsg(color_np, encoding="rgb8")
                    color_msg.header.stamp = self.get_clock().now().to_msg()
                    color_msg.header.frame_id = f"{cam_name}_color"

                    color_pub.publish(color_msg)

                else:
                    self.get_logger().error(
                        f"{cam_name}: COLOR size mismatch "
                        f"(got {len(color_buffer)}, expected {expected_color_size})"
                    )

                # =====================================
                # 2️⃣ DEPTH IMAGE
                # getVisionSensorDepth → (buffer, [resX, resY])
                # =====================================
                # =====================================
                # 2️⃣ DEPTH IMAGE (float32 meters)
                # getVisionSensorDepth → (byteBuffer, [resX, resY])
                # =====================================
                depth_buffer, depth_resolution = self.sim.getVisionSensorDepth(cam_handle)
                resX_d, resY_d = depth_resolution

                expected_depth_size = resX_d * resY_d * 4  # 4 bytes per float32

                if len(depth_buffer) == expected_depth_size:

                    depth_np = np.frombuffer(depth_buffer, dtype=np.float32)
                    depth_np = depth_np.reshape(resY_d, resX_d)

                    depth_msg = self.cv_bridge.cv2_to_imgmsg(depth_np, encoding="32FC1")
                    depth_msg.header.stamp = self.get_clock().now().to_msg()
                    depth_msg.header.frame_id = f"{cam_name}_depth"

                    depth_pub.publish(depth_msg)

                else:
                    self.get_logger().error(
                        f"{cam_name}: DEPTH size mismatch "
                        f"(got {len(depth_buffer)}, expected {expected_depth_size})"
                    )

            except Exception as e:
                self.get_logger().error(f"{cam_name} error: {str(e)}")


def main(args=None):
    # Initialize ROS 2
    rclpy.init(args=args)
    # Import OpenCV (needed for BGR→RGB conversion)
    global cv2
    import cv2

    camera_publisher = CoppeliaSimCameraPublisher()
    camera_publisher.get_logger().set_level(rclpy.logging.LoggingSeverity.INFO)

    try:
        while rclpy.ok():
            current_time = time.time()
            # Publish at fixed FPS (10 FPS)
            if (current_time - camera_publisher.last_publish_time) >= 1 / PUBLISH_FPS:
                camera_publisher.capture_rgbd_frames()
                camera_publisher.last_publish_time = current_time
            # Process ROS 2 callbacks
            rclpy.spin_once(camera_publisher, timeout_sec=0.001)
    except KeyboardInterrupt:
        camera_publisher.get_logger().info("🛑 User interrupted - shutting down...")
    finally:
        camera_publisher.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()