# FINAL: CoppeliaSim Remote API + ROS 2 Camera Publisher (RGBD Sensor Support)
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from Robotic_Arm.rm_robot_interface import *

# --------------------------
# CONFIG (YOUR RGBD CAMERA PATHS!)
# --------------------------
CAMERA1_PATH = "/Asti/rgbd1"  # Your first RGBD camera
CAMERA2_PATH = "/Asti/realman_75_r/rgbd2"  # Your second RGBD camera
PUBLISH_FPS = 10

REFERENCE_FRAME_NAME = "/Asti/realman_75_r/ReferenceFrame"  # Your IK target frame
ROBOT_BASE_NAME = "/Asti/realman_75_r"        # Robot base object name
TARGET_POS_ROBOT_FRAME = [-0.2, -0.520, 0.125]


# Joint config (Realman 75-R joints 1-7)
JOINT_BASE_PATH = "/Asti/realman_75_r/joint"  # Base path for all joints
JOINT_COUNT = 7  # Joints 1-7
# Target joint angles (RADIANS) → adjust these to move the arm
# Example: [joint1, joint2, joint3, joint4, joint5, joint6, joint7]
TARGET_JOINT_ANGLES = [
    np.radians(0),   # joint1: 0°
    np.radians(-30), # joint2: -30°
    np.radians(60),  # joint3: 60°
    np.radians(0),   # joint4: 0°
    np.radians(45),  # joint5: 45°
    np.radians(0),   # joint6: 0°
    np.radians(0)    # joint7: 0°
]
JOINT_VELOCITY = 0.5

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



        #   random modification to the objects
        self.handle_cup = self.sim.getObject("/Cup")
        self.pos_cup = self.sim.getObjectPosition(self.handle_cup, -1)
        if self.pos_cup[0] < 0.075:
            self.pos_cup[0] += 0.01
        else:
            self.pos_cup[0] -= 0.01
        self.sim.setObjectPosition(self.handle_cup, -1, self.pos_cup)
#-------------------------------------------------------------------------
        self.joint_handles = self.load_joint_handles()
        # self.set_joint_positions(TARGET_JOINT_ANGLES)



        self.joints_measure = np.zeros(7,dtype=float)
        self.pose_measure = np.zeros(7,dtype= float)
        self.init_move_robot()
        self.move_robot()

        time.sleep(4)


    def init_move_robot(self):
        self.cup = self.sim.getObject('/Cup')
        self.target = self.sim.getObject('/t_dummy')
        self.base = self.sim.getObject('/Asti/realman_75_r')
        pos_cup = self.sim.getObjectPosition(self.cup, self.base)
        pos_cup[1] += 0.05
        ori_cup = self.sim.getObjectOrientation(self.cup, self.base)
        ori_cup[0] += np.pi * 0.75
        ori_cup[1] -= np.pi / 2
        self.target_pos = pos_cup
        self.target_ori = ori_cup
    def move_robot(self):
        self.sim.setObjectPosition(self.target, self.base, self.target_pos)
        self.sim.setObjectOrientation(self.target, self.base, self.target_ori)

    def load_joint_handles(self):
        """Load handles for joints 1-7 (critical for direct control)"""
        joint_handles = []
        for joint_num in range(1, JOINT_COUNT + 1):
            joint_path = f"{JOINT_BASE_PATH}{joint_num}"
            # joint_path = f"joint{joint_num + 7}"
            try:
                joint_handle = self.sim.getObject(joint_path)
                joint_handles.append(joint_handle)
                self.get_logger().info(f"✅ Found Joint {joint_num}: {joint_path} (handle: {joint_handle})")
            except Exception as e:
                self.get_logger().error(f"❌ Joint {joint_num} NOT FOUND: {joint_path}")
                self.get_logger().error(f"   Error: {str(e)[:100]}")
                joint_handles.append(None)  # Placeholder for missing joints

        # self.init_joint_control(joint_handles)
        return joint_handles

    # def init_joint_control(self,joint_handles):
    #     """Set joints to force/position mode (required for control)"""
    #     for idx, joint_handle in enumerate(joint_handles):
    #         if not joint_handle:
    #             continue
    #         joint_num = idx + 1
    #         try:
    #             # Set joint to force mode (allows position/velocity control)
    #             self.sim.setJointMode(joint_handle, self.sim.jointmode_force)
    #             # Set joint velocity (speed of movement)
    #             self.sim.setJointTargetVelocity(joint_handle, JOINT_VELOCITY)
    #             self.get_logger().info(
    #                 f"✅ Initialized Joint {joint_num} (force mode, velocity: {JOINT_VELOCITY} rad/s)")
    #         except Exception as e:
    #             self.get_logger().error(f"❌ Failed to initialize Joint {joint_num}: {str(e)[:100]}")
    #
    #
    # def set_joint_positions(self, target_angles):
    #     """Send direct joint position commands (main control function)"""
    #     if len(target_angles) != JOINT_COUNT:
    #         self.get_logger().error(f"❌ Invalid joint angle count: got {len(target_angles)}, expected {JOINT_COUNT}")
    #         return
    #
    #     # Send target angles to each joint
    #     for idx, joint_handle in enumerate(self.joint_handles):
    #         joint_num = idx + 1
    #         target_angle = target_angles[idx]
    #         if not joint_handle:
    #             self.get_logger().warn(f"⚠️ Skipping Joint {joint_num} (handle missing)")
    #             continue
    #
    #         try:
    #             # Set joint to target angle (radians)
    #             self.sim.setJointTargetPosition(joint_handle, target_angle)
    #             # Get current angle for feedback
    #             current_angle = self.sim.getJointPosition(joint_handle)
    #             angle_error = abs(target_angle - current_angle)
    #             self.get_logger().info(
    #                 f"🤖 Joint {joint_num}: Target = {np.degrees(target_angle):.1f}° | Current = {np.degrees(current_angle):.1f}° | Error = {np.degrees(angle_error):.2f}°"
    #             )
    #         except Exception as e:
    #             self.get_logger().error(f"❌ Failed to set Joint {joint_num} position: {str(e)[:100]}")

    def measure_robot(self):
        for idx, joint_handle in enumerate(self.joint_handles):
            self.joints_measure[idx] = self.sim.getJointPosition(joint_handle)





    def capture_rgbd_frames(self):

        if self.sim.getSimulationState() == self.sim.simulation_stopped:
            return

        for cam_handle, color_pub, depth_pub, cam_name, fun_name in [
            (self.cam1_handle, self.cam1_color_pub, self.cam1_depth_pub, "camera1", "getJpegImage@/Asti/rgbd1"),
            (self.cam2_handle, self.cam2_color_pub, self.cam2_depth_pub, "camera2", "getJpegImage@/Asti/realman_75_r/rgbd2"),
        ]:

            if not cam_handle:
                continue

            try:
                # =====================================
                # 1️⃣ COLOR IMAGE
                # getVisionSensorCharImage → (buffer, resX, resY)
                # =====================================
                #
                # # =====================================
                # # JPEG RGB IMAGE
                # # =====================================
                #
                # jpeg_bytes = self.sim.callScriptFunction(
                #     "getJpegImage@/Floor/script",
                #     cam_handle
                # )
                #
                # if jpeg_bytes is not None:
                #
                #     np_arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
                #     frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                #
                #     if frame is not None:
                #         img_msg = self.cv_bridge.cv2_to_imgmsg(frame, encoding="bgr8")
                #         img_msg.header.stamp = self.get_clock().now().to_msg()
                #         img_msg.header.frame_id = f"{cam_name}_color"
                #
                #         color_pub.publish(img_msg)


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