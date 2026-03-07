# FINAL: CoppeliaSim Remote API + ROS 2 Camera Publisher (RGBD Sensor Support)
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from Robotic_Arm.rm_robot_interface import *
import random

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

CAM1_COLOR = "/camera1/color/image_raw"
CAM2_COLOR = "/camera2/color/image_raw"
CAM1_DEPTH = "/camera1/depth/image_raw"
CAM2_DEPTH = "/camera2/depth/image_raw"


class CoppeliaSimCameraPublisher(Node):
    def __init__(self):
        super().__init__("coppeliasim_camera_publisher")

        # 1. Connect to CoppeliaSim Remote API
        self.init_zmq()

        # --------------------------
        # Get RGBD camera handles + resolution
        # --------------------------
        # Camera 1/2 (RGBD)
        self.cam1_handle, self.cam1_res = self.init_camera(CAMERA1_PATH)
        self.cam2_handle, self.cam2_res = self.init_camera(CAMERA2_PATH)

        # 2. Initialize ROS 2 publishers (color + depth for each RGBD camera)
        self.cv_bridge = CvBridge()

        self.init_pub()

        self.joints_measure = np.zeros(7, dtype=float)
        self.pose_measure = np.zeros(7, dtype=float)
        self.joint_handles = self.load_joint_handles()
        #   random modification to the objects
        self.rand_object()
#-------------------------------------------------------------------------





        self.init_move_robot()
        self.move_robot()



    def init_zmq(self):
        client = RemoteAPIClient()
        self.sim = client.getObject('sim')
        if self.sim.getSimulationState() == self.sim.simulation_stopped:
            self.get_logger.error("❌ COPPELIASIM SIMULATION IS NOT RUNNING! Click ▶️ button!")

    def init_camera(self,path):
        try:
            cam_handle = self.sim.getObject(path)
            print(f"✅ Found RGBD Camera 1: {path} (handle: {cam_handle})")
            # Get resolution (works for RGBD sensors too)
            cam_res = self.sim.getVisionSensorResolution(cam_handle)
            print(f"📐 RGBD Camera 1 resolution: {cam_res[0]}x{cam_res[1]}")
            return cam_handle, cam_res
        except Exception as e:
            self.get_logger().error(f"❌ RGBD Camera NOT FOUND: {path}")
            self.get_logger().error(f"   Error: {str(e)[:100]}")
            return None, [1280, 720]

    def init_pub(self):
            self.cam1_color_pub = self.create_publisher(Image,CAM1_COLOR , 10)
            self.cam1_depth_pub = self.create_publisher(Image,CAM1_DEPTH , 10)
            # Camera 2: Color + Depth
            self.cam2_color_pub = self.create_publisher(Image, CAM2_COLOR, 10)
            self.cam2_depth_pub = self.create_publisher(Image, CAM2_DEPTH, 10)

            self.last_publish_time = time.time()
            self.get_logger().info("\n✅ RGBD Camera Setup Complete! Publishing:")
            self.get_logger().info(f"   - /camera1/color/image_raw (RGB)   --> {CAM1_COLOR}")
            self.get_logger().info(f"   - /camera1/depth/image_raw (Depth) --> {CAM1_DEPTH}")
            self.get_logger().info(f"   - /camera2/color/image_raw (RGB)   --> {CAM2_COLOR}")
            self.get_logger().info(f"   - /camera2/depth/image_raw (Depth) --> {CAM2_DEPTH}")


    def rand_object(self):
        object_names = {
            # '/Cup':[0.1, 0.1, 0.0, 0.01, 0.01, 0.01],
            '/Asti':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/Cuboid':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/conferenceTable':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/handrail':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/laptop':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/indoorPlant1':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/diningChair1':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/diningChair2':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/Bowl':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/projector':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/indoorPlant2':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/Cup1':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/Cup2':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            '/Cup3':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
            'indoorPlant3':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
        }
        pose = np.zeros(6,dtype=float)
        for key, value in object_names.items():
            hd = self.sim.getObjectHandle(key)
            pose[0:3] = self.sim.getObjectPosition(hd)
            pose[3:6] = self.sim.getObjectOrientation(hd,hd)
            for i in range(3):
                pose[i] += random.uniform(-value[i], value[i])

            self.sim.setObjectPosition(hd, -1, pose[0:3])
            self.sim.setObjectOrientation(hd, hd, pose[3:6])

        self.measure_robot()
        for i in range(7):
            joint_measure = self.joints_measure[i]
            j_randomed = random.uniform(-1, 1) * np.radians(15)  + joint_measure
            self.sim.setJointPosition( self.joint_handles[i], j_randomed )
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