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
from std_msgs.msg import Float32MultiArray


# --------------------------
# CONFIG RGBD CAMERA PATHS
# --------------------------
CAMERA1_PATH = "/Asti/rgbd1"
CAMERA2_PATH = "/Asti/realman_75_r/rgbd2"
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

def euler_to_quaternion(roll, pitch, yaw):
    """
    Convert Euler angles (radians) to quaternion [x, y, z, w]
    Compatible with CoppeliaSim's quaternion format (same as Lua's eulerToQuaternion)
    """
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy

    return np.array( [qx, qy, qz, qw])

def quaternion_to_euler(x, y, z, w):
    """
    Convert quaternion [x, y, z, w] to Euler angles (roll, pitch, yaw) in radians
    Compatible with CoppeliaSim's quaternionToEuler
    """
    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array(  [roll, pitch, yaw] )

def axis_angle_to_quaternion(axis, angle):
    """
    Convert axis-angle (axis = [x,y,z], angle = radians) to quaternion [x,y,z,w]
    """
    axis = np.array(axis) / np.linalg.norm(axis)  # Normalize axis
    half_angle = angle * 0.5
    sin_half = np.sin(half_angle)
    return np.array(    [
                            axis[0] * sin_half,
                            axis[1] * sin_half,
                            axis[2] * sin_half,
                            np.cos(half_angle)
                        ]
                    )

def quaternion_multiply(q1, q2):
    """
    Multiply two quaternions (q1 * q2) - applies rotation q2 to q1
    q1, q2: [x, y, z, w]
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2

    return np.array( [x, y, z, w] )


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
        self.init_target_hd()


        self.EE_pose = np.zeros(shape=(2,6),dtype=float)
        self.joints_measure = np.zeros(7, dtype=float)
        self.joint_handles = self.load_joint_handles()
        #   random modification to the objects
        self.rand_object()

        self.set_target()

        self.move_robot()

        self.pub_cnt = 0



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

            self.state_action_pub = self.create_publisher(
            Float32MultiArray,
            '/state_action_pub',
            10)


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
            '/indoorPlant3':[0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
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

        pos_tip_tummy = self.sim.getObjectPosition(self.sim.getObject('/Asti/realman_75_r/dummy'), self.base)
        pos_tip_tummy_random = pos_tip_tummy + np.random.uniform(-0.3, 0.3, size=3)
        self.sim.setObjectPosition(self.target, self.base, pos_tip_tummy_random)

        euler_tip_tummy = self.sim.getObjectOrientation(self.sim.getObject('/Asti/realman_75_r/dummy'), self.base)
        quat_tip_tummy = euler_to_quaternion(euler_tip_tummy[0], euler_tip_tummy[1], euler_tip_tummy[2])

        random_axis  = np.array([np.random.uniform(-1, 1), np.random.uniform(-1, 1), np.random.uniform(-1 , 1 ) ])
        random_axis = random_axis / np.linalg.norm(random_axis)
        random_angle_rad = np.radians(np.random.uniform(-15, 15))
        noise_quat = axis_angle_to_quaternion(random_axis, random_angle_rad)

        new_quat = quaternion_multiply(quat_tip_tummy, noise_quat)
        new_euler = quaternion_to_euler(new_quat[0], new_quat[1], new_quat[2], new_quat[3])

        self.sim.setObjectOrientation(self.target, self.base, new_euler)

        time0 = time.time()
        print(f'original euler = {euler_tip_tummy},\n target euler = {new_euler}')
        while sum(abs( euler_tip_tummy - new_euler ) + abs(pos_tip_tummy -  pos_tip_tummy_random )) > 0.01:
            print(f'delt = {sum(abs( euler_tip_tummy - new_euler ) + abs(pos_tip_tummy -  pos_tip_tummy_random ))}')
            euler_tip_tummy = self.sim.getObjectOrientation(self.sim.getObject('/Asti/realman_75_r/dummy'), self.base)
            # print(f'current pos = {euler_tip_tummy}')
            time.sleep(1)
            if time.time() - time0 > 10:
                break

        self.EE_pose[0][0:3] = self.sim.getObjectPosition(self.sim.getObject('/Asti/realman_75_r/dummy'), self.base)
        self.EE_pose[0][3:6] = self.sim.getObjectOrientation(self.sim.getObject('/Asti/realman_75_r/dummy'), self.base)
        self.EE_pose[1][0:3] = self.sim.getObjectPosition(self.sim.getObject('/Asti/realman_75_r/dummy'), self.base)
        self.EE_pose[1][3:6] = self.sim.getObjectOrientation(self.sim.getObject('/Asti/realman_75_r/dummy'), self.base)

        print(f'after random, the joint angles are: {self.measure_robot()}')

    def init_target_hd(self):
        self.cup = self.sim.getObject('/Cup')
        self.target = self.sim.getObject('/t_dummy')
        self.base = self.sim.getObject('/Asti/realman_75_r')


    def set_target(self):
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
        return self.joints_measure

    def calculate_ee_frame_increments(self, curr_pos, curr_euler, next_pos, next_euler):
        """
        Calculate Δposition and Δeuler (roll/pitch/yaw) in EE current frame using CoppeliaSim API.
        Args:
            curr_pos: [x,y,z] → Current EE position (base frame, m)
            curr_euler: [roll,pitch,yaw] → Current EE euler (base frame, rad)
            next_pos: [x,y,z] → Next EE position (base frame, m)
            next_euler: [roll,pitch,yaw] → Next EE euler (base frame, rad)
        Returns:
            delta_pos_ee: [Δx, Δy, Δz] → Linear increments (EE frame, m)
            delta_euler_ee: [Δroll, Δpitch, Δyaw] → Euler increments (EE frame, rad)
        """
        import math  # For degree conversion (optional)

        # Step 1: Build transformation matrices for current/next EE (base frame)
        T_base_curr = self.sim.buildMatrix(curr_pos, curr_euler)  # 12-element matrix
        T_base_next = self.sim.buildMatrix(next_pos, next_euler)  # 12-element matrix

        # Step 2: Invert the current EE matrix (convert base frame → current EE frame)
        T_curr_base = self.sim.getMatrixInverse(T_base_curr)

        # Step 3: Compute relative matrix (current EE → next EE)
        # CoppeliaSim's matrix multiplication: sim.multiplyMatrices(matA, matB) = matA * matB
        T_curr_next = self.sim.multiplyMatrices(T_curr_base, T_base_next)

        # Step 4: Extract Δposition from the relative matrix (EE frame)
        # CoppeliaSim matrix format: [Vx0, Vy0, Vz0, P0, Vx1, Vy1, Vz1, P1, Vx2, Vy2, Vz2, P2]
        # Position components are at indices 3,7,11 (P0=Δx, P1=Δy, P2=Δz)
        delta_pos_ee = [
            T_curr_next[3],  # Δx (EE frame)
            T_curr_next[7],  # Δy (EE frame)
            T_curr_next[11]  # Δz (EE frame)
        ]

        # Step 5: Extract Δeuler from the relative matrix (EE frame)
        delta_euler_ee = self.sim.getEulerAnglesFromMatrix(T_curr_next)

        return delta_pos_ee + delta_euler_ee


    def capture_rgbd_frames(self):

        if self.sim.getSimulationState() == self.sim.simulation_stopped:
            return

        self.pub_cnt += 1

        #   action (dx, dy, dz, drx, dry, drz)
        self.EE_pose[1][0:3] = self.sim.getObjectPosition(self.sim.getObject('/Asti/realman_75_r/dummy'), self.base)
        self.EE_pose[1][3:6] = self.sim.getObjectOrientation(self.sim.getObject('/Asti/realman_75_r/dummy'), self.base)
        delt_ee = self.calculate_ee_frame_increments(curr_pos=self.EE_pose[0][0:3],curr_euler=self.EE_pose[0][3:6],next_pos=self.EE_pose[1][0:3],next_euler=self.EE_pose[1][3:6])
        self.EE_pose[0][0:3] = self.EE_pose[1][0:3]
        self.EE_pose[0][3:6] = self.EE_pose[1][3:6]

        self.get_logger().info(f"sum of EE_pose: {sum(abs(np.array(delt_ee) ))}")

        #   robot state
        EE_pose_quat_global = self.sim.buildPose(self.EE_pose[1][0:3],self.EE_pose[1][3:6])

        msg = Float32MultiArray()
        msg.data = EE_pose_quat_global + delt_ee


        self.state_action_pub.publish(msg)



        for cam_handle, color_pub, depth_pub, cam_name in [
            (self.cam1_handle, self.cam1_color_pub, self.cam1_depth_pub, "camera1"),
            (self.cam2_handle, self.cam2_color_pub, self.cam2_depth_pub, "camera2"),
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

            if camera_publisher.pub_cnt >= 50:
                print('published 50 !')
                break
    except KeyboardInterrupt:
        camera_publisher.get_logger().info("🛑 User interrupted - shutting down...")
    finally:
        camera_publisher.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()