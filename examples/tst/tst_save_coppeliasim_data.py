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



from pathlib import Path
import shutil
from lerobot.datasets.lerobot_dataset import LeRobotDataset

DATASET_REPO_ID = "nicacart/sim_harvest"
LOCAL_DIR = Path.home() / ".cache/huggingface/lerobot/datasets" / DATASET_REPO_ID

if LOCAL_DIR.exists():
    shutil.rmtree(LOCAL_DIR)

FEATURES = {
    "action": {"dtype": "float32", "shape": (6,)},
    "observation.state": {"dtype": "float32", "shape": (7,)},
    "observation.images.cam1_rgb": {
        "dtype": "video",
        "shape": (3, 180, 320)
    },
    "observation.images.cam2_rgb": {
        "dtype": "video",
        "shape": (3, 180, 320)
    },
    "observation.images.cam1_depth": {
        "dtype": "video",
        "shape": (3, 180, 320)
    },
    "observation.images.cam2_depth": {
        "dtype": "video",
        "shape": (3, 180, 320)
    },
    "language_instruction": {"dtype": "string", "shape": (1,)},
}

dataset = LeRobotDataset.create(
    repo_id=DATASET_REPO_ID,
    fps=5,
    root=LOCAL_DIR,
    features=FEATURES,
    robot_type="realman",
)

task_instruction = "Pick up the cup"


# --------------------------
# CONFIG RGBD CAMERA PATHS
# --------------------------
CAMERA1_PATH = "/Asti/rgbd1"
CAMERA2_PATH = "/Asti/realman_75_r/rgbd2"

# Joint config (Realman 75-R joints 1-7)
JOINT_BASE_PATH = "/Asti/realman_75_r/joint"
JOINT_COUNT = 7

#   configure publisher names
CAM1_COLOR = "/camera1/color/image_raw"
CAM2_COLOR = "/camera2/color/image_raw"
CAM1_DEPTH = "/camera1/depth/image_raw"
CAM2_DEPTH = "/camera2/depth/image_raw"

def euler_to_quaternion(roll, pitch, yaw):
    """
    Convert Euler angles (radians) to quaternion [x, y, z, w]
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
    """
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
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


def slerp(q1, q2, t):
    """
    Spherical Linear Interpolation (SLERP) for quaternions
    """
    # Normalize quaternions
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    # Compute dot product
    dot = np.dot(q1, q2)

    # If dot product is negative, invert one quaternion to take the shorter path
    if dot < 0:
        q2 = -q2
        dot = -dot

    # Clamp dot product to avoid numerical issues
    dot = np.clip(dot, -1.0, 1.0)

    # If quaternions are very close, use linear interpolation
    if dot > 0.9995:
        result = q1 + t * (q2 - q1)
        return result / np.linalg.norm(result)

    # Calculate angle between quaternions
    theta_0 = np.arccos(dot)
    theta = theta_0 * t

    # Calculate interpolation
    q3 = q2 - q1 * dot
    q3 = q3 / np.linalg.norm(q3)

    return q1 * np.cos(theta) + q3 * np.sin(theta)


def generate_trajectory(current_position, current_quaternion, desired_position, desired_quaternion, num_steps=50):
    """
    Generate interpolation trajectory from current to desired pose

    Args:
        current_position:
        current_quaternion
        desired_position
        desired_quaternion:
        num_steps: number of interpolation steps (including start and end)

    Returns:
        List of poses: each pose is a tuple (position, quaternion)
    """
    # Extract position and quaternion
    pos_current = np.array(current_position)
    quat_current = np.array(current_quaternion)

    pos_desired = np.array(desired_position)
    quat_desired = np.array(desired_quaternion)

    # Generate trajectory
    trajectory = []

    for i in range(num_steps):
        # Calculate interpolation factor
        t = i / (num_steps - 1)

        # Linear interpolation for position
        pos_interp = pos_current * (1 - t) + pos_desired * t

        # Spherical linear interpolation for orientation
        quat_interp = slerp(quat_current, quat_desired, t)

        # Normalize quaternion
        quat_interp = quat_interp / np.linalg.norm(quat_interp)

        trajectory.append((pos_interp.tolist(), quat_interp.tolist()))

    return trajectory

class CoppeliaSimNode(Node):
    def __init__(self):
        super().__init__("coppeliasim_publisher")
        self.init_zmq()

        # Camera 1/2 (RGBD)
        self.cam1_handle, self.cam1_res = self.init_camera(CAMERA1_PATH)
        self.cam2_handle, self.cam2_res = self.init_camera(CAMERA2_PATH)

        self.cv_bridge = CvBridge()
        # 2. Initialize ROS 2 publishers (color + depth for each RGBD camera)
        self.init_pub()
        self.init_target_hd()

        self.EE_pose = np.zeros(shape=(2,6),dtype=float)
        self.joints_measure = np.zeros(7, dtype=float)
        self.joint_handles = self.load_joint_handles()

        #   random modification to the objects
        self.rand_object()

        t_pos, t_ori = self.set_target()
        # self.move_robot(t_pos, t_ori)

        self.pub_cnt = 0


    def init_zmq(self):
        client = RemoteAPIClient()
        self.sim = client.getObject('sim')
        if self.sim.getSimulationState() == self.sim.simulation_stopped:
            self.get_logger().error("❌ COPPELIASIM SIMULATION IS NOT RUNNING! Click ▶️ button!")

    def init_camera(self,path):
        try:
            cam_handle = self.sim.getObject(path)
            cam_res = self.sim.getVisionSensorResolution(cam_handle)
            print(f"📐 RGBD Camera {path}, handle = {cam_handle}, resolution: {cam_res[0]}x{cam_res[1]}")
            return cam_handle, cam_res
        except Exception as e:
            self.get_logger().error(f"❌ RGBD Camera NOT FOUND: {path}   Error: {str(e)[:100]}")
            return None, [1280, 720]

    def init_pub(self):
            self.cam1_color_pub = self.create_publisher(Image,CAM1_COLOR , 10)
            self.cam1_depth_pub = self.create_publisher(Image,CAM1_DEPTH , 10)

            self.cam2_color_pub = self.create_publisher(Image, CAM2_COLOR, 10)
            self.cam2_depth_pub = self.create_publisher(Image, CAM2_DEPTH, 10)

            self.state_pub = self.create_publisher(Float32MultiArray, '/state_pub', 10)
            self.action_pub = self.create_publisher(Float32MultiArray, '/action_pub', 10)

            self.last_publish_time = time.time()
            self.get_logger().info("\n✅ RGBD Camera Setup Complete! Publishing:")


    def rand_object(self):
        object_names = {
            '/Cup':[0.1, 0.1, 0.0, 0.01, 0.01, 0.01],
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

        #   randomize the position of EE-tip
        pos_tip_tummy = self.sim.getObjectPosition(self.tip, self.base)
        pos_tip_tummy_random = pos_tip_tummy + np.random.uniform(-0.3, 0.3, size=3)
        self.sim.setObjectPosition(self.target, self.base, pos_tip_tummy_random)

        #   randomize the orientation of the EE-tip
        euler_tip_tummy = self.sim.getObjectOrientation(self.tip, self.base)
        quat_tip_tummy = euler_to_quaternion(euler_tip_tummy[0], euler_tip_tummy[1], euler_tip_tummy[2])
        random_axis  = np.array([np.random.uniform(-1, 1), np.random.uniform(-1, 1), np.random.uniform(-1 , 1 ) ])
        random_axis = random_axis / np.linalg.norm(random_axis)
        random_angle_rad = np.radians(np.random.uniform(-15, 15))
        noise_quat = axis_angle_to_quaternion(random_axis, random_angle_rad)
        new_quat = quaternion_multiply(quat_tip_tummy, noise_quat)
        new_euler = quaternion_to_euler(new_quat[0], new_quat[1], new_quat[2], new_quat[3])
        self.sim.setObjectOrientation(self.target, self.base, new_euler)

        #   move from current EE-tip to the randomized pose
        time0 = time.time()
        while sum(abs( euler_tip_tummy - new_euler ) + abs(pos_tip_tummy -  pos_tip_tummy_random )) > 0.01:
            euler_tip_tummy = self.sim.getObjectOrientation(self.tip, self.base)
            time.sleep(1)
            if time.time() - time0 > 10:
                break

        self.EE_pose[0][0:3] = self.sim.getObjectPosition(self.tip, self.base)
        self.EE_pose[0][3:6] = self.sim.getObjectOrientation(self.tip, self.base)
        self.EE_pose[1][0:3] = self.sim.getObjectPosition(self.tip, self.base)
        self.EE_pose[1][3:6] = self.sim.getObjectOrientation(self.tip, self.base)

        print('starting tracking and saving ...')


    def init_target_hd(self):
        self.cup = self.sim.getObject('/Cup')
        self.target = self.sim.getObject('/t_dummy')
        self.base = self.sim.getObject('/Asti/realman_75_r')
        self.tip = self.sim.getObject('/Asti/realman_75_r/dummy')


    def set_target(self):
        pos = self.sim.getObjectPosition(self.cup, self.base)
        pos[1] += 0.05
        ori = self.sim.getObjectOrientation(self.cup, self.base)
        ori[0] += np.pi * 0.75
        ori[1] -= np.pi / 2
        quat = euler_to_quaternion(ori[0], ori[1], ori[2])

        cur_pos = self.sim.getObjectPosition(self.tip, self.base)
        cur_ori = self.sim.getObjectOrientation(self.tip, self.base)
        cur_quat = euler_to_quaternion(cur_ori[0], cur_ori[1], cur_ori[2])

        self.trajectory = generate_trajectory(current_position=cur_pos, current_quaternion=cur_quat,
                                              desired_position=pos, desired_quaternion=quat,num_steps=50)


        return pos, ori


    def move_robot(self, pos, ori):
        self.sim.setObjectPosition(self.target, self.base, pos)
        if len(ori) == 3:
            self.sim.setObjectOrientation(self.target, self.base, ori)
        elif len(ori) == 4:
            self.sim.setObjectOrientation(self.target, self.base, quaternion_to_euler(ori[0], ori[1], ori[2], ori[3]))

    def load_joint_handles(self):
        """Load handles for joints 1-7 (critical for direct control)"""
        joint_handles = []
        for joint_num in range(1, JOINT_COUNT + 1):
            joint_path = f"{JOINT_BASE_PATH}{joint_num}"
            try:
                joint_handle = self.sim.getObject(joint_path)
                joint_handles.append(joint_handle)
            except Exception as e:
                self.get_logger().error(f"❌ Joint {joint_num} NOT FOUND: {joint_path}   Error: {str(e)[:100]}")
                joint_handles.append(None)  # Placeholder for missing joints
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


    def data_pub(self):
        self.pub_cnt += 1
        #   action (dx, dy, dz, drx, dry, drz), next pose in current frame
        self.EE_pose[1][0:3] = self.sim.getObjectPosition(self.tip, self.base)
        self.EE_pose[1][3:6] = self.sim.getObjectOrientation(self.tip, self.base)
        delt_ee = self.calculate_ee_frame_increments(curr_pos=self.EE_pose[0][0:3],curr_euler=self.EE_pose[0][3:6],next_pos=self.EE_pose[1][0:3],next_euler=self.EE_pose[1][3:6])
        self.EE_pose[0] = self.EE_pose[1]

        #   robot state
        EE_pose_quat_global = self.sim.getObjectPose(self.tip, self.cam1_handle )

        #   publish camera data
        for cam_handle,  cam_name in [  (self.cam1_handle, "camera1"),
                                        (self.cam2_handle, "camera2"), ]:
            # RGB
            color_buffer, resX, resY = self.sim.getVisionSensorCharImage(cam_handle)

            color_np = np.frombuffer(color_buffer, dtype=np.uint8)
            color_np = color_np.reshape(resY, resX, 3)
            # color_np = np.rot90(color_np, 2)
            color_np = color_np[::-1, :]

            # Depth
            depth_buffer, depth_resolution = self.sim.getVisionSensorDepth(cam_handle)
            resX_d, resY_d = depth_resolution

            depth_np = np.frombuffer(depth_buffer, dtype=np.float32)
            depth_np = depth_np.reshape(resY_d, resX_d)
            # depth_np = np.rot90(depth_np, 2)
            depth_np = depth_np[::-1, :]

            # normalize depth to 0-255
            depth_norm = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-6)
            depth_uint8 = (depth_norm * 255).astype(np.uint8)

            # convert to 3-channel image
            depth_rgb = np.stack([depth_uint8] * 3, axis=-1)

            if cam_name == "camera1":
                cam1_rgb = color_np
                cam1_depth = depth_rgb

            else:
                cam2_rgb = color_np
                cam2_depth = depth_rgb

        return delt_ee, EE_pose_quat_global, cam1_rgb, cam2_rgb, cam1_depth, cam2_depth



def main(args=None):
    # Initialize ROS 2
    rclpy.init(args=args)
    # Import OpenCV (needed for BGR→RGB conversion)
    global cv2
    import cv2

    Copp_hd = CoppeliaSimNode()
    Copp_hd.get_logger().set_level(rclpy.logging.LoggingSeverity.INFO)

    try:
        for i in range(60):
            if i < 50:
                tra = Copp_hd.trajectory[i]
            else:
                tra = Copp_hd.trajectory[49]
            pos = tra[0]
            quat = tra[1]
            Copp_hd.move_robot(pos, quat)

            action, state, rgb1, rgb2, depth1, depth2 = Copp_hd.data_pub()

            frame = {
                "action": np.array(action, dtype=np.float32),
                "observation.state": np.array(state, dtype=np.float32),
                "observation.images.cam1_rgb": rgb1,
                "observation.images.cam2_rgb": rgb2,
                "observation.images.cam1_depth": depth1,
                "observation.images.cam2_depth": depth2,
                "language_instruction": task_instruction,
                "task": task_instruction,
            }

            dataset.add_frame(frame)

            rclpy.spin_once(Copp_hd, timeout_sec=0.001)

            if Copp_hd.pub_cnt >= 60:
                print('published 60 !')
                break
        dataset.save_episode()
        dataset.finalize()

    except KeyboardInterrupt:
        Copp_hd.get_logger().info("🛑 User interrupted - shutting down...")
    finally:
        Copp_hd.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()