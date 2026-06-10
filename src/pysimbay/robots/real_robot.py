from __future__ import annotations

import time

import numpy as np
from numpy.typing import NDArray

from pysimbay.robots.base import BaseRobot

try:
    import rclpy
    from franka_msgs.action import Move
    from geometry_msgs.msg import WrenchStamped
    from rclpy.action import ActionClient
    from rclpy.duration import Duration
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    from tf2_ros import Buffer
    from tf2_ros import TransformListener
except ImportError:
    rclpy = None


class RealRobot(BaseRobot):
    def __init__(self, dt: float = 0.001):
        if rclpy is None:
            raise ImportError("RealRobot requires ROS 2 Franka dependencies")
        self.dt = dt
        self.joint_names = [f"fr3_joint{i}" for i in range(1, 8)]
        self.current_joints: list[float] | None = None
        self.current_velocities = np.zeros(7)
        self.current_wrench = np.zeros(6)
        self._setup_ros()

    def _setup_ros(self) -> None:
        if not rclpy.ok():
            rclpy.init()
        self.node1 = rclpy.create_node("simbay_real_robot_node")
        self.pub1 = self.node1.create_publisher(JointTrajectory, "/fr3_arm_controller/joint_trajectory", 10)
        self.sub1 = self.node1.create_subscription(JointState, "/joint_states", self.jointstate_callback, 10)
        self.sub_wrench = self.node1.create_subscription(WrenchStamped, "/franka_robot_state_broadcaster/external_wrench_in_base_frame", self.wrench_callback, 10)
        self.gripper_client = ActionClient(self.node1, Move, "/franka_gripper/move")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node1)
        while self.current_joints is None:
            rclpy.spin_once(self.node1, timeout_sec=0.1)
        self.gripper_client.wait_for_server(timeout_sec=5.0)

    def jointstate_callback(self, msg: JointState) -> None:
        try:
            idxs = [msg.name.index(name) for name in self.joint_names]
        except ValueError:
            return
        self.current_joints = [msg.position[i] for i in idxs]
        self.current_velocities = np.array([msg.velocity[i] if len(msg.velocity) > i else 0.0 for i in idxs])

    def wrench_callback(self, msg: WrenchStamped) -> None:
        self.current_wrench = np.array([
            msg.wrench.force.x,
            msg.wrench.force.y,
            msg.wrench.force.z,
            msg.wrench.torque.x,
            msg.wrench.torque.y,
            msg.wrench.torque.z,
        ])

    def move_joints(self, pos: NDArray[np.float64]) -> None:
        msg = JointTrajectory()
        msg.joint_names = self.joint_names
        msg.header.stamp = self.node1.get_clock().now().to_msg()
        point = JointTrajectoryPoint()
        point.positions = list(pos)
        point.time_from_start = Duration(seconds=self.dt).to_msg()
        msg.points = [point]
        self.pub1.publish(msg)

    def move_gripper(self, width: float) -> None:
        if not self.gripper_client.server_is_ready():
            return
        goal = Move.Goal()
        goal.width = float(width)
        goal.speed = 0.1
        future = self.gripper_client.send_goal_async(goal)
        while not future.done():
            self._spin(0.01)
        goal_handle = future.result()
        if goal_handle and goal_handle.accepted:
            rclpy.spin_until_future_complete(self.node1, goal_handle.get_result_async())

    def get_joints_pos(self) -> NDArray[np.float64]:
        self._spin()
        return np.asarray(self.current_joints, dtype=float)

    def get_joints_vel(self) -> NDArray[np.float64]:
        self._spin()
        return np.asarray(self.current_velocities, dtype=float)

    def get_ee_pos(self) -> NDArray[np.float64]:
        self._spin(0.001)
        try:
            trans = self.tf_buffer.lookup_transform("fr3_link0", "fr3_link8", rclpy.time.Time())
        except Exception:
            return np.zeros(3)
        return np.array([trans.transform.translation.x, trans.transform.translation.y, trans.transform.translation.z - 0.1])

    def get_torque_reads(self) -> NDArray[np.float64]:
        self._spin(0.001)
        return self.current_wrench[3:].copy()

    def get_force_reads(self) -> NDArray[np.float64]:
        self._spin(0.001)
        return self.current_wrench[:3].copy()

    def wait_seconds(self, duration: float) -> None:
        time.sleep(duration)

    def _spin(self, timeout: float = 0.01) -> None:
        try:
            rclpy.spin_once(self.node1, timeout_sec=timeout)
        except RuntimeError as exc:
            if "already spinning" not in str(exc):
                raise
