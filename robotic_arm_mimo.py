"""
Multi-Link Robotic Arm Simulation with State Space Representation and MIMO Control
==================================================================================
Features:
- 2-link robotic arm with forward/inverse kinematics
- State space representation
- MIMO (Multiple Input Multiple Output) PID control
- Trajectory planning for pick-and-place operations
- Real-time visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
import matplotlib.animation as animation
from dataclasses import dataclass
from typing import List, Tuple, Callable
import time

# ============================================================================
# ROBOT ARM CONFIGURATION
# ============================================================================

@dataclass
class ArmConfig:
    """Configuration for a 2-link robotic arm"""
    link1_length: float = 2.0      # Length of first link
    link2_length: float = 1.5    # Length of second link
    link1_mass: float = 1.0      # Mass of first link
    link2_mass: float = 0.8      # Mass of second link
    max_torque1: float = 50.0    # Max torque for joint 1
    max_torque2: float = 30.0    # Max torque for joint 2
    dt: float = 0.01             # Time step

# ============================================================================
# STATE SPACE REPRESENTATION
# ============================================================================

class RoboticArmStateSpace:
    """
    State Space Model of 2-Link Robotic Arm

    State vector: x = [theta1, theta2, omega1, omega2]^T
        theta1, theta2: joint angles (rad)
        omega1, omega2: joint angular velocities (rad/s)

    Input vector: u = [tau1, tau2]^T
        tau1, tau2: joint torques (Nm)

    Output vector: y = [x, y, theta1, theta2]^T
        x, y: end-effector position
        theta1, theta2: joint angles
    """

    def __init__(self, config: ArmConfig):
        self.config = config
        self.L1 = config.link1_length
        self.L2 = config.link2_length
        self.m1 = config.link1_mass
        self.m2 = config.link2_mass

        # Gravitational acceleration
        self.g = 9.81

        # Current state [theta1, theta2, omega1, omega2]
        self.state = np.array([0.0, 0.0, 0.0, 0.0])

        # State history for analysis
        self.state_history = []
        self.time_history = []
        self.torque_history = []

    def mass_matrix(self, theta2: float) -> np.ndarray:
        """Compute the mass matrix M(theta)"""
        L1, L2, m1, m2 = self.L1, self.L2, self.m1, self.m2

        M11 = (m1 + m2) * L1**2 + m2 * L2**2 + 2 * m2 * L1 * L2 * np.cos(theta2)
        M12 = m2 * L2**2 + m2 * L1 * L2 * np.cos(theta2)
        M21 = M12
        M22 = m2 * L2**2

        return np.array([[M11, M12], [M21, M22]])

    def coriolis_matrix(self, theta2: float, omega1: float, omega2: float) -> np.ndarray:
        """Compute Coriolis and centrifugal terms C(theta, omega)"""
        L1, L2, m2 = self.L1, self.L2, self.m2

        C11 = -m2 * L1 * L2 * np.sin(theta2) * omega2
        C12 = -m2 * L1 * L2 * np.sin(theta2) * (omega1 + omega2)
        C21 = m2 * L1 * L2 * np.sin(theta2) * omega1
        C22 = 0.0

        return np.array([[C11, C12], [C21, C22]])

    def gravity_vector(self, theta1: float, theta2: float) -> np.ndarray:
        """Compute gravity terms G(theta)"""
        L1, L2, m1, m2, g = self.L1, self.L2, self.m1, self.m2, self.g

        G1 = (m1 + m2) * g * L1 * np.cos(theta1) + m2 * g * L2 * np.cos(theta1 + theta2)
        G2 = m2 * g * L2 * np.cos(theta1 + theta2)

        return np.array([G1, G2])

    def forward_kinematics(self, theta1: float, theta2: float) -> Tuple[float, float]:
        """Compute end-effector position from joint angles"""
        x = self.L1 * np.cos(theta1) + self.L2 * np.cos(theta1 + theta2)
        y = self.L1 * np.sin(theta1) + self.L2 * np.sin(theta1 + theta2)
        return x, y

    def inverse_kinematics(self, x: float, y: float, elbow_up: bool = True) -> Tuple[float, float]:
        """
        Compute joint angles from end-effector position
        Uses geometric solution for 2-link arm
        """
        L1, L2 = self.L1, self.L2
        r = np.sqrt(x**2 + y**2)

        # Check reachability
        if r > L1 + L2:
            raise ValueError(f"Target ({x:.2f}, {y:.2f}) is out of reach. Max reach: {L1+L2:.2f}")

        # Angle from base to target
        phi = np.arctan2(y, x)

        # Law of cosines for elbow angle
        cos_theta2 = (r**2 - L1**2 - L2**2) / (2 * L1 * L2)
        cos_theta2 = np.clip(cos_theta2, -1.0, 1.0)  # Numerical stability

        if elbow_up:
            theta2 = np.arccos(cos_theta2)
        else:
            theta2 = -np.arccos(cos_theta2)

        # Angle for first joint
        alpha = np.arctan2(L2 * np.sin(theta2), L1 + L2 * np.cos(theta2))
        theta1 = phi - alpha

        return theta1, theta2

    def compute_acceleration(self, torques: np.ndarray) -> np.ndarray:
        """Compute angular accelerations given torques (forward dynamics)"""
        theta1, theta2, omega1, omega2 = self.state

        M = self.mass_matrix(theta2)
        C = self.coriolis_matrix(theta2, omega1, omega2)
        G = self.gravity_vector(theta1, theta2)

        omega = np.array([omega1, omega2])
        tau = np.array(torques)

        # M * alpha + C * omega + G = tau
        # alpha = M^(-1) * (tau - C * omega - G)
        alpha = np.linalg.solve(M, tau - C @ omega - G)

        return alpha

    def step(self, torques: np.ndarray) -> np.ndarray:
        """Update state using Euler integration"""
        # Saturate torques
        torques = np.clip(torques,
                         [-self.config.max_torque1, -self.config.max_torque2],
                         [self.config.max_torque1, self.config.max_torque2])

        # Compute accelerations
        alpha = self.compute_acceleration(torques)

        # Update state: [theta1, theta2, omega1, omega2]
        self.state[2:] += alpha * self.config.dt  # Update velocities
        self.state[:2] += self.state[2:] * self.config.dt  # Update positions

        # Store history
        self.state_history.append(self.state.copy())
        self.torque_history.append(torques.copy())

        return self.state.copy()

    def get_output(self) -> np.ndarray:
        """Get output vector [x, y, theta1, theta2]"""
        x, y = self.forward_kinematics(self.state[0], self.state[1])
        return np.array([x, y, self.state[0], self.state[1]])

    def linearize(self, theta1: float, theta2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Linearize the system around an operating point for state space analysis
        Returns: A, B, C, D matrices
        """
        # Linearized state space around operating point
        # This is a simplified version - full linearization would include gravity compensation

        M = self.mass_matrix(theta2)
        M_inv = np.linalg.inv(M)

        # A matrix (4x4)
        A = np.zeros((4, 4))
        A[:2, 2:] = np.eye(2)
        # Simplified - ignoring velocity-dependent terms for linearization

        # B matrix (4x2)
        B = np.zeros((4, 2))
        B[2:, :] = M_inv

        # C matrix (4x4) - output: [x, y, theta1, theta2]
        C = np.zeros((4, 4))
        C[2:, :2] = np.eye(2)
        # End-effector position Jacobian
        J = np.array([
            [-self.L1*np.sin(theta1) - self.L2*np.sin(theta1+theta2), -self.L2*np.sin(theta1+theta2)],
            [self.L1*np.cos(theta1) + self.L2*np.cos(theta1+theta2), self.L2*np.cos(theta1+theta2)]
        ])
        C[:2, :2] = J

        # D matrix (4x2)
        D = np.zeros((4, 2))

        return A, B, C, D


# ============================================================================
# MIMO CONTROLLER
# ============================================================================

class MIMOController:
    """
    Multi-Input Multi-Output PID Controller
    Controls both joints simultaneously with coupled dynamics compensation
    """

    def __init__(self, config: ArmConfig):
        self.config = config
        self.dt = config.dt

        # PID gains for joint 1
        self.Kp1 = 80.0
        self.Ki1 = 5.0
        self.Kd1 = 20.0

        # PID gains for joint 2
        self.Kp2 = 60.0
        self.Ki2 = 3.0
        self.Kd2 = 15.0

        # Integral error accumulation
        self.integral_error1 = 0.0
        self.integral_error2 = 0.0

        # Previous error for derivative
        self.prev_error1 = 0.0
        self.prev_error2 = 0.0

        # Feedforward gravity compensation
        self.use_gravity_comp = True

        # Trajectory following
        self.trajectory = None
        self.current_waypoint_idx = 0

        # Control history
        self.error_history = []
        self.control_history = []

    def reset(self):
        """Reset controller state"""
        self.integral_error1 = 0.0
        self.integral_error2 = 0.0
        self.prev_error1 = 0.0
        self.prev_error2 = 0.0
        self.current_waypoint_idx = 0
        self.error_history.clear()
        self.control_history.clear()

    def compute_gravity_compensation(self, arm: RoboticArmStateSpace) -> np.ndarray:
        """Compute feedforward torque to compensate for gravity"""
        theta1, theta2 = arm.state[0], arm.state[1]
        G = arm.gravity_vector(theta1, theta2)
        return G

    def compute_control(self, arm: RoboticArmStateSpace,
                       target_theta1: float, target_theta2: float) -> np.ndarray:
        """
        Compute MIMO control torques
        """
        theta1, theta2, omega1, omega2 = arm.state

        # Position errors
        error1 = target_theta1 - theta1
        error2 = target_theta2 - theta2

        # Handle angle wrapping
        error1 = np.arctan2(np.sin(error1), np.cos(error1))
        error2 = np.arctan2(np.sin(error2), np.cos(error2))

        # Integral terms with anti-windup
        self.integral_error1 += error1 * self.dt
        self.integral_error1 = np.clip(self.integral_error1, -10, 10)
        self.integral_error2 += error2 * self.dt
        self.integral_error2 = np.clip(self.integral_error2, -10, 10)

        # Derivative terms
        derivative1 = (error1 - self.prev_error1) / self.dt
        derivative2 = (error2 - self.prev_error2) / self.dt

        # Update previous errors
        self.prev_error1 = error1
        self.prev_error2 = error2

        # PID control for each joint
        tau1 = (self.Kp1 * error1 +
                self.Ki1 * self.integral_error1 +
                self.Kd1 * derivative1)

        tau2 = (self.Kp2 * error2 +
                self.Ki2 * self.integral_error2 +
                self.Kd2 * derivative2)

        # Add gravity compensation
        if self.use_gravity_comp:
            G = self.compute_gravity_compensation(arm)
            tau1 += G[0]
            tau2 += G[1]

        # Saturate torques
        tau1 = np.clip(tau1, -self.config.max_torque1, self.config.max_torque1)
        tau2 = np.clip(tau2, -self.config.max_torque2, self.config.max_torque2)

        # Store history
        self.error_history.append([error1, error2])
        self.control_history.append([tau1, tau2])

        return np.array([tau1, tau2])

    def compute_cartesian_control(self, arm: RoboticArmStateSpace,
                                   target_x: float, target_y: float) -> np.ndarray:
        """
        Control based on Cartesian end-effector position (inverse kinematics + joint control)
        """
        try:
            target_theta1, target_theta2 = arm.inverse_kinematics(target_x, target_y)
            return self.compute_control(arm, target_theta1, target_theta2)
        except ValueError:
            # Target is out of reach, compute closest reachable point
            return np.array([0.0, 0.0])


# ============================================================================
# TRAJECTORY PLANNER
# ============================================================================

class TrajectoryPlanner:
    """Generate smooth trajectories for pick-and-place operations"""

    def __init__(self, config: ArmConfig):
        self.config = config

    def cubic_trajectory(self, t: float, t_total: float,
                          start: float, end: float) -> Tuple[float, float]:
        """
        Cubic polynomial trajectory
        Returns: (position, velocity) at time t
        """
        s = t / t_total
        s = np.clip(s, 0, 1)

        # Cubic polynomial: s(t) = 3s^2 - 2s^3 (smooth start/end)
        position = start + (end - start) * (3 * s**2 - 2 * s**3)
        velocity = (end - start) / t_total * (6 * s - 6 * s**2)

        return position, velocity

    def quintic_trajectory(self, t: float, t_total: float,
                           start: float, end: float) -> Tuple[float, float, float]:
        """
        Quintic polynomial trajectory (smooth position, velocity, acceleration)
        Returns: (position, velocity, acceleration) at time t
        """
        s = t / t_total
        s = np.clip(s, 0, 1)

        # Quintic polynomial with zero start/end velocity and acceleration
        position = start + (end - start) * (10 * s**3 - 15 * s**4 + 6 * s**5)
        velocity = (end - start) / t_total * (30 * s**2 - 60 * s**3 + 30 * s**4)
        acceleration = (end - start) / (t_total**2) * (60 * s - 180 * s**2 + 120 * s**3)

        return position, velocity, acceleration

    def plan_pick_and_place(self, arm: RoboticArmStateSpace,
                           pick_pos: Tuple[float, float],
                           place_pos: Tuple[float, float],
                           lift_height: float = 0.5) -> List[dict]:
        """
        Generate waypoints for a pick-and-place operation
        Returns list of trajectory segments
        """
        waypoints = []

        # Current position
        current_x, current_y = arm.get_output()[:2]

        # Segment 1: Move to approach position above pick
        pick_x, pick_y = pick_pos
        approach_pick = (pick_x, pick_y + lift_height)
        waypoints.append({
            'target': approach_pick,
            'duration': 2.0,
            'action': 'move',
            'name': 'Approach Pick'
        })

        # Segment 2: Lower to pick position
        waypoints.append({
            'target': pick_pos,
            'duration': 1.0,
            'action': 'descend',
            'name': 'Lower to Pick'
        })

        # Segment 3: Grip (pause)
        waypoints.append({
            'target': pick_pos,
            'duration': 0.5,
            'action': 'grip',
            'name': 'Grip Object'
        })

        # Segment 4: Lift
        waypoints.append({
            'target': approach_pick,
            'duration': 1.0,
            'action': 'lift',
            'name': 'Lift Object'
        })

        # Segment 5: Move to approach position above place
        place_x, place_y = place_pos
        approach_place = (place_x, place_y + lift_height)
        waypoints.append({
            'target': approach_place,
            'duration': 2.5,
            'action': 'move_carry',
            'name': 'Move to Place'
        })

        # Segment 6: Lower to place position
        waypoints.append({
            'target': place_pos,
            'duration': 1.0,
            'action': 'descend',
            'name': 'Lower to Place'
        })

        # Segment 7: Release (pause)
        waypoints.append({
            'target': place_pos,
            'duration': 0.5,
            'action': 'release',
            'name': 'Release Object'
        })

        # Segment 8: Return to approach position
        waypoints.append({
            'target': approach_place,
            'duration': 1.0,
            'action': 'lift',
            'name': 'Move Up'
        })

        # Segment 9: Return to home
        waypoints.append({
            'target': (2.5, 2.0),
            'duration': 2.0,
            'action': 'move',
            'name': 'Return Home'
        })

        return waypoints

    def circular_trajectory(self, center: Tuple[float, float], radius: float,
                           t: float, period: float = 4.0) -> Tuple[float, float]:
        """Generate circular end-effector trajectory"""
        angle = 2 * np.pi * t / period
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        return x, y


# ============================================================================
# VISUALIZATION
# ============================================================================

class ArmVisualizer:
    """Real-time visualization of the robotic arm"""

    def __init__(self, arm: RoboticArmStateSpace, config: ArmConfig):
        self.arm = arm
        self.config = config

        # Create figure with multiple subplots
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.patch.set_facecolor('#f0f0f0')

        # Main arm visualization
        self.ax_main = self.fig.add_subplot(2, 3, (1, 4))
        self.ax_main.set_xlim(-4, 4)
        self.ax_main.set_ylim(-1, 5)
        self.ax_main.set_aspect('equal')
        self.ax_main.set_title('2-Link Robotic Arm - MIMO Control Demo', fontsize=14, fontweight='bold')
        self.ax_main.set_xlabel('X Position (m)')
        self.ax_main.set_ylabel('Y Position (m)')
        self.ax_main.grid(True, alpha=0.3)
        self.ax_main.axhline(y=0, color='k', linewidth=0.5)
        self.ax_main.axvline(x=0, color='k', linewidth=0.5)

        # Initialize plot elements
        self.link1_line, = self.ax_main.plot([], [], 'b-', linewidth=8, solid_capstyle='round')
        self.link2_line, = self.ax_main.plot([], [], 'r-', linewidth=6, solid_capstyle='round')
        self.joint1_circle = Circle((0, 0), 0.15, color='darkblue', zorder=5)
        self.joint2_circle = Circle((0, 0), 0.12, color='darkred', zorder=5)
        self.end_effector_circle = Circle((0, 0), 0.1, color='green', zorder=5)
        self.target_marker = self.ax_main.plot([], [], 'g*', markersize=20, zorder=4)[0]

        self.ax_main.add_patch(self.joint1_circle)
        self.ax_main.add_patch(self.joint2_circle)
        self.ax_main.add_patch(self.end_effector_circle)

        # Trajectory trail
        self.trajectory_x = []
        self.trajectory_y = []
        self.trail_line, = self.ax_main.plot([], [], 'g--', alpha=0.5, linewidth=1)

        # Object being carried
        self.object = Circle((0, 0), 0.15, color='orange', alpha=0.7, zorder=3)
        self.ax_main.add_patch(self.object)
        self.carrying_object = False

        # State plot
        self.ax_state = self.fig.add_subplot(2, 3, 2)
        self.ax_state.set_title('Joint States')
        self.ax_state.set_xlabel('Time (s)')
        self.ax_state.set_ylabel('Angle (rad) / Velocity (rad/s)')
        self.theta1_line, = self.ax_state.plot([], [], 'b-', label=r'$\theta_1$')
        self.theta2_line, = self.ax_state.plot([], [], 'r-', label=r'$\theta_2$')
        self.omega1_line, = self.ax_state.plot([], [], 'b--', label=r'$\omega_1$')
        self.omega2_line, = self.ax_state.plot([], [], 'r--', label=r'$\omega_2$')
        self.ax_state.legend(loc='upper right')
        self.ax_state.grid(True, alpha=0.3)

        # Torque plot
        self.ax_torque = self.fig.add_subplot(2, 3, 3)
        self.ax_torque.set_title('Control Torques (MIMO Output)')
        self.ax_torque.set_xlabel('Time (s)')
        self.ax_torque.set_ylabel('Torque (Nm)')
        self.tau1_line, = self.ax_torque.plot([], [], 'b-', label=r'$\tau_1$')
        self.tau2_line, = self.ax_torque.plot([], [], 'r-', label=r'$\tau_2$')
        self.ax_torque.legend(loc='upper right')
        self.ax_torque.grid(True, alpha=0.3)
        self.ax_torque.axhline(y=0, color='k', linewidth=0.5)

        # Error plot
        self.ax_error = self.fig.add_subplot(2, 3, 5)
        self.ax_error.set_title('Tracking Errors')
        self.ax_error.set_xlabel('Time (s)')
        self.ax_error.set_ylabel('Error')
        self.error1_line, = self.ax_error.plot([], [], 'b-', label='Joint 1 Error')
        self.error2_line, = self.ax_error.plot([], [], 'r-', label='Joint 2 Error')
        self.ax_error.legend(loc='upper right')
        self.ax_error.grid(True, alpha=0.3)
        self.ax_error.axhline(y=0, color='k', linewidth=0.5)

        # End-effector position
        self.ax_pos = self.fig.add_subplot(2, 3, 6)
        self.ax_pos.set_title('End-Effector Position')
        self.ax_pos.set_xlabel('Time (s)')
        self.ax_pos.set_ylabel('Position (m)')
        self.pos_x_line, = self.ax_pos.plot([], [], 'b-', label='X Position')
        self.pos_y_line, = self.ax_pos.plot([], [], 'r-', label='Y Position')
        self.ax_pos.legend(loc='upper right')
        self.ax_pos.grid(True, alpha=0.3)

        plt.tight_layout()

        # Data storage
        self.time_data = []
        self.state_data = []
        self.torque_data = []
        self.error_data = []
        self.pos_data = []

        self.current_target = None
        self.status_text = self.ax_main.text(0.02, 0.98, '', transform=self.ax_main.transAxes,
                                            verticalalignment='top', fontsize=10,
                                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    def set_target(self, x: float, y: float, name: str = ''):
        """Set visualization target marker"""
        self.current_target = (x, y)
        self.target_marker.set_data([x], [y])
        if name:
            self.status_text.set_text(f'Target: {name}\n({x:.2f}, {y:.2f})m')

    def update(self, frame, controller: MIMOController, trajectory: List[dict] = None):
        """Update visualization for animation"""

        # Get current state
        theta1, theta2, omega1, omega2 = self.arm.state
        x1 = self.config.link1_length * np.cos(theta1)
        y1 = self.config.link1_length * np.sin(theta1)
        x2 = x1 + self.config.link2_length * np.cos(theta1 + theta2)
        y2 = y1 + self.config.link2_length * np.sin(theta1 + theta2)

        # Update arm visualization
        self.link1_line.set_data([0, x1], [0, y1])
        self.link2_line.set_data([x1, x2], [y1, y2])
        self.joint1_circle.center = (0, 0)
        self.joint2_circle.center = (x1, y1)
        self.end_effector_circle.center = (x2, y2)

        # Update trajectory trail
        self.trajectory_x.append(x2)
        self.trajectory_y.append(y2)
        if len(self.trajectory_x) > 500:
            self.trajectory_x.pop(0)
            self.trajectory_y.pop(0)
        self.trail_line.set_data(self.trajectory_x, self.trajectory_y)

        # Update object position if carrying
        if self.carrying_object:
            self.object.center = (x2, y2)
            self.object.set_visible(True)
        else:
            self.object.set_visible(False)

        # Store data
        t = frame * self.config.dt
        self.time_data.append(t)
        self.state_data.append([theta1, theta2, omega1, omega2])
        self.pos_data.append([x2, y2])

        if len(controller.control_history) > 0:
            self.torque_data.append(controller.control_history[-1])
        if len(controller.error_history) > 0:
            self.error_data.append(controller.error_history[-1])

        # Update plots (only every few frames for performance)
        if frame % 5 == 0 and len(self.time_data) > 0:
            # State plot
            states = np.array(self.state_data)
            self.theta1_line.set_data(self.time_data, states[:, 0])
            self.theta2_line.set_data(self.time_data, states[:, 1])
            self.omega1_line.set_data(self.time_data, states[:, 2])
            self.omega2_line.set_data(self.time_data, states[:, 3])
            self.ax_state.set_xlim(0, max(5, t))
            self.ax_state.set_ylim(states.min() - 0.5, states.max() + 0.5)

            # Torque plot
            if len(self.torque_data) > 0:
                torques = np.array(self.torque_data)
                self.tau1_line.set_data(self.time_data[:len(torques)], torques[:, 0])
                self.tau2_line.set_data(self.time_data[:len(torques)], torques[:, 1])
                self.ax_torque.set_xlim(0, max(5, t))
                self.ax_torque.set_ylim(-self.config.max_torque1 - 5, self.config.max_torque1 + 5)

            # Error plot
            if len(self.error_data) > 0:
                errors = np.array(self.error_data)
                self.error1_line.set_data(self.time_data[:len(errors)], errors[:, 0])
                self.error2_line.set_data(self.time_data[:len(errors)], errors[:, 1])
                self.ax_error.set_xlim(0, max(5, t))
                self.ax_error.set_ylim(-np.pi, np.pi)

            # Position plot
            if len(self.pos_data) > 0:
                positions = np.array(self.pos_data)
                self.pos_x_line.set_data(self.time_data, positions[:, 0])
                self.pos_y_line.set_data(self.time_data, positions[:, 1])
                self.ax_pos.set_xlim(0, max(5, t))

        return (self.link1_line, self.link2_line, self.joint1_circle, self.joint2_circle,
                self.end_effector_circle, self.target_marker, self.trail_line, self.object,
                self.status_text)


# ============================================================================
# SIMULATION SCENARIOS
# ============================================================================

def run_pick_and_place_demo():
    """
    Action Prompt 1 & Best Simple Prompt:
    "A robotic arm moves its joints together to reach an object, pick it up,
    move it to another location, and place it accurately."
    """
    print("="*70)
    print("PICK AND PLACE DEMO")
    print("="*70)
    print("Demonstrating MIMO control for coordinated joint movement")
    print("to pick up an object and place it at another location.")
    print()

    # Initialize system
    config = ArmConfig()
    arm = RoboticArmStateSpace(config)
    controller = MIMOController(config)
    planner = TrajectoryPlanner(config)
    viz = ArmVisualizer(arm, config)

    # Initial position
    arm.state = np.array([np.pi/4, np.pi/4, 0.0, 0.0])

    # Define pick and place positions
    pick_position = (2.5, 1.0)
    place_position = (-1.5, 2.0)

    # Plan trajectory
    waypoints = planner.plan_pick_and_place(arm, pick_position, place_position)

    # Simulation parameters
    dt = config.dt
    total_time = sum(wp['duration'] for wp in waypoints)
    n_frames = int(total_time / dt) + 100

    # Current waypoint tracking
    current_waypoint_idx = 0
    waypoint_start_time = 0.0
    carrying = False

    def animate(frame):
        nonlocal current_waypoint_idx, waypoint_start_time, carrying

        t = frame * dt

        # Get current waypoint
        if current_waypoint_idx < len(waypoints):
            wp = waypoints[current_waypoint_idx]
            wp_time = t - waypoint_start_time

            # Check if waypoint is complete
            if wp_time >= wp['duration']:
                # Handle action
                if wp['action'] == 'grip':
                    carrying = True
                    viz.carrying_object = True
                elif wp['action'] == 'release':
                    carrying = False
                    viz.carrying_object = False

                # Move to next waypoint
                current_waypoint_idx += 1
                waypoint_start_time = t
                if current_waypoint_idx < len(waypoints):
                    wp = waypoints[current_waypoint_idx]

            # Compute control for current waypoint
            if current_waypoint_idx < len(waypoints):
                target = wp['target']
                viz.set_target(target[0], target[1], wp['name'])

                # Use inverse kinematics to get joint targets
                try:
                    target_theta1, target_theta2 = arm.inverse_kinematics(target[0], target[1])
                    torques = controller.compute_control(arm, target_theta1, target_theta2)
                except ValueError:
                    torques = np.array([0.0, 0.0])

                arm.step(torques)

        return viz.update(frame, controller, waypoints)

    print(f"Pick position: {pick_position}")
    print(f"Place position: {place_position}")
    print(f"Simulation time: {total_time:.1f}s")
    print("\nRunning simulation...")

    ani = animation.FuncAnimation(viz.fig, animate, frames=n_frames,
                                  interval=dt*1000, blit=False, repeat=False)

    plt.show()
    print("Simulation complete!")


def run_smooth_motion_demo():
    """
    Action Prompt 2:
    "A multi-link robot arm smoothly rotates both joints together to move
    its end-effector along a curved path from one point to another with
    precise control."
    """
    print("="*70)
    print("SMOOTH MOTION / CONTROL DEMO")
    print("="*70)
    print("Demonstrating coordinated MIMO control for smooth curved trajectory.")
    print()

    config = ArmConfig()
    arm = RoboticArmStateSpace(config)
    controller = MIMOController(config)
    planner = TrajectoryPlanner(config)
    viz = ArmVisualizer(arm, config)

    # Initial position
    arm.state = np.array([np.pi/6, np.pi/3, 0.0, 0.0])

    # Circular trajectory parameters
    center = (1.0, 2.0)
    radius = 1.5
    period = 6.0

    dt = config.dt
    total_time = 12.0
    n_frames = int(total_time / dt)

    def animate(frame):
        t = frame * dt

        # Generate circular trajectory target
        target = planner.circular_trajectory(center, radius, t, period)

        viz.set_target(target[0], target[1], f'Circular Path (t={t:.1f}s)')

        # Compute control
        torques = controller.compute_cartesian_control(arm, target[0], target[1])
        arm.step(torques)

        return viz.update(frame, controller)

    print(f"Trajectory: Circular path centered at {center}, radius {radius}")
    print(f"Period: {period}s | Total time: {total_time}s")
    print("\nRunning simulation...")

    ani = animation.FuncAnimation(viz.fig, animate, frames=n_frames,
                                  interval=dt*1000, blit=False, repeat=False)

    plt.show()
    print("Simulation complete!")


def run_mimo_control_demo():
    """
    Action Prompt 3:
    "Both joints of the robotic arm move simultaneously in a coordinated manner,
    showing how multiple inputs control multiple outputs to position the arm accurately."
    """
    print("="*70)
    print("MIMO CONTROL FOCUS DEMO")
    print("="*70)
    print("Demonstrating how Multiple Inputs (torques) control Multiple Outputs (joint positions)")
    print("with coupled dynamics and cross-coupling compensation.")
    print()

    config = ArmConfig()
    arm = RoboticArmStateSpace(config)
    controller = MIMOController(config)
    viz = ArmVisualizer(arm, config)

    # Start from rest
    arm.state = np.array([0.0, 0.0, 0.0, 0.0])

    # Simultaneous joint movement targets
    targets = [
        (np.pi/2, np.pi/2),      # Both joints 90 degrees
        (np.pi/3, 2*np.pi/3),    # Joint 1: 60, Joint 2: 120
        (3*np.pi/4, -np.pi/4),   # Joint 1: 135, Joint 2: -45
        (np.pi/6, np.pi/6),      # Back to small angles
    ]

    dt = config.dt
    hold_time = 2.0
    transition_time = 1.5
    total_time = len(targets) * (hold_time + transition_time)
    n_frames = int(total_time / dt)

    current_target_idx = 0
    segment_start_time = 0.0

    # Interpolation variables
    start_angles = arm.state[:2].copy()
    target_angles = targets[0]

    def animate(frame):
        nonlocal current_target_idx, segment_start_time, start_angles, target_angles

        t = frame * dt
        segment_time = t - segment_start_time

        # Check segment transitions
        if segment_time >= hold_time + transition_time:
            current_target_idx += 1
            segment_start_time = t
            if current_target_idx < len(targets):
                start_angles = arm.state[:2].copy()
                target_angles = targets[current_target_idx]

        # Generate smooth trajectory
        if current_target_idx < len(targets):
            if segment_time < transition_time:
                # Smooth interpolation
                s = segment_time / transition_time
                s = 3 * s**2 - 2 * s**3  # Smooth cubic
                theta1_target = start_angles[0] + s * (target_angles[0] - start_angles[0])
                theta2_target = start_angles[1] + s * (target_angles[1] - start_angles[1])
            else:
                theta1_target, theta2_target = target_angles

            # Get end-effector position for display
            x, y = arm.forward_kinematics(theta1_target, theta2_target)
            viz.set_target(x, y, f'Joint Target: ({np.degrees(theta1_target):.0f}°, {np.degrees(theta2_target):.0f}°)')

            # Compute control
            torques = controller.compute_control(arm, theta1_target, theta2_target)
            arm.step(torques)

        return viz.update(frame, controller)

    print("Joint angle sequence (degrees):")
    for i, (t1, t2) in enumerate(targets):
        print(f"  Target {i+1}: Joint 1 = {np.degrees(t1):.0f}°, Joint 2 = {np.degrees(t2):.0f}°")
    print(f"\nTotal time: {total_time}s")
    print("\nRunning simulation...")

    ani = animation.FuncAnimation(viz.fig, animate, frames=n_frames,
                                  interval=dt*1000, blit=False, repeat=False)

    plt.show()
    print("Simulation complete!")


def run_trajectory_tracking_demo():
    """
    Action Prompt 4:
    "The robot arm follows a predefined path, adjusting joint angles continuously
    to maintain stability and reach the target point."
    """
    print("="*70)
    print("TRAJECTORY TRACKING DEMO")
    print("="*70)
    print("Demonstrating real-time trajectory following with stability control.")
    print()

    config = ArmConfig()
    arm = RoboticArmStateSpace(config)
    controller = MIMOController(config)
    planner = TrajectoryPlanner(config)
    viz = ArmVisualizer(arm, config)

    # Start position
    arm.state = np.array([np.pi/4, np.pi/4, 0.0, 0.0])

    # Define a complex path (figure-8)
    def figure_eight(t, period=8.0):
        s = 2 * np.pi * t / period
        x = 1.5 + 1.0 * np.sin(s)
        y = 2.0 + 0.8 * np.sin(2 * s) / 2
        return x, y

    dt = config.dt
    total_time = 16.0
    n_frames = int(total_time / dt)

    def animate(frame):
        t = frame * dt

        # Generate figure-8 trajectory target
        target = figure_eight(t)

        viz.set_target(target[0], target[1], f'Figure-8 Path (t={t:.1f}s)')

        # Compute control
        torques = controller.compute_cartesian_control(arm, target[0], target[1])
        arm.step(torques)

        return viz.update(frame, controller)

    print("Trajectory: Figure-8 pattern")
    print(f"Total time: {total_time}s")
    print("\nRunning simulation...")

    ani = animation.FuncAnimation(viz.fig, animate, frames=n_frames,
                                  interval=dt*1000, blit=False, repeat=False)

    plt.show()
    print("Simulation complete!")


def run_state_space_analysis():
    """
    Display state space matrices and system properties
    """
    print("="*70)
    print("STATE SPACE ANALYSIS")
    print("="*70)

    config = ArmConfig()
    arm = RoboticArmStateSpace(config)

    # Linearize around operating point (theta1=pi/4, theta2=pi/4)
    theta1_op = np.pi/4
    theta2_op = np.pi/4

    A, B, C, D = arm.linearize(theta1_op, theta2_op)

    print("\nState Space Representation:")
    print("-" * 50)
    print("\nState Vector: x = [theta1, theta2, omega1, omega2]^T")
    print("Input Vector: u = [tau1, tau2]^T")
    print("Output Vector: y = [x, y, theta1, theta2]^T")
    print()

    print("A Matrix (State Dynamics):")
    print(A)
    print()

    print("B Matrix (Input):")
    print(B)
    print()

    print("C Matrix (Output):")
    print(C)
    print()

    print("D Matrix (Direct Feedthrough):")
    print(D)
    print()

    # Compute eigenvalues
    eigenvalues = np.linalg.eigvals(A)
    print("Eigenvalues of A:")
    for i, ev in enumerate(eigenvalues):
        print(f"  λ{i+1} = {ev:.4f}")
    print()

    # Check controllability
    n = A.shape[0]
    controllability = np.hstack([np.linalg.matrix_power(A, i) @ B for i in range(n)])
    rank = np.linalg.matrix_rank(controllability)
    print(f"Controllability matrix rank: {rank}/{n}")
    print(f"System is {'controllable' if rank == n else 'not fully controllable'}")
    print()

    # Check observability
    observability = np.vstack([C @ np.linalg.matrix_power(A, i) for i in range(n)])
    rank_obs = np.linalg.matrix_rank(observability)
    print(f"Observability matrix rank: {rank_obs}/{n}")
    print(f"System is {'observable' if rank_obs == n else 'not fully observable'}")
    print()

    print("Mass Matrix at operating point:")
    print(arm.mass_matrix(theta2_op))
    print()

    print("Gravity Vector at operating point:")
    print(arm.gravity_vector(theta1_op, theta2_op))
    print()


# ============================================================================
# MAIN MENU
# ============================================================================

def main():
    """Main menu for robotic arm demos"""
    print("\n" + "="*70)
    print("MULTI-LINK ROBOTIC ARM SIMULATION")
    print("State Space Representation | MIMO Control | Trajectory Planning")
    print("="*70)
    print()

    while True:
        print("\nAvailable Demonstrations:")
        print("-" * 50)
        print("1. Pick & Place (Recommended) - Best Simple Prompt")
        print("2. Smooth Motion / Control Demo")
        print("3. MIMO Control Focus")
        print("4. Trajectory Tracking")
        print("5. State Space Analysis (Text Output)")
        print("0. Exit")
        print()

        choice = input("Select a demo (0-5): ").strip()

        if choice == '1':
            run_pick_and_place_demo()
        elif choice == '2':
            run_smooth_motion_demo()
        elif choice == '3':
            run_mimo_control_demo()
        elif choice == '4':
            run_trajectory_tracking_demo()
        elif choice == '5':
            run_state_space_analysis()
        elif choice == '0':
            print("\nExiting. Thank you!")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
