import math
from rclpy.node import Node
from abc import ABC, abstractmethod
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import AttitudeTarget, Thrust
from std_msgs.msg import Header
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy


# QoS profile for setpoints - more reliable than sensors
setpoint_qos = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,  # TCP-like
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.TRANSIENT_LOCAL
)


class DroneLimits:
    """Physical limits and characteristics of the drone"""
    
    # Physical characteristics
    MASS = 2.0  # kg
    SIZE = 0.35  # m (35x35 cm)
    MOTOR_DISTANCE = 0.174  # m from center
    THRUST_TO_WEIGHT_RATIO = 1.74
    
    # Motor characteristics
    MAX_MOTOR_SPEED = 1000.0  # rad/s (~9500 RPM)
    MOTOR_SPINUP_TIME = 0.0125  # 12.5 ms
    MOTOR_SPINDOWN_TIME = 0.025  # 25 ms
    MOTOR_CONSTANT = 8.55e-06
    TORQUE_CONSTANT = 0.016
    
    # Maximum speeds (m/s) - from specifications
    MAX_HORIZONTAL_SPEED = 20.0      # 15-20 m/s max horizontal
    MAX_VERTICAL_SPEED = 12.0        # 8-12 m/s max climb rate
    SAFE_HORIZONTAL_SPEED = 10.0     # Conservative for autonomous flight
    SAFE_VERTICAL_SPEED = 5.0        # Conservative climb rate
    
    # Maximum angular rates (rad/s) - from specifications
    MAX_YAW_RATE = math.radians(400)     # 300-400°/s max yaw rate
    MAX_ROLL_PITCH_RATE = math.radians(200)  # Estimated from motor dynamics
    SAFE_YAW_RATE = math.radians(180)    # Safe turning rate
    SAFE_ROLL_PITCH_RATE = math.radians(90)  # Safe angular rate
    
    # Maximum angles (rad)
    MAX_ROLL_PITCH = math.radians(45)    # Max tilt angle
    SAFE_ROLL_PITCH = math.radians(20)   # Safe tilt angle for autonomous flight
    
    # Thrust limits (0.0 to 1.0, where 1.0 = max thrust)
    MAX_THRUST = 1.0
    MIN_THRUST = 0.0
    HOVER_THRUST = 1.0 / THRUST_TO_WEIGHT_RATIO  # ~0.575 for hovering
    
    # Sensor frequencies (Hz) - for reference
    IMU_FREQUENCY = 250
    MAGNETOMETER_FREQUENCY = 100
    BAROMETER_FREQUENCY = 50
    GPS_FREQUENCY = 30
    LIDAR_FREQUENCY = 5.5
    CAMERA_FREQUENCY = 30
    
    # LiDAR characteristics
    LIDAR_MIN_RANGE = 0.2  # meters
    LIDAR_MAX_RANGE = 20.0  # meters
    LIDAR_RESOLUTION = 0.05  # meters
    LIDAR_RAYS = 360  # full circle
    
    # Camera characteristics
    CAMERA_WIDTH = 1280
    CAMERA_HEIGHT = 720
    CAMERA_FOV = 1.74  # radians (~100°)
    DEPTH_CAM_WIDTH = 256
    DEPTH_CAM_HEIGHT = 256
    DEPTH_CAM_FOV = 1.05  # radians (~60°)
    DEPTH_CAM_MIN_RANGE = 0.1  # meters
    DEPTH_CAM_MAX_RANGE = 10.0  # meters


class MavrosSetpoint(ABC):
    """Abstract base class for all setpoint publishers"""
    TOPIC: str
    msg_type: type

    def __init__(self, drone_name: str, node: Node):
        self.node = node
        self.drone_name = drone_name
        self.publisher = node.create_publisher(
            self.msg_type,
            self.drone_name + self.TOPIC,
            setpoint_qos
        )
        self.node.get_logger().info(f'Created setpoint publisher for {self.drone_name + self.TOPIC}')

    def _create_header(self) -> Header:
        """Create header with current timestamp"""
        header = Header()
        header.stamp = self.node.get_clock().now().to_msg()
        header.frame_id = "base_link"
        return header

    @abstractmethod
    def publish_setpoint(self, **kwargs):
        """Abstract method to publish setpoint"""
        pass

    def _clamp_value(self, value: float, min_val: float, max_val: float) -> float:
        """Clamp value between min and max"""
        return max(min_val, min(max_val, value))


class PositionSetpoint(MavrosSetpoint):
    """Position control - fly to specific coordinates"""
    TOPIC = '/mavros/setpoint_position/local'
    
    def __init__(self, drone_name: str, node: Node):
        self.msg_type = PoseStamped
        super().__init__(drone_name, node)

    def publish_setpoint(self, x: float = 0.0, y: float = 0.0, z: float = 2.0, 
                        yaw: float = 0.0):
        """
        Publish position setpoint
        x, y, z: position in meters (NED frame)
        yaw: orientation in radians (0 = north)
        """
        msg = PoseStamped()
        msg.header = self._create_header()
        
        # Position
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        
        # Orientation (convert yaw to quaternion)
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.orientation.w = math.cos(yaw / 2.0)
        
        self.publisher.publish(msg)

    def go_to_position(self, x: float, y: float, z: float, yaw_deg: float = 0.0):
        """Go to absolute position with yaw in degrees"""
        yaw_rad = math.radians(yaw_deg)
        self.publish_setpoint(x, y, z, yaw_rad)

    def move_relative(self, dx: float, dy: float, dz: float, dyaw_deg: float = 0.0,
                     current_x: float = 0.0, current_y: float = 0.0, 
                     current_z: float = 0.0, current_yaw_deg: float = 0.0):
        """Move relative to current position"""
        new_x = current_x + dx
        new_y = current_y + dy
        new_z = current_z + dz
        new_yaw_deg = current_yaw_deg + dyaw_deg
        self.go_to_position(new_x, new_y, new_z, new_yaw_deg)


class VelocitySetpoint(MavrosSetpoint):
    """Velocity control - fly with specific speeds"""
    TOPIC = '/mavros/setpoint_velocity/cmd_vel'
    
    def __init__(self, drone_name: str, node: Node):
        self.msg_type = TwistStamped
        super().__init__(drone_name, node)

    def publish_setpoint(self, vx: float = 0.0, vy: float = 0.0, vz: float = 0.0,
                        yaw_rate: float = 0.0):
        """
        Publish velocity setpoint
        vx, vy, vz: linear velocities in m/s (body frame)
        yaw_rate: angular velocity in rad/s
        """
        # Clamp velocities to safe limits
        vx = self._clamp_value(vx, -DroneLimits.SAFE_HORIZONTAL_SPEED, DroneLimits.SAFE_HORIZONTAL_SPEED)
        vy = self._clamp_value(vy, -DroneLimits.SAFE_HORIZONTAL_SPEED, DroneLimits.SAFE_HORIZONTAL_SPEED)
        vz = self._clamp_value(vz, -DroneLimits.SAFE_VERTICAL_SPEED, DroneLimits.SAFE_VERTICAL_SPEED)
        yaw_rate = self._clamp_value(yaw_rate, -DroneLimits.SAFE_YAW_RATE, DroneLimits.SAFE_YAW_RATE)
        
        msg = TwistStamped()
        msg.header = self._create_header()
        
        # Linear velocities (body frame)
        msg.twist.linear.x = float(vx)   # forward/backward
        msg.twist.linear.y = float(vy)   # left/right  
        msg.twist.linear.z = float(vz)   # up/down
        
        # Angular velocities
        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = float(yaw_rate)
        
        self.publisher.publish(msg)

    def fly_body_frame(self, forward: float = 0.0, right: float = 0.0, 
                      up: float = 0.0, yaw_rate_deg: float = 0.0):
        """Fly in body frame (forward/right/up relative to drone orientation)"""
        yaw_rate_rad = math.radians(yaw_rate_deg)
        self.publish_setpoint(forward, -right, up, yaw_rate_rad)  # -right because ROS convention

    def fly_forward(self, speed: float):
        """Fly forward at specified speed"""
        self.publish_setpoint(vx=speed)

    def fly_backward(self, speed: float):
        """Fly backward at specified speed"""
        self.publish_setpoint(vx=-speed)

    def fly_left(self, speed: float):
        """Fly left at specified speed"""
        self.publish_setpoint(vy=speed)

    def fly_right(self, speed: float):
        """Fly right at specified speed"""
        self.publish_setpoint(vy=-speed)

    def climb(self, speed: float):
        """Climb at specified speed"""
        speed = min(speed, DroneLimits.SAFE_VERTICAL_SPEED)
        self.publish_setpoint(vz=speed)

    def descend(self, speed: float):
        """Descend at specified speed"""
        speed = min(speed, DroneLimits.SAFE_VERTICAL_SPEED)
        self.publish_setpoint(vz=-speed)

    def turn_left(self, rate_deg: float):
        """Turn left at specified rate in degrees/second"""
        rate_rad = math.radians(rate_deg)
        rate_rad = min(rate_rad, DroneLimits.SAFE_YAW_RATE)
        self.publish_setpoint(yaw_rate=rate_rad)

    def turn_right(self, rate_deg: float):
        """Turn right at specified rate in degrees/second"""
        rate_rad = math.radians(rate_deg)
        rate_rad = min(rate_rad, DroneLimits.SAFE_YAW_RATE)
        self.publish_setpoint(yaw_rate=-rate_rad)

    def hover(self):
        """Hover in place (zero velocity)"""
        self.publish_setpoint(0.0, 0.0, 0.0, 0.0)

    def emergency_stop(self):
        """Emergency stop - hover immediately"""
        self.hover()


class AttitudeSetpoint(MavrosSetpoint):
    """Attitude control - set specific angles and thrust"""
    TOPIC = '/mavros/setpoint_raw/attitude'
    
    def __init__(self, drone_name: str, node: Node):
        self.msg_type = AttitudeTarget
        super().__init__(drone_name, node)

    def publish_setpoint(self, roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0,
                        thrust: float = DroneLimits.HOVER_THRUST,
                        roll_rate: float = 0.0, pitch_rate: float = 0.0, yaw_rate: float = 0.0):
        """
        Publish attitude setpoint
        roll, pitch, yaw: target angles in radians
        thrust: thrust value 0.0-1.0
        roll_rate, pitch_rate, yaw_rate: angular rates in rad/s
        """
        # Clamp angles and rates to safe limits
        roll = self._clamp_value(roll, -DroneLimits.SAFE_ROLL_PITCH, DroneLimits.SAFE_ROLL_PITCH)
        pitch = self._clamp_value(pitch, -DroneLimits.SAFE_ROLL_PITCH, DroneLimits.SAFE_ROLL_PITCH)
        thrust = self._clamp_value(thrust, DroneLimits.MIN_THRUST, DroneLimits.MAX_THRUST)
        roll_rate = self._clamp_value(roll_rate, -DroneLimits.SAFE_ROLL_PITCH_RATE, DroneLimits.SAFE_ROLL_PITCH_RATE)
        pitch_rate = self._clamp_value(pitch_rate, -DroneLimits.SAFE_ROLL_PITCH_RATE, DroneLimits.SAFE_ROLL_PITCH_RATE)
        yaw_rate = self._clamp_value(yaw_rate, -DroneLimits.SAFE_YAW_RATE, DroneLimits.SAFE_YAW_RATE)
        
        msg = AttitudeTarget()
        msg.header = self._create_header()
        
        # Convert Euler angles to quaternion
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        
        msg.orientation.w = cr * cp * cy + sr * sp * sy
        msg.orientation.x = sr * cp * cy - cr * sp * sy
        msg.orientation.y = cr * sp * cy + sr * cp * sy
        msg.orientation.z = cr * cp * sy - sr * sp * cy
        
        # Body rates
        msg.body_rate.x = float(roll_rate)
        msg.body_rate.y = float(pitch_rate)
        msg.body_rate.z = float(yaw_rate)
        
        # Thrust
        msg.thrust = float(thrust)
        
        # Type mask - control orientation and thrust
        msg.type_mask = AttitudeTarget.IGNORE_ROLL_RATE | AttitudeTarget.IGNORE_PITCH_RATE | AttitudeTarget.IGNORE_YAW_RATE
        
        self.publisher.publish(msg)

    def set_attitude_degrees(self, roll_deg: float = 0.0, pitch_deg: float = 0.0, 
                           yaw_deg: float = 0.0, thrust: float = DroneLimits.HOVER_THRUST):
        """Set attitude in degrees"""
        roll_rad = math.radians(roll_deg)
        pitch_rad = math.radians(pitch_deg)
        yaw_rad = math.radians(yaw_deg)
        self.publish_setpoint(roll_rad, pitch_rad, yaw_rad, thrust)

    def turn_to_bearing(self, bearing_deg: float, thrust: float = DroneLimits.HOVER_THRUST):
        """Turn to specific compass bearing (0° = north, 90° = east)"""
        yaw_rad = math.radians(bearing_deg)
        self.publish_setpoint(0.0, 0.0, yaw_rad, thrust)

    def hover_attitude(self):
        """Hover with level attitude"""
        self.publish_setpoint(0.0, 0.0, 0.0, DroneLimits.HOVER_THRUST)


class ThrustSetpoint(MavrosSetpoint):
    """Pure thrust control"""
    TOPIC = '/mavros/setpoint_attitude/thrust'
    
    def __init__(self, drone_name: str, node: Node):
        self.msg_type = Thrust
        super().__init__(drone_name, node)

    def publish_setpoint(self, thrust: float = DroneLimits.HOVER_THRUST):
        """
        Publish thrust setpoint
        thrust: thrust value 0.0-1.0 (0 = no thrust, 1 = max thrust)
        """
        thrust = self._clamp_value(thrust, DroneLimits.MIN_THRUST, DroneLimits.MAX_THRUST)
        
        msg = Thrust()
        msg.header = self._create_header()
        msg.thrust = float(thrust)
        
        self.publisher.publish(msg)

    def set_hover_thrust(self):
        """Set thrust for hovering (based on thrust-to-weight ratio)"""
        self.publish_setpoint(DroneLimits.HOVER_THRUST)

    def set_climb_thrust(self, climb_rate_ms: float = 2.0):
        """Set thrust for climbing at specified rate"""
        # Linear approximation based on thrust-to-weight ratio
        extra_thrust = (climb_rate_ms / DroneLimits.MAX_VERTICAL_SPEED) * 0.3
        thrust = DroneLimits.HOVER_THRUST + extra_thrust
        self.publish_setpoint(thrust)

    def set_descend_thrust(self, descend_rate_ms: float = 2.0):
        """Set thrust for descending at specified rate"""
        reduced_thrust = (descend_rate_ms / DroneLimits.MAX_VERTICAL_SPEED) * 0.3
        thrust = DroneLimits.HOVER_THRUST - reduced_thrust
        self.publish_setpoint(thrust)

    def set_max_thrust(self):
        """Set maximum thrust"""
        self.publish_setpoint(DroneLimits.MAX_THRUST)

    def cut_thrust(self):
        """Cut all thrust (emergency)"""
        self.publish_setpoint(DroneLimits.MIN_THRUST)


class NavigationSetpoints:
    """High-level navigation functions combining multiple setpoint types"""
    
    def __init__(self, drone_name: str, node: Node):
        self.node = node
        self.position_sp = PositionSetpoint(drone_name, node)
        self.velocity_sp = VelocitySetpoint(drone_name, node)
        self.attitude_sp = AttitudeSetpoint(drone_name, node)
        self.thrust_sp = ThrustSetpoint(drone_name, node)
        
    def fly_to_coordinates(self, x: float, y: float, z: float, yaw_deg: float = 0.0):
        """Fly to specific coordinates in local frame"""
        self.position_sp.go_to_position(x, y, z, yaw_deg)
    
    def fly_direction_distance(self, bearing_deg: float, distance: float, 
                              current_x: float = 0.0, current_y: float = 0.0, 
                              altitude: float = 2.0):
        """
        Fly in specific compass direction for specified distance
        bearing_deg: 0° = north, 90° = east, 180° = south, 270° = west
        """
        bearing_rad = math.radians(bearing_deg)
        # NED frame: X=North, Y=East
        target_x = current_x + distance * math.cos(bearing_rad)
        target_y = current_y + distance * math.sin(bearing_rad)
        
        self.position_sp.go_to_position(target_x, target_y, altitude, bearing_deg)
    
    def fly_forward_relative(self, distance: float, current_yaw_deg: float,
                           current_x: float = 0.0, current_y: float = 0.0, 
                           altitude: float = 2.0):
        """Fly forward relative to current drone heading"""
        self.fly_direction_distance(current_yaw_deg, distance, current_x, current_y, altitude)
    
    def orbit_point(self, center_x: float, center_y: float, radius: float,
                   angle_deg: float, orbit_altitude: float = 3.0):
        """
        Orbit around a point at specific angle
        Call this repeatedly with incrementing angle_deg for continuous orbit
        """
        angle_rad = math.radians(angle_deg)
        x = center_x + radius * math.cos(angle_rad)
        y = center_y + radius * math.sin(angle_rad)
        # Face tangent to circle (perpendicular to radius)
        yaw_deg = angle_deg + 90
        
        self.position_sp.go_to_position(x, y, orbit_altitude, yaw_deg)
    
    def follow_lidar_wall(self, lidar_ranges: list, target_distance: float = 1.5, 
                         follow_speed: float = 2.0, wall_side: str = 'right'):
        """
        Follow wall using LiDAR data
        lidar_ranges: list of ranges from lidar sensor
        target_distance: desired distance from wall in meters
        follow_speed: forward speed in m/s
        wall_side: 'right' or 'left'
        """
        if not lidar_ranges:
            self.velocity_sp.hover()
            return
            
        # Determine sector based on wall side
        if wall_side == 'right':
            # Right side: angles ~270° to 360° (or -90° to 0°)
            sector_start = len(lidar_ranges) * 3 // 4
            sector_end = len(lidar_ranges)
        else:  # left side
            # Left side: angles ~0° to 90°
            sector_start = 0
            sector_end = len(lidar_ranges) // 4
        
        # Find minimum distance in the sector
        sector_ranges = lidar_ranges[sector_start:sector_end]
        valid_ranges = [r for r in sector_ranges if math.isfinite(r) and r > DroneLimits.LIDAR_MIN_RANGE]
        
        if valid_ranges:
            min_distance = min(valid_ranges)
            
            # Simple P controller for lateral correction
            error = min_distance - target_distance
            lateral_speed = error * 1.0  # Proportional gain
            
            # Clamp lateral speed
            lateral_speed = self._clamp_value(lateral_speed, -3.0, 3.0)
            
            # Apply correction based on wall side
            if wall_side == 'right':
                self.velocity_sp.publish_setpoint(follow_speed, lateral_speed, 0.0, 0.0)
            else:
                self.velocity_sp.publish_setpoint(follow_speed, -lateral_speed, 0.0, 0.0)
        else:
            # No wall detected, just fly forward
            self.velocity_sp.fly_forward(follow_speed)

    def avoid_obstacles_lidar(self, lidar_ranges: list, safe_distance: float = 2.0,
                            max_speed: float = 3.0):
        """
        Simple obstacle avoidance using LiDAR
        Turns away from closest obstacle
        """
        if not lidar_ranges:
            self.velocity_sp.hover()
            return
            
        # Find closest obstacle
        valid_ranges = [(i, r) for i, r in enumerate(lidar_ranges) 
                       if math.isfinite(r) and r > DroneLimits.LIDAR_MIN_RANGE]
        
        if valid_ranges:
            closest_idx, closest_dist = min(valid_ranges, key=lambda x: x[1])
            
            if closest_dist < safe_distance:
                # Calculate angle of closest obstacle
                angle_per_ray = 2 * math.pi / len(lidar_ranges)
                obstacle_angle = closest_idx * angle_per_ray
                
                # Turn away from obstacle
                if obstacle_angle < math.pi:  # Obstacle on right side
                    # Turn left and move left
                    self.velocity_sp.publish_setpoint(max_speed * 0.5, max_speed, 0.0, math.radians(45))
                else:  # Obstacle on left side
                    # Turn right and move right
                    self.velocity_sp.publish_setpoint(max_speed * 0.5, -max_speed, 0.0, -math.radians(45))
            else:
                # No immediate obstacles, fly forward
                self.velocity_sp.fly_forward(max_speed)
        else:
            # No obstacles detected, fly forward
            self.velocity_sp.fly_forward(max_speed)

    def land_slowly(self, descent_rate: float = 1.0):
        """Land with controlled descent rate"""
        self.velocity_sp.descend(descent_rate)

    def emergency_hover(self):
        """Emergency hover - stop all movement"""
        self.velocity_sp.hover()

    def _clamp_value(self, value: float, min_val: float, max_val: float) -> float:
        """Clamp value between min and max"""
        return max(min_val, min(max_val, value))
