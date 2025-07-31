import math
import queue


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
