import math
from typing import Tuple

import numpy as np

from aerobot_qr_search.waypoints import WayPoint


class GlobalLocal:
    """Static methods for coordinate conversion between global and local frames"""
    
    @staticmethod
    def local_to_global_offset(local_forward: float, local_right: float, yaw_enu_deg: float) -> Tuple[float, float]:
        """Convert local drone offset to global coordinates
        
        Args:
            local_forward: offset forward (positive) / backward (negative) relative to drone
            local_right: offset right (positive) / left (negative) relative to drone
            yaw_enu_deg: drone yaw in ENU frame (degrees)
        
        Returns:
            (global_x, global_y): offset in global coordinates
        """
        yaw_rad = math.radians(yaw_enu_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        
        # Transform local to global
        # In ENU: X is East, Y is North
        # Drone forward aligns with yaw direction
        global_x = -(local_forward * cos_yaw - local_right * sin_yaw)
        global_y = -(local_forward * sin_yaw + local_right * cos_yaw)

        return global_x, global_y
    
    @staticmethod
    def local_to_global_at_position(local_x: float, local_y: float, 
                                    position_x: float, position_y: float, 
                                    yaw_enu_deg: float) -> Tuple[float, float]:
        """Convert local coordinates to global at specific position
        
        Args:
            local_x: local X coordinate
            local_y: local Y coordinate
            position_x: global X position where local origin is
            position_y: global Y position where local origin is
            yaw_enu_deg: orientation in ENU frame (degrees)
        
        Returns:
            (global_x, global_y): global coordinates
        """
        yaw_rad = math.radians(yaw_enu_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        
        global_x = position_x + local_x * cos_yaw - local_y * sin_yaw
        global_y = position_y + local_x * sin_yaw + local_y * cos_yaw
        
        return global_x, global_y
    
    @staticmethod
    def global_to_local(global_x: float, global_y: float,
                        origin_x: float, origin_y: float,
                        yaw_enu_deg: float) -> Tuple[float, float]:
        """Convert global coordinates to local frame
        
        Args:
            global_x: global X coordinate
            global_y: global Y coordinate
            origin_x: local origin X in global frame
            origin_y: local origin Y in global frame
            yaw_enu_deg: orientation in ENU frame (degrees)
        
        Returns:
            (local_x, local_y): local coordinates
        """
        yaw_rad = math.radians(yaw_enu_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        # Translate to origin
        dx = global_x - origin_x
        dy = global_y - origin_y
        # Rotate to local frame
        local_x = dx * cos_yaw + dy * sin_yaw
        local_y = -dx * sin_yaw + dy * cos_yaw
        return local_x, local_y

    @staticmethod
    def convert_waypoints_to_global(
        waypoints: list[WayPoint],
        yaw_enu_deg: float,
        position_xy: tuple[float, float]
    ) -> list[WayPoint]: 
        """
        Converts a list of local waypoints into global waypoints.
        frame="ENU" by default; pass frame="NED" if x=forward (north), y=right (east).
        """
        yaw_rad = math.radians(yaw_enu_deg)
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        global_wps: list[WayPoint] = []
        px, py = position_xy
        for wp in waypoints:
            x, y = wp.x, wp.y
            gx = px + x*c - y*s
            gy = py + x*s + y*c
            global_wps.append(
                WayPoint(
                    x=gx,
                    y=gy,
                    z=wp.z,
                    relative_yaw_deg=wp.relative_yaw_deg,
                    hold_time_seconds=wp.hold_time_seconds
                )
            )
        return global_wps
    
    @staticmethod
    def get_cartesian_points(ranges: list[float], angles: list[float]) -> np.ndarray:
        """
        Convert polar scan (range, angle) to Cartesian (x, y) coordinates.
        
        Args:
            ranges: list of distances in meters
            angles: list of angles in radians
            
        Returns:
            NumPy array of shape (N, 2) with Cartesian coordinates
        """
        points = [(r * math.cos(theta), r * math.sin(theta)) 
                for r, theta in zip(ranges, angles)]
        return np.array(points, dtype=float)
    