#!/usr/bin/env python3

"""Coordinate conversion utilities between local (drone) and global frames.

Contains helper functions to convert offsets, LineString paths between
local drone coordinates and global ENU coordinates, plus utilities for polar/Cartesian conversion.
"""

import math

import numpy as np
from   shapely.geometry import LineString


class GlobalLocal:
    """Static methods for coordinate conversion between global and local frames."""

    @staticmethod
    def local_to_global_offset(local_forward: float, local_right: float, yaw_enu_deg: float) -> tuple[float, float]:
        """Convert a local (forward/right) offset into global XY offsets.

        The drone-local frame uses `forward` (positive forward) and `right`
        (positive to the right). Yaw is given in ENU degrees.

        Args:
            local_forward (float): Forward offset (m). Positive = forward.
            local_right (float): Right offset (m). Positive = right.
            yaw_enu_deg (float): Drone yaw in ENU convention (degrees).

        Returns:
            tuple: (global_x, global_y) offsets in global ENU coordinates.
        """
        yaw_rad = math.radians(yaw_enu_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)

        # Transform local to global (signs preserved from original implementation)
        global_x = -(local_forward * cos_yaw - local_right * sin_yaw)
        global_y = -(local_forward * sin_yaw + local_right * cos_yaw)

        return global_x, global_y

    @staticmethod
    def local_to_global_at_position(local_x: float, local_y: float,
                                    position_x: float, position_y: float,
                                    yaw_enu_deg: float) -> tuple[float, float]:
        """Transform a local XY coordinate into global coordinates at a given origin.

        The local coordinates are rotated by the given yaw and translated by the
        provided global origin (position_x, position_y).

        Args:
            local_x (float): Local X coordinate (m).
            local_y (float): Local Y coordinate (m).
            position_x (float): Global X coordinate of the local origin (m).
            position_y (float): Global Y coordinate of the local origin (m).
            yaw_enu_deg (float): Orientation of the local frame in ENU degrees.

        Returns:
            tuple: (global_x, global_y) coordinates in the global ENU frame.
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
                        yaw_enu_deg: float) -> tuple[float, float]:
        """Convert global ENU coordinates to local coordinates relative to an origin.

        The function first translates the global point by the origin, then rotates
        into the local frame defined by `yaw_enu_deg`.

        Args:
            global_x (float): Global X coordinate (m).
            global_y (float): Global Y coordinate (m).
            origin_x (float): Global X of the local origin (m).
            origin_y (float): Global Y of the local origin (m).
            yaw_enu_deg (float): Yaw of the local frame in ENU degrees.

        Returns:
            tuple: (local_x, local_y) coordinates in the local frame.
        """
        yaw_rad = math.radians(yaw_enu_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)

        # Translate to origin
        dx = global_x - origin_x
        dy = global_y - origin_y

        # Rotate into local frame
        local_x = dx * cos_yaw + dy * sin_yaw
        local_y = -dx * sin_yaw + dy * cos_yaw

        return local_x, local_y

    @staticmethod
    def linestring_to_global(line: LineString, origin_x: float, origin_y: float, 
                           yaw_enu_deg: float) -> LineString:
        """Convert a LineString from local to global coordinates.
        
        Transforms a LineString defined in local coordinates to global ENU coordinates
        by rotating by yaw and translating by the origin position.
        
        Args:
            line (LineString): LineString in local coordinates.
            origin_x (float): Global X coordinate of the local origin.
            origin_y (float): Global Y coordinate of the local origin.
            yaw_enu_deg (float): Orientation of the local frame in ENU degrees.
            
        Returns:
            LineString: New LineString in global coordinates.
        """
        if line.is_empty:
            return LineString()
        
        global_coords = []
        for x, y in line.coords:
            global_x, global_y = GlobalLocal.local_to_global_at_position(
                x, y, origin_x, origin_y, yaw_enu_deg
            )
            global_coords.append((global_x, global_y))
        
        return LineString(global_coords)
    
    @staticmethod
    def linestring_to_local(line: LineString, origin_x: float, origin_y: float,
                          yaw_enu_deg: float) -> LineString:
        """Convert a LineString from global to local coordinates.
        
        Transforms a LineString defined in global ENU coordinates to local coordinates
        relative to the given origin and orientation.
        
        Args:
            line (LineString): LineString in global coordinates.
            origin_x (float): Global X coordinate of the local origin.
            origin_y (float): Global Y coordinate of the local origin.
            yaw_enu_deg (float): Orientation of the local frame in ENU degrees.
            
        Returns:
            LineString: New LineString in local coordinates.
        """
        if line.is_empty:
            return LineString()
        
        local_coords = []
        for x, y in line.coords:
            local_x, local_y = GlobalLocal.global_to_local(
                x, y, origin_x, origin_y, yaw_enu_deg
            )
            local_coords.append((local_x, local_y))
        
        return LineString(local_coords)

    @staticmethod
    def get_cartesian_points(ranges: list[float], angles: list[float]) -> np.ndarray:
        """Convert polar scan (ranges, angles) to Cartesian (x, y) points.

        Args:
            ranges (list[float]): Distances in meters.
            angles (list[float]): Angles in radians matching `ranges`.

        Returns:
            numpy.ndarray: Array of shape (N, 2) with float coordinates [[x, y], ...].
        """
        points = [(r * math.cos(theta), r * math.sin(theta))
                  for r, theta in zip(ranges, angles)]
        return np.array(points, dtype=float)
    
    @staticmethod
    def build_path_to_point(from_x: float, from_y: float, to_x: float, to_y: float) -> LineString:
        """Build a straight line path between two points.
        
        Args:
            from_x (float): Starting X coordinate.
            from_y (float): Starting Y coordinate.
            to_x (float): Target X coordinate.
            to_y (float): Target Y coordinate.
            
        Returns:
            LineString: Straight path from start to target.
        """
        return LineString([(from_x, from_y), (to_x, to_y)])
    
    @staticmethod
    def gap_to_global(gap, origin_x: float, origin_y: float, yaw_enu_deg: float):
        """Convert a Gap from local to global coordinates.
        
        Args:
            gap: Gap object with local coordinates (x1, y1, x2, y2)
            origin_x: Global X coordinate of the local origin
            origin_y: Global Y coordinate of the local origin  
            yaw_enu_deg: Orientation of the local frame in ENU degrees
            
        Returns:
            Gap: New Gap object with global coordinates
        """
        # Avoid circular import by importing locally
        from aerobot_qr_search.mavros_lidar import Gap
        
        # Transform both boundary points to global
        global_x1, global_y1 = GlobalLocal.local_to_global_at_position(
            gap.x1, gap.y1, origin_x, origin_y, yaw_enu_deg
        )
        global_x2, global_y2 = GlobalLocal.local_to_global_at_position(
            gap.x2, gap.y2, origin_x, origin_y, yaw_enu_deg
        )
        
        # Create new Gap with global coordinates
        return Gap(
            x1=global_x1, y1=global_y1,
            x2=global_x2, y2=global_y2,
            start_idx=gap.start_idx,
            end_idx=gap.end_idx
        )