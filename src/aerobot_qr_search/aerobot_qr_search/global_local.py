#!/usr/bin/env python3

import math

from   shapely.geometry import LineString

from   aerobot_qr_search.mavros_lidar import Gap


class GlobalLocal:
    """Static methods for coordinate conversion between global and local frames."""

    @staticmethod
    def local_to_global_offset(local_forward: float, local_right: float, yaw_enu_deg: float) -> tuple[float, float]:
        """Convert a local (forward/right) offset into global XY offsets.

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

        global_x = -(local_forward * cos_yaw - local_right * sin_yaw)
        global_y = -(local_forward * sin_yaw + local_right * cos_yaw)

        return global_x, global_y

    @staticmethod
    def local_to_global_at_position(local_x: float, local_y: float,
                                    position_x: float, position_y: float,
                                    yaw_enu_deg: float) -> tuple[float, float]:
        """Transform a local XY coordinate into global coordinates at a given origin.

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
    def linestring_to_global(line: LineString, origin_x: float, origin_y: float, 
                           yaw_enu_deg: float) -> LineString:
        """Convert a LineString from local to global coordinates.
        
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
        global_x1, global_y1 = GlobalLocal.local_to_global_at_position(
            gap.x1, gap.y1, origin_x, origin_y, yaw_enu_deg
        )
        global_x2, global_y2 = GlobalLocal.local_to_global_at_position(
            gap.x2, gap.y2, origin_x, origin_y, yaw_enu_deg
        )
        
        return Gap(
            x1=global_x1, y1=global_y1,
            x2=global_x2, y2=global_y2,
            start_idx=gap.start_idx,
            end_idx=gap.end_idx
        )