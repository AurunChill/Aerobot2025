#!/usr/bin/env python3

import math

from shapely.geometry import LineString, Polygon
from   shapely.affinity import translate, rotate

from aerobot_qr_search.mavros_lidar import Gap


class GlobalLocal:

    @staticmethod
    def to_global_offset(
        local_forward: float, local_right: float, yaw_deg: float, system: str = 'NED'
    ) -> tuple[float, float]:
        
        if system.lower() == 'ned':
            yaw_deg = 90.0 - yaw_deg
        
        yaw_rad = math.radians(yaw_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)

        global_x = -(local_forward * cos_yaw - local_right * sin_yaw)
        global_y = -(local_forward * sin_yaw + local_right * cos_yaw)

        return global_x, global_y

    @staticmethod
    def to_global(
        local_x: float, local_y: float, position_x: float, position_y: float,
        yaw_deg: float, system: str = 'NED'
    ) -> tuple[float, float]:
        
        if system.lower() == 'ned':
            yaw_deg = 90.0 - yaw_deg
            
        yaw_rad = math.radians(yaw_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)

        global_x = position_x + local_x * cos_yaw - local_y * sin_yaw
        global_y = position_y + local_x * sin_yaw + local_y * cos_yaw

        return global_x, global_y
    
    @staticmethod
    def to_local(
        global_x: float, global_y: float, position_x: float, position_y: float,
        yaw_deg: float, system: str = 'NED'
    ) -> tuple[float, float]:
        rel_x = global_x - position_x
        rel_y = global_y - position_y
        
        if system.lower() == 'ned':
            yaw_deg = 90.0 - yaw_deg
        
        yaw_rad = math.radians(yaw_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        
        local_x = rel_x * cos_yaw + rel_y * sin_yaw
        local_y = -rel_x * sin_yaw + rel_y * cos_yaw
        
        return local_x, local_y

    @staticmethod
    def path_to_global(
        path: LineString, origin_x: float, origin_y: float, 
        yaw_deg: float, system: str = 'NED'
    ) -> LineString:
        
        if path.is_empty:
            return LineString()
        
        global_coords = []
        for x, y in path.coords:
            global_x, global_y = GlobalLocal.to_global(
                x, y, origin_x, origin_y, yaw_deg, system
            )
            global_coords.append((global_x, global_y))
        
        return LineString(global_coords)
    
    @staticmethod
    def path_to_local(
        path: LineString, origin_x: float, origin_y: float,
        yaw_deg: float, system: str = 'NED'
    ) -> LineString:
        
        if path.is_empty:
            return LineString()
        
        local_coords = []
        for x, y in path.coords:
            local_x, local_y = GlobalLocal.to_local(
                x, y, origin_x, origin_y, yaw_deg, system
            )
            local_coords.append((local_x, local_y))
        
        return LineString(local_coords)
    
    @staticmethod
    def gap_to_global(
        gap, origin_x: float, origin_y: float, 
        yaw_deg: float, system: str = 'NED'
    ) -> Gap:
        
        global_x1, global_y1 = GlobalLocal.to_global(
            gap.x1, gap.y1, origin_x, origin_y, yaw_deg, system
        )
        global_x2, global_y2 = GlobalLocal.to_global(
            gap.x2, gap.y2, origin_x, origin_y, yaw_deg, system
        )
        
        return Gap(
            x1=global_x1, y1=global_y1,
            x2=global_x2, y2=global_y2,
            start_idx=gap.start_idx,
            end_idx=gap.end_idx
        )


    @staticmethod
    def poly_to_global(
        local_poly: Polygon, 
        origin_x: float, 
        origin_y: float, 
        yaw_deg: float,
        yaw_system: str = 'NED'
    ) -> Polygon:
        """
        Converts a polygon from a local coordinate frame to the global frame.

        Args:
            local_poly (Polygon): The polygon in the local frame (relative to the drone).
            origin_x (float): The drone's global X coordinate.
            origin_y (float): The drone's global Y coordinate.
            yaw_deg (float): The drone's yaw in degrees.
            yaw_system (str): The yaw convention, 'enu' or 'ned'

        Returns:
            Polygon: The polygon in the global coordinate frame.
        """
        # If yaw is 'enu' (0 degrees = East), no conversion is needed.
        # If yaw is 'ned' style (0 degrees = North), we convert it.
        rotation_angle = yaw_deg
        if yaw_system.lower() != 'enu':
            rotation_angle = 90.0 - yaw_deg

        rotated_poly = rotate(local_poly, rotation_angle, origin=(0, 0), use_radians=False)
        global_poly = translate(rotated_poly, xoff=origin_x, yoff=origin_y)

        return global_poly