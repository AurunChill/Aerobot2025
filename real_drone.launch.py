#!/usr/bin/env python3

import launch_ros.actions as actions
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    ld = LaunchDescription()

    # Transform publishers for real drone
    lidar_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=["0", "0", "0.1", "0", "0", "0", "base_link", "lidar_link"]
    )
    ld.add_action(lidar_tf)

    camera_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher", 
        arguments=["0.1", "0", "-0.05", "0", "0", "0", "base_link", "camera_link"]
    )
    ld.add_action(camera_tf)

    odom_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=["0", "0", "0", "0", "0", "0", "map", "odom"]
    )
    ld.add_action(odom_tf)

    # MAVROS node
    mavros_node = Node(
        package='mavros',
        executable='mavros_node',
        parameters=[{
            'fcu_url': '/dev/ttyACM0:57600',  # Adjust for your connection
            'gcs_url': '',
            'target_system_id': 1,
            'target_component_id': 1,
            'fcu_protocol': 'v2.0'
        }],
        output='screen'
    )
    ld.add_action(mavros_node)

    return ld