import os
from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import ExecuteProcess, Shutdown
from launch.substitutions import EnvironmentVariable
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = str(Path(__file__).with_name("t5.yaml"))
    odometry = "t5_odometry" if os.environ.get("T5_FOOT_ODOMETRY") == "true" else "t4_node"
    processes = [
        ExecuteProcess(cmd=[sys.executable, "-m", f"participant.{module}", "--ros-args",
                            "-p", "use_sim_time:=true"], output="screen", on_exit=Shutdown())
        for module in (odometry, "t5_localization", "t5_aruco")
    ]
    processes.append(Node(
        executable=sys.executable,
        name="go1_stride_commands",
        arguments=["-m", "participant.t5_stride"],
        parameters=[{
            "use_sim_time": True,
            "adaptive_gait": ParameterValue(EnvironmentVariable("T5_ADAPTIVE_GAIT", default_value="false"), value_type=bool),
        }],
        output="screen", on_exit=Shutdown(),
    ))
    servers = [("nav2_controller", "controller_server"), ("nav2_planner", "planner_server"),
               ("nav2_behaviors", "behavior_server"), ("nav2_bt_navigator", "bt_navigator")]
    for package, name in servers:
        processes.append(Node(package=package, executable=name, name=name, parameters=[config],
                              remappings=[("cmd_vel", "/t5/nav_cmd_vel")],
                              output="screen", on_exit=Shutdown()))
    # навигация принимает цели только после активации планировщика и контроллера
    processes.append(Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                          name="navigation_lifecycle", parameters=[{"use_sim_time": True,
                          "autostart": True, "node_names": [name for _, name in servers]}],
                          output="screen"))
    return LaunchDescription(processes)
