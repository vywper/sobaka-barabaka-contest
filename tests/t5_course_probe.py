"""Внешний клиент для проверки финиша на публичной метровой трассе."""
import argparse
import json
import math
from pathlib import Path
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", type=float, default=22.7)
    parser.add_argument("--y", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--markers", default="[]")
    parser.add_argument("--sim-limit", type=float, help="stop a run after this many simulated seconds")
    args = parser.parse_args()
    rclpy.init()
    node = Node("course_observer", parameter_overrides=[Parameter("use_sim_time", value=True)])
    ids = set()
    nearby_ids = set()
    markers = {row["id"]: row for row in json.loads(args.markers)}
    latest = {}
    for topic in ("/odom", "/odom/ground_truth"):
        node.create_subscription(Odometry, topic, lambda m, key=topic: latest.update({key: m.pose.pose}),
                                 qos_profile_sensor_data)
    def detections(message):
        observed = json.loads(message.data)["ids"]
        ids.update(observed)
        if "/odom/ground_truth" not in latest:
            return
        position = latest["/odom/ground_truth"].position
        for marker_id in observed:
            marker = markers.get(marker_id)
            if marker is None:
                continue
            dx, dy = position.x - marker["x"], position.y - marker["y"]
            angle = marker["yaw_normal"]
            # совпадение id в другом конце трассы не подтверждает наблюдение этой метки
            if math.hypot(dx, dy) <= 4.0 and dx*math.cos(angle) + dy*math.sin(angle) > 0:
                nearby_ids.add(marker_id)

    node.create_subscription(String, "/aruco/detections", detections, 20)
    initial = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
    client = ActionClient(node, NavigateToPose, "/navigate_to_pose")
    # пять камер в программном рендере могут сильно отставать от реального времени
    deadline = time.monotonic() + 5400

    def spin():
        if time.monotonic() > deadline:
            raise TimeoutError("course probe timed out")
        rclpy.spin_once(node, timeout_sec=0.2)

    while len(latest) < 2 or not client.server_is_ready() or not initial.get_subscription_count():
        spin()
    # имя action появляется раньше, чем lifecycle manager разрешит движение
    state = node.create_client(GetState, "/bt_navigator/get_state")
    while True:
        if state.wait_for_service(timeout_sec=1):
            response = state.call_async(GetState.Request())
            while not response.done():
                spin()
            if response.result().current_state.label == "active":
                break
        spin()
    pose = PoseWithCovarianceStamped()
    pose.header.frame_id = "map"
    pose.header.stamp = node.get_clock().now().to_msg()
    pose.pose.pose.orientation.w = 1.0
    initial.publish(pose)
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = "map"
    goal.pose.pose.position.x, goal.pose.pose.position.y = args.x, args.y
    goal.pose.pose.orientation.z = math.sin(args.yaw / 2)
    goal.pose.pose.orientation.w = math.cos(args.yaw / 2)
    start_s = node.get_clock().now().nanoseconds * 1e-9
    wall_start = time.monotonic()
    print(f"navigation started at {start_s:.3f} s sim", flush=True)
    ids.clear()
    nearby_ids.clear()
    sent = client.send_goal_async(goal)
    while not sent.done():
        spin()
    handle = sent.result()
    if not handle.accepted:
        raise ValueError("goal rejected")
    result = handle.get_result_async()
    last_report = 0
    timed_out = False
    while not result.done():
        spin()
        elapsed = node.get_clock().now().nanoseconds * 1e-9 - start_s
        if args.sim_limit is not None and elapsed > args.sim_limit and not result.done():
            timed_out = True
            handle.cancel_goal_async()
            break
        if time.monotonic() - last_report >= 20:
            pos = latest["/odom/ground_truth"].position
            print(f"sim={elapsed:.1f} x={pos.x:.2f} y={pos.y:.2f} markers={sorted(ids)}", flush=True)
            last_report = time.monotonic()
    end_s = node.get_clock().now().nanoseconds * 1e-9
    print(f"navigation: sim={end_s-start_s:.3f} s wall={time.monotonic()-wall_start:.3f} s")
    Path("/tmp/t5-window.json").write_text(json.dumps([start_s, end_s]))
    truth = latest["/odom/ground_truth"]
    q = truth.orientation
    yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
    error = math.hypot(truth.position.x-args.x, truth.position.y-args.y)
    angle = abs(math.remainder(yaw-args.yaw, 2*math.pi))
    status = GoalStatus.STATUS_CANCELED if timed_out else result.result().status
    print(f"status={status} error={error:.3f} m yaw={math.degrees(angle):.1f} deg ids={sorted(ids)}", flush=True)
    coverage_ok = True
    if markers:
        hits, total = len(nearby_ids), len(markers)
        print(f"public marker coverage (near, front side): {hits}/{total} ({hits/total:.1%})")
        coverage_ok = hits >= 0.8 * total
    node.destroy_node()
    rclpy.shutdown()
    if timed_out:
        raise TimeoutError(f"navigation exceeded {args.sim_limit:g} simulated seconds")
    if status != GoalStatus.STATUS_SUCCEEDED or error > 0.5 or angle > math.radians(30):
        raise AssertionError("physical goal or Nav2 action failed")
    if not coverage_ok:
        raise AssertionError("public marker coverage below 80%")


if __name__ == "__main__":
    main()
