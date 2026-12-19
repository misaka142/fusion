"""Read-only Livox/FAST-LIO process supervision and local odometry checks."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time

import numpy as np

from .fastlio_udp_bridge import emit_g1_fastlio_config_yaml, unpack_lio_udp_packet
from .depth_box_perception import Mid360WorldMapper


def packet_report(received, stamps):
    if len(received) != 100 or len(stamps) != 100 or not np.isfinite([received, stamps]).all():
        raise ValueError("Need 100 finite packet times")
    dt, ds = np.diff(received), np.diff(stamps)
    if stamps[0] <= 0 or min(ds) <= 0 or min(dt) <= 0 or max(max(dt), max(ds)) >= 0.50:
        raise ValueError("Invalid odometry sequence or >=0.50 s gap")
    rx_span = float(received[-1] - received[0])
    src_span = float(stamps[-1] - stamps[0])
    if abs(src_span - rx_span) >= 0.50:
        raise ValueError("Odometry source/receive elapsed time drift >=0.50 s (queued burst or stalled replay)")
    return dict(packets=len(stamps), receive_hz=float(1/np.mean(dt)),
                max_gap_s=float(max(dt)), max_source_gap_s=float(max(ds)),
                elapsed_drift_s=float(src_span - rx_span))


def check_udp():
    received, stamps, positions = [], [], []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 28510))
        sock.setblocking(False)
        for _ in range(4096):
            try:
                sock.recv(256)
            except BlockingIOError:
                break
        sock.settimeout(3.)
        while len(stamps) < 100:
            packet = unpack_lio_udp_packet(sock.recv(256))
            if packet is None:
                raise ValueError("Malformed FAST-LIO packet")
            received.append(time.monotonic())
            stamps.append(packet[0])
            positions.append(packet[1][:3, 3])
            sock.settimeout(.5)
    report = packet_report(received, stamps)
    report["end_displacement_m"] = float(np.linalg.norm(positions[-1] - positions[0]))
    return report


def check_sensors(node, directory):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from livox_ros_driver2.msg import CustomMsg
    from sensor_msgs.msg import Imu

    samples = {}
    subs = [node.create_subscription(msg, name, lambda data, key=name: samples.update({key: data}),
                                     qos_profile_sensor_data)
            for name, msg in (("/livox/lidar", CustomMsg), ("/livox/imu", Imu))]
    try:
        end = time.monotonic() + 15
        while len(samples) < 2 and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.2)
        if len(samples) < 2:
            raise RuntimeError("Missing Livox CustomMsg or IMU")
        points = np.array([(p.x, p.y, p.z) for p in samples["/livox/lidar"].points])
        if len(points) < 30:
            raise RuntimeError("Empty Mid-360 point cloud")
        points = points[np.isfinite(points).all(axis=1)]
        np.save(directory / "mid_raw.npy", points)
        result = Mid360WorldMapper.check_raw_pointcloud_upside_down(points)
        (directory / "mid_mount_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("Raw cloud:", json.dumps(result))
        if "residual_tilt_vs_urdf_deg" in result and result["residual_tilt_vs_urdf_deg"] > 3.5:
            print(
                f"[WARN] Mid-360 ground normal residual tilt vs URDF (+2.3 deg) is "
                f"{result['residual_tilt_vs_urdf_deg']:.2f} deg (measured_pitch_urdf_deg="
                f"{result['measured_pitch_urdf_deg']:.2f} deg). Verify +2.3 vs -2.3 deg physical tilt before carry!"
            )
        if not result["valid"] or not result["is_inverted"]:
            raise RuntimeError("Check Mid-360 mounting and raw coordinates")
    finally:
        for sub in subs:
            node.destroy_subscription(sub)


def stop_group(process):
    # Every launch has its own session, including child nodes spawned by ros2 launch.
    for sig, delay in ((signal.SIGINT, 5), (signal.SIGTERM, 2), (signal.SIGKILL, 1)):
        try:
            os.killpg(process.pid, sig)
            end = time.monotonic() + delay
            while time.monotonic() < end:
                process.poll()
                os.killpg(process.pid, 0)
                time.sleep(.10)
        except ProcessLookupError:
            break
    process.wait(timeout=2)


def launch(origin, directory):
    if os.environ.get("ROS_DISTRO") == "noetic" or os.environ.get("ROS_VERSION") == "1":
        raise RuntimeError(
            "Current terminal loaded ROS 1 Noetic. `run_real.sh localization` supervises the compiled ROS 2 Foxy "
            "`~/fusion_ros2_ws` chain (open terminal B and select 1/foxy, then source /opt/ros/foxy/setup.bash & "
            "~/fusion_ros2_ws/install/setup.bash). If you launch livox + fast_lio under ROS 1 Noetic directly, "
            "bridge `/Odometry` with `python3 -m scripts.sim2real.fastlio_udp_bridge --ros_version ros1 --odom_frame imu`."
        )
    if os.environ.get("ROS_DOMAIN_ID") != "42":
        raise RuntimeError("Start localization via run_real.sh in ROS domain 42")
    import rclpy

    children = []

    def start(name, cmd):
        print("Starting", name, *cmd)
        with (directory / (name + ".log")).open("wb") as output:
            proc = subprocess.Popen(cmd, start_new_session=True, stdout=output, stderr=subprocess.STDOUT)
        children.append((name, proc))

    def alive():
        for name, proc in children:
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited. Inspect {directory}/{name}.log")

    def interrupted(*_):
        raise KeyboardInterrupt

    rclpy.init()
    node = rclpy.create_node("fusion_lio_supervisor")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind(("127.0.0.1", 28510))
        for pkg in ("livox_ros_driver2", "fast_lio"):
            subprocess.run(["ros2", "pkg", "prefix", pkg], check=True, timeout=10)
        time.sleep(1)
        if any(node.count_publishers(t) for t in ("/livox/lidar", "/livox/imu", "/Odometry")):
            raise RuntimeError("Existing ROS publishers. Do not start a second chain.")
        cfg = emit_g1_fastlio_config_yaml(directory / "mid360_g1.yaml", ros_version="ros2")
        start("livox", ["ros2", "launch", "livox_ros_driver2", "msg_MID360_launch.py"])
        check_sensors(node, directory)
        alive()
        start("mapping", ["ros2", "launch", "fast_lio", "mapping.launch.py",
                          f"config_path:={directory}", f"config_file:={cfg.name}", "rviz:=false"])
        end = time.monotonic() + 25
        while node.count_publishers("/Odometry") == 0 and time.monotonic() < end:
            alive()
            time.sleep(.2)
        if any(node.count_publishers(t) != 1 for t in ("/livox/lidar", "/livox/imu", "/Odometry")):
            raise RuntimeError("Missing or duplicate sensor/odometry publisher")
        start("bridge", [sys.executable, "-u", "-m", "scripts.sim2real.fastlio_udp_bridge",
                         "--ros_version", "ros2", "--odom_frame", origin, "--odom_topic", "/Odometry"])
        print("Keep this terminal running. In the control terminal run: bash run_real.sh udp")
        while True:
            alive()
            time.sleep(.5)
    except KeyboardInterrupt:
        print("Stopping this localization chain.")
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        for name, proc in reversed(children):
            stop_group(proc)
        node.destroy_node()
        rclpy.shutdown()
