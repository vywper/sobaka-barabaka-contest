import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

from run_t2_sim import DDS_CONFIG, SIMULATOR


def start_contact_probe(docker, sim, tests, world, per_step=False):
    if per_step:
        # пустая модель подключает наблюдатель без коллизий, сенсоров и массы робота
        for filename in ("t5_step_contacts.cc", "t5_step_contacts.sdf"):
            subprocess.run(docker + ["cp", str(tests / filename), f"{sim}:/tmp/{filename}"], check=True)
        subprocess.run(docker + ["exec", sim, "bash", "-ec",
                       "g++ -shared -fPIC /tmp/t5_step_contacts.cc $(pkg-config --cflags --libs gazebo) "
                       "-std=c++17 -O2 -o /tmp/libstep_contacts.so"], check=True)
        subprocess.run(docker + ["exec", sim, "bash", "-ec",
                       "source /opt/ros/humble/setup.bash; ros2 run gazebo_ros spawn_entity.py "
                       "-entity local_contact_recorder -file /tmp/t5_step_contacts.sdf"],
                       check=True, timeout=60)
    else:
        subprocess.run(docker + ["cp", str(tests / "t5_contacts.cc"), f"{sim}:/tmp/t5_contacts.cc"], check=True)
        subprocess.run(docker + ["exec", sim, "bash", "-ec",
                       'g++ /tmp/t5_contacts.cc $(pkg-config --cflags --libs gazebo) -std=c++17 -o /tmp/t5_contacts'],
                       check=True)
        subprocess.run(docker + ["exec", "-d", sim, "bash", "-ec",
                       'exec /tmp/t5_contacts "$1" > /tmp/t5-contacts.log', "observer", world], check=True)
    for _ in range(60):
        if subprocess.run(docker + ["exec", sim, "test", "-s", "/tmp/t5-contacts.log"]).returncode == 0:
            return
        time.sleep(1)
    raise TimeoutError("no Gazebo physics contact samples")


def check_contacts(docker, sim, probe, limit=None):
    with tempfile.TemporaryDirectory() as directory:
        window = Path(directory) / "window.json"
        subprocess.run(docker + ["cp", f"{probe}:/tmp/t5-window.json", str(window)], check=True)
        start, end = json.loads(window.read_text())
    # наблюдатель физики может дочитывать очередь после получения результата action
    for _ in range(60):
        log = subprocess.check_output(docker + ["exec", sim, "cat", "/tmp/t5-contacts.log"], text=True)
        rows = log.splitlines()
        samples = [float(row.split()[2]) for row in rows if row.startswith("sample ")]
        if samples and samples[0] <= start and samples[-1] >= end:
            contacts = [row for row in rows if row.startswith("contact ") and start <= float(row.split()[1]) <= end]
            if contacts:
                raise AssertionError(f"forbidden contacts observed: {len(contacts)}; first: {contacts[0]}")
            if any(float(row.split()[2]) >= start and float(row.split()[1]) <= end
                   for row in rows if row.startswith("gap ")):
                raise RuntimeError("missing physics samples during navigation")
            print("forbidden contacts: 0")
            if limit is not None and end - start > limit:
                raise AssertionError(f"navigation took {end-start:.3f} s, limit is {limit} s")
            return
        time.sleep(1)
    raise RuntimeError("contact samples do not cover the navigation interval")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="go1-shotigolova:t5-local")
    parser.add_argument("--width", choices=("1.0", "2.0"), default="1.0")
    parser.add_argument("--no-cameras", action="store_true", help="navigation-only diagnostic")
    parser.add_argument("--wsl-gpu", action="store_true", help="render camera images via WSL D3D12")
    parser.add_argument("--check-contacts", action="store_true", help="also verify contacts in Gazebo")
    parser.add_argument("--step-contacts", action="store_true", help="read Gazebo contacts directly at each physics step")
    parser.add_argument("--adaptive-gait", action=argparse.BooleanOptionalAction,
                        help="override the participant image's joint and IMU gait feedback")
    parser.add_argument("--foot-odometry", action=argparse.BooleanOptionalAction,
                        help="override the participant image's foot-motion prediction")
    parser.add_argument("--acceptance", action="store_true", help="require the full 1 m course, cameras, clean contacts and a finish within 255 sim seconds")
    parser.add_argument("--results", type=Path, help="save logs in a separate directory per run")
    parser.add_argument("--repetitions", type=int, default=1, help="start a fresh simulator for each run")
    args = parser.parse_args()
    if args.acceptance and (args.no_cameras or args.width != "1.0"):
        parser.error("--acceptance requires the 1 m course and five cameras")
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    for index in range(args.repetitions):
        print(f"run {index + 1}/{args.repetitions}", flush=True)
        run_course(args)


def run_course(args):
    check_physics = args.check_contacts or args.acceptance or args.step_contacts
    tag = uuid.uuid4().hex[:8]
    sim, nav, probe = [f"go1-t5-{kind}-{tag}" for kind in ("sim", "nav", "probe")]
    ros = ["--platform", "linux/amd64", "-e", "ROS_DOMAIN_ID=59",
           "-e", "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp", "-e", f"CYCLONEDDS_URI={DDS_CONFIG}"]
    shared = ["--network", f"container:{sim}", *ros]
    camera = "false" if args.no_cameras else "true"
    graphics = ["-e", "LIBGL_ALWAYS_SOFTWARE=1", "-e", "LP_NUM_THREADS=4"]
    if args.wsl_gpu:
        # только симулятору нужен gpu для рендеринга пяти камер
        graphics = ["--device", "/dev/dxg", "-v", "/usr/lib/wsl:/usr/lib/wsl:ro",
                    "-e", "LD_LIBRARY_PATH=/usr/lib/wsl/lib", "-e", "LIBGL_ALWAYS_SOFTWARE=0",
                    "-e", "GALLIUM_DRIVER=d3d12", "-e", "MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA"]
    docker = ["docker", "--context", "desktop-linux" if sys.platform == "win32" else "default"]
    tests = Path(__file__).resolve().parent
    try:
        subprocess.run(docker + ["run", "-d", "--name", sim, "--network", "none", *ros,
                       "-e", "GO1_DDS_LOCAL=1", *graphics,
                       SIMULATOR, "ros2", "launch", "go1_simulation", "scenario.launch.py",
                       "scenario:=course", "lockstep:=true", "gui:=false", "auto_goal:=false",
                       f"width:={args.width}", f"cameras:={camera}", f"rgbd_camera:={camera}"], check=True)
        world = "course_w10" if args.width == "1.0" else "course_w20"
        if check_physics:
            start_contact_probe(docker, sim, tests, world, args.step_contacts)
        overrides = []
        for key, enabled in (("T5_ADAPTIVE_GAIT", args.adaptive_gait), ("T5_FOOT_ODOMETRY", args.foot_odometry)):
            if enabled is not None:
                overrides.extend(["-e", f"{key}={str(enabled).lower()}"])
        subprocess.run(docker + ["run", "-d", "--name", nav, *shared, *overrides, args.image, "T5"], check=True)
        # только внешний клиент знает координаты финиша демонстрационной трассы
        markers = "[]"
        if not args.no_cameras:
            reference = f"/home/ros/go1_ws/src/go1_config/maps/{world}_markers.yaml"
            markers = subprocess.check_output(docker + ["exec", sim, "python3", "-c",
                'import json,sys,yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1]))["markers"]))',
                reference], text=True).strip()
        limits = ["--sim-limit", "255"] if args.acceptance else []
        subprocess.run(docker + ["run", "--name", probe, *shared, "-v", f"{tests}:/tests:ro",
                       "--entrypoint", "bash", args.image, "-ec",
                       'source /opt/ros/humble/setup.bash; exec python3 -u /tests/t5_course_probe.py "$@"',
                       "probe", "--y", "0.0" if args.width == "1.0" else "0.35",
                       "--markers", markers, *limits], check=True)
        if check_physics:
            check_contacts(docker, sim, probe, 255 if args.acceptance else None)
    finally:
        try:
            if args.results:
                directory = args.results / tag
                directory.mkdir(parents=True)
                images = {}
                for container in (sim, nav):
                    info = subprocess.run(docker + ["inspect", "--format", "{{.Image}}", container],
                                          capture_output=True, text=True)
                    if info.returncode == 0:
                        images[container] = info.stdout.strip()
                (directory / "run.json").write_text(json.dumps({
                    "images": images,
                    "participant_tag": args.image,
                    "course_width": args.width,
                    "cameras": not args.no_cameras,
                    "adaptive_gait_override": args.adaptive_gait,
                    "foot_odometry_override": args.foot_odometry,
                    "per_step_contacts": args.step_contacts,
                    "acceptance_limit_s": 255 if args.acceptance else None,
                }, indent=2) + "\n", encoding="utf-8")
                for name, filename in ((probe, "course.log"), (nav, "nav.log")):
                    with (directory / filename).open("wb") as output:
                        subprocess.run(docker + ["logs", name], stdout=output, stderr=subprocess.STDOUT)
                subprocess.run(docker + ["cp", probe + ":/tmp/t5-window.json", str(directory / "window.json")], capture_output=True)
                if check_physics:
                    subprocess.run(docker + ["cp", sim + ":/tmp/t5-contacts.log", str(directory / "physics.log")], capture_output=True)
        finally:
            subprocess.run(docker + ["rm", "-f", probe, nav, sim], capture_output=True)


if __name__ == "__main__":
    main()
