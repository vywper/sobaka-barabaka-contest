import argparse
from pathlib import Path
import subprocess
import sys
import uuid

from run_t2_sim import DDS_CONFIG, SIMULATOR, TESTS

# проверка Т4 в официальном Gazebo Highlevel с lockstep.


def main():
    # запускает симулятор, участника и тестовый контейнер, проверяет команды движения и сравнивает с эталоном.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default="desktop-linux" if sys.platform == "win32" else "default")
    parser.add_argument("--image", default="go1-shotigolova:t4-local")
    parser.add_argument("--route", choices=("square", "mixed"), default="square")
    parser.add_argument("--trace-dir", type=Path, help="Каталог для записи фактических траекторий")
    args = parser.parse_args()
    docker = ["docker", "--context", args.context]
    token = uuid.uuid4().hex[:10]
    simulator, participant, probe = (f"go1-t4-{role}-{token}" for role in ("sim", "participant", "probe"))
    ros = ["--pull", "never", "--platform", "linux/amd64", "-e", "ROS_DOMAIN_ID=52",
           "-e", "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp", "-e", "ROS_LOCALHOST_ONLY=0",
           "-e", f"CYCLONEDDS_URI={DDS_CONFIG}"]
    trace_mount = []
    probe_args = ["--route", args.route]
    if args.trace_dir is not None:
        trace_dir = args.trace_dir.resolve()
        trace_dir.mkdir(parents=True, exist_ok=True)
        # Запись доступна только тестовому контейнеру, который собирает обе траектории.
        trace_mount = ["--mount", f"type=bind,source={trace_dir},target=/t4-trace"]
        probe_args.extend(["--trace", f"/t4-trace/{args.route}.npz"])
    subprocess.run(docker + ["image", "inspect", args.image], stdout=subprocess.DEVNULL, check=True)
    if subprocess.run(docker + ["image", "inspect", SIMULATOR], capture_output=True).returncode:
        subprocess.run(docker + ["pull", "--platform", "linux/amd64", SIMULATOR], check=True)
    try:
        # запускаем симулятор и участника в одной сети, чтобы они могли обмениваться сообщениями DDS.
        subprocess.run(docker + ["run", "-d", "--name", simulator, "--network", "none",
                                 "-e", "GO1_DDS_LOCAL=1", "-e", "LIBGL_ALWAYS_SOFTWARE=1",
                                 "-e", "LP_NUM_THREADS=4", *ros, SIMULATOR, "ros2", "launch",
                                 "go1_simulation", "scenario.launch.py", "scenario:=highlevel",
                                 "gui:=false", "cameras:=false", "lockstep:=true"], check=True)
        shared_network = f"container:{simulator}"
        # запускаем участника в той же сети, чтобы он мог получать сообщения DDS от симулятора.
        subprocess.run(docker + ["run", "-d", "--name", participant, "--network", shared_network,
                                 *ros, args.image, "T4"], check=True)
        # команды движения и сравнение с эталоном находятся в отдельном тестовом контейнере.
        subprocess.run(docker + ["run", "--name", probe, "--network", shared_network, *ros,
                                 "--mount", f"type=bind,source={TESTS},target=/t4-tests,readonly",
                                 *trace_mount,
                                 "--entrypoint", "/bin/bash", args.image, "-ec",
                                 'source /opt/ros/humble/setup.bash; exec python3 /t4-tests/t4_sim_probe.py "$@"',
                                 "t4-probe", *probe_args], check=True, timeout=600)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        for name in (participant, simulator):
            print(f"Логи {name}", file=sys.stderr, flush=True)
            subprocess.run(docker + ["logs", "--tail", "60", name], timeout=10)
        return 1
    finally:
        subprocess.run(docker + ["rm", "-f", probe, participant, simulator], capture_output=True, timeout=30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
