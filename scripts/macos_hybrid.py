"""Run the Ajax MLX model and router on Apple Silicon with Odysseus in Colima."""
import argparse
import json
import os
from pathlib import Path
import platform
import select
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "pewdsiepie/Ajax-9B-MLX-4bit"
HOST = "host.docker.internal"
COMPOSE = ["docker", "--context", "colima", "compose"]
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def snapshot(model):
    home = Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()
    hub = Path(os.getenv("HF_HUB_CACHE", home / "hub")).expanduser()
    repo = hub / ("models--" + model.replace("/", "--"))
    ref = repo / "refs/main"
    if not ref.is_file():
        raise RuntimeError(f"Download {model} with Cookbook before starting hybrid mode.")
    folder = repo / "snapshots" / ref.read_text().strip()
    for item in ("model.safetensors", "ajax-adapter/adapter_config.json",
                 "router/ajax-router/adapter_model.safetensors"):
        if not (folder / item).is_file():
            raise RuntimeError(f"Incomplete Ajax download, missing {item}")
    return folder


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def fetch(port, path):
    with HTTP.open(f"http://127.0.0.1:{port}{path}", timeout=3) as response:
        return json.load(response)


def ready(port, model):
    if port == 8000:
        return any(row.get("id") == model and row.get("loaded") is not False
                   for row in fetch(port, "/v1/models")["data"])
    data = fetch(port, "/health")
    return data.get("status") == "ready" and "ajax-router" in data.get("adapters", {})


def stop_child(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


class DockClosed(Exception):
    pass


def dock_wait(seconds):
    if select.select([sys.stdin], [], [], seconds)[0]:
        raise DockClosed


def start_command(command, wait):
    if wait is time.sleep:
        subprocess.run(command, check=True)
        return
    wait(0)
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        while child.poll() is None:
            wait(0.25)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
    finally:
        stop_child(child)


def serve(stack, port, model, command, *, reuse_only=False, wait=time.sleep):
    wait(0)
    if listening(port):
        if not ready(port, model):
            raise RuntimeError(f"Port {port} is busy or serving a different model.")
        print(f"Reusing the existing server on {port}.", flush=True)
        return None
    if reuse_only:
        raise RuntimeError("--detach requires existing Ajax and router servers.")
    child = subprocess.Popen([sys.executable, *command, "--host", "127.0.0.1",
                              "--port", str(port)], stdin=subprocess.DEVNULL, start_new_session=True)
    stack.callback(stop_child, child)
    deadline = time.monotonic() + 600
    while child.poll() is None and time.monotonic() < deadline:
        try:
            if ready(port, model):
                return child
        except OSError:
            pass
        wait(2)
    raise RuntimeError(f"Ajax service on {port} exited or timed out.")


def check_network(model):
    probe = """
import json, sys, urllib.request
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def get(path):
    with http.open("http://" + sys.argv[1] + path, timeout=8) as response:
        return json.load(response)
if not any(m["id"] == sys.argv[2] for m in get(":8000/v1/models")["data"]):
    sys.exit("Unexpected Ajax model from Docker")
router = get(":8765/health")
if router["status"] != "ready" or "ajax-router" not in router["adapters"]:
    sys.exit("Router unavailable from Docker")
"""
    subprocess.run([*COMPOSE, "exec", "-T", "odysseus", "python", "-c",
                    probe, HOST, model], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Rebuild the local fork image")
    parser.add_argument("--no-open", action="store_true", help="Skip opening the browser")
    parser.add_argument("--detach", action="store_true",
                        help="Leave Compose running with already started host servers")
    parser.add_argument("--dock", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dock:
        if args.detach:
            parser.error("The Dock app requires foreground mode.")
        # Reserve the original pipe for readiness, including when commands print to stdout.
        with os.fdopen(os.dup(1), "w") as status:
            os.dup2(2, 1)
            try:
                launch(args, dock_wait, status)
            except DockClosed:
                pass
    else:
        launch(args, time.sleep)


def launch(args, wait, status=None):
    wait(0)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Hybrid mode requires Apple Silicon and native arm64 Python.")
    os.chdir(ROOT)
    model = os.environ.setdefault("ODYSSEUS_HOST_AJAX_MODEL", DEFAULT_MODEL)
    if model not in (DEFAULT_MODEL, DEFAULT_MODEL.replace("4bit", "8bit")):
        raise RuntimeError("Choose the Ajax MLX 4bit or 8bit model.")
    folder = snapshot(model)
    os.environ["ODYSSEUS_SPEC_ROUTER_URL"] = f"http://{HOST}:8765"
    image = "odysseus:macos-hybrid"
    if status is not None and (ROOT / ".git").exists():
        image += "-" + output("git", "rev-parse", "--short=12", "HEAD")
    os.environ["ODYSSEUS_IMAGE"] = image
    if subprocess.call(["colima", "status"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL):
        start_command(["colima", "start"], wait)
    config = json.loads(output(*COMPOSE, "config", "--format", "json"))
    service = config["services"]["odysseus"]
    port = int(next(p["published"] for p in service["ports"] if p["target"] == 7000))
    if listening(port) or output(*COMPOSE, "ps", "--status", "running", "-q", "odysseus"):
        raise RuntimeError(f"Odysseus is already running or port {port} is busy.")
    if args.build or not output("docker", "--context", "colima", "images", "-q", image):
        start_command([*COMPOSE, "build", "odysseus"], wait)
    with ExitStack() as stack:
        server = ["scripts/mlx_vlm_server.py", "--model", model,
                  "--adapter-path", str(folder / "ajax-adapter")]
        if (folder / "mtp.safetensors").is_file():
            server += ["--draft-model", model, "--draft-kind", "mtp", "--draft-block-size", "3"]
        router = ["scripts/ajax_router_server.py", "--adapters", str(folder / "router")]
        children = [
            serve(stack, 8000, model, server, reuse_only=args.detach, wait=wait),
            serve(stack, 8765, model, router, reuse_only=args.detach, wait=wait),
        ]
        containers = stack.enter_context(ExitStack())
        running = set(output(*COMPOSE, "ps", "--services", "--status", "running").splitlines())
        support = [name for name in ("chromadb", "searxng", "ntfy")
                   if name in config["services"] and name not in running]
        # Compose can start some containers before returning a failure or cancellation.
        if support:
            containers.callback(subprocess.run, [*COMPOSE, "stop", *support], check=True)
            start_command([*COMPOSE, "up", "-d", "--no-recreate", "--wait", *support], wait)
        containers.callback(subprocess.run, [*COMPOSE, "stop", "odysseus"], check=True)
        start_command([*COMPOSE, "up", "-d", "--no-deps", "--no-build",
                       "--pull", "never", "odysseus"], wait)
        url = f"http://127.0.0.1:{port}"
        for _ in range(90):
            try:
                if fetch(port, "/api/health").get("status") == "healthy":
                    break
            except OSError:
                pass
            wait(2)
        else:
            raise RuntimeError("Odysseus startup timed out. Check docker compose logs odysseus.")
        check_network(model)
        print(f"Ready at {url} — Ajax endpoint http://{HOST}:8000/v1.", flush=True)
        if status is not None:
            wait(0)
            print(f"READY {url}", file=status, flush=True)
        elif not args.no_open:
            webbrowser.open(url)
        if args.detach:
            stack.pop_all()
            print("Stop the app, support services and Ajax servers with ./stop-macos-hybrid.sh")
            return
        if status is None:
            print("Ctrl+C to stop.", flush=True)
        while True:
            wait(5)
            if not listening(port) and not output(*COMPOSE, "ps", "--status", "running", "-q", "odysseus"):
                # An external stop command chooses which support services to keep.
                containers.pop_all()
                return
            if any(child and child.poll() is not None for child in children):
                raise RuntimeError("An Ajax service exited.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
