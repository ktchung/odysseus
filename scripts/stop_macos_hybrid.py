"""Stop Odysseus, ChromaDB, SearXNG, ntfy and both Ajax servers while leaving Colima running."""
import argparse
import os
import signal
import subprocess
import sys
import time

from scripts.macos_hybrid import COMPOSE, DEFAULT_MODEL, ROOT, fetch, listening, output


def listener(port):
    result = subprocess.run(
        ["lsof", "-nP", "-a", "-u", str(os.getuid()), f"-iTCP@127.0.0.1:{port}",
         "-sTCP:LISTEN", "-t"], capture_output=True, text=True,
    )
    pids = set(result.stdout.split())
    if result.returncode or len(pids) != 1:
        raise RuntimeError(f"Cannot identify a unique listener owned by you on port {port}.")
    pid = int(pids.pop())
    if pid <= 1:
        raise RuntimeError("Invalid listener PID.")
    return pid, output("ps", "-ww", "-p", str(pid), "-o", "lstart=,command=")


def stop_server(name, port, dry_run):
    if not listening(port):
        print(f"{name} already stopped.")
        return
    pid, command = listener(port)
    if port == 8000:
        models = fetch(port, "/v1/models")["data"]
        verified = "mlx_vlm_server.py" in command and any(
            row.get("id") in (DEFAULT_MODEL, DEFAULT_MODEL.replace("4bit", "8bit"))
            for row in models
        )
    else:
        verified = "jeff-serve" in command and "ajax-router" in fetch(port, "/health").get("adapters", {})
    if not verified or listener(port) != (pid, command):
        raise RuntimeError(f"Unverified {name} listener on port {port}. Leaving it alone.")
    if dry_run:
        print(f"Would stop {name} (PID {pid}, port {port}).")
        return
    os.kill(pid, signal.SIGTERM)
    for _ in range(60):
        if not listening(port):
            print(f"Stopped {name}.")
            return
        time.sleep(0.25)
    raise RuntimeError(f"Port {port} is still in use after stopping {name}.")


def stop_compose(include_support, dry_run):
    if subprocess.call(["colima", "status"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL):
        print("Colima is unavailable. Skipping Docker services.")
        return
    running = output(*COMPOSE, "ps", "--services", "--status", "running").splitlines()
    targets = ["odysseus"]
    if include_support:
        targets.extend(["chromadb", "searxng", "ntfy"])
    services = [name for name in targets if name in running]
    if not services:
        print("Requested Docker services already stopped.")
    elif dry_run:
        print("Would stop Docker services:", ", ".join(services))
    else:
        subprocess.run([*COMPOSE, "stop", *services], check=True)


def main():
    parser = argparse.ArgumentParser(prog="stop-macos-hybrid.sh", description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Show targets without stopping them")
    support = parser.add_mutually_exclusive_group()
    support.add_argument("--keep-support", dest="include_support", action="store_false",
                         help="Leave ChromaDB, SearXNG and ntfy running")
    support.add_argument("--include-support", action="store_true", help=argparse.SUPPRESS)
    parser.set_defaults(include_support=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    failed = False
    for name, port in [
        ("Docker services", None),
        ("Ajax", 8000),
        ("Ajax Router", 8765),
    ]:
        try:
            if port is None:
                stop_compose(args.include_support, args.dry_run)
            else:
                stop_server(name, port, args.dry_run)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError,
                subprocess.CalledProcessError) as exc:
            # The foreground launcher may have already terminated its child.
            if port is not None and not listening(port):
                print(f"{name} already stopped.")
                continue
            print(f"Could not stop {name}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
