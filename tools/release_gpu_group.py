#!/usr/bin/env python3
"""Run every selected profile for one worker role, owning and reaping each child."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import release_gpu as gpu
import release_ssh
from release_lib import (ROOT, GPU_PROFILE_TIMEOUT_MINUTES, GROUP_RESERVATION_FD, install_signal_handlers, read_json,
                         release_policy, require, worker_reservation)

CHILD_CLEANUP_GRACE_SECONDS = 30


def check_group(role, directory, output):
    profiles = [p for p in release_policy()["gpu_profiles"] if p["runner_variable"] == role]
    require(profiles, "unknown release worker role")
    directory, output = Path(directory).resolve(), Path(output).resolve()
    # A previous report must never silently join this qualification attempt.
    output.mkdir(parents=True, exist_ok=False)
    transport = release_ssh.transport_config()
    if transport:
        from release import verify_candidate
        data = verify_candidate(directory)
        require({p["id"] for p in profiles} == set(transport["profiles"]), "SSH assignment differs from the worker role")
        for profile in profiles:
            release_ssh.check(transport, "candidate", profile["id"], directory, output / (profile["id"] + ".json"), data["commit"])
        return
    # Reserve the worker once for the whole group. With one reservation per
    # profile, a blocking waiter (another session's GPU window) could take the
    # lock between two profiles and fail the second with "GPU worker is
    # reserved". Profiles share the reservation (worker_for_profile refuses a
    # per-profile lock_directory; release_test.py's
    # test_backend_device_indices_can_differ_but_the_physical_reservation_cannot),
    # and each child reads the same ZINC_RELEASE_WORKER_CONFIG from this
    # environment, so it inherits this descriptor for the same lock file.
    config_path = os.environ.get("ZINC_RELEASE_WORKER_CONFIG")
    require(config_path, "worker must set ZINC_RELEASE_WORKER_CONFIG to its private configuration file")
    lock_directory = read_json(config_path).get("lock_directory")
    require(isinstance(lock_directory, str) and lock_directory, "worker must configure lock_directory")
    lock = Path(lock_directory).expanduser().resolve()
    with worker_reservation(lock) as descriptor, tempfile.TemporaryDirectory(prefix="zinc-gpu-group-") as temporary:
        work = Path(temporary)
        env = {**os.environ, GROUP_RESERVATION_FD: str(descriptor)}
        for profile in profiles:
            print("Checking packaged profile: " + profile["id"], flush=True)
            command = [sys.executable, str(ROOT / "tools/release_gpu.py"), "--directory", str(directory),
                       "--profile", profile["id"], "--output", str(output / (profile["id"] + ".json"))]
            # A profile owns separate server process groups. Let its signal
            # handler reap those before forcibly killing the Python helper.
            with gpu.process(command, work / "private-validation.log", work, env,
                             grace_seconds=CHILD_CLEANUP_GRACE_SECONDS, pass_fds=(descriptor,)) as child:
                try:
                    result = child.wait(timeout=GPU_PROFILE_TIMEOUT_MINUTES * 60)
                except subprocess.TimeoutExpired:
                    raise ValueError(f"packaged GPU profile timed out after {GPU_PROFILE_TIMEOUT_MINUTES} minutes: " + profile["id"]) from None
                require(result == 0, "packaged GPU profile failed: " + profile["id"])


def main():
    install_signal_handlers()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        check_group(args.role, args.directory, args.output)
    except Exception as error:
        detail = str(error) if type(error) is ValueError else type(error).__name__
        raise SystemExit("Packaged worker group failed: " + detail)


if __name__ == "__main__":
    main()
