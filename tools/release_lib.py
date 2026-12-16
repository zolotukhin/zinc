"""Shared release policy and archive validation. Development/CI only; stdlib only."""

import hashlib
import contextlib
import gzip
import json
import math
import os
import re
import signal
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
SEMVER = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:-(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
SHA = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
SAFE_PATH = re.compile(r"[A-Za-z0-9_./+-]+")
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
MAX_UNPACKED_BYTES = 512 * 1024 * 1024
MAX_MEMBERS = 4096
GPU_PROFILE_TIMEOUT_MINUTES = 150
# release_gpu_group.py holds one worker reservation for all of a role's
# profiles and hands each release_gpu.py child the locked descriptor under
# this variable, so no other waiter can take the GPU between profiles.
GROUP_RESERVATION_FD = "ZINC_RELEASE_GROUP_RESERVATION_FD"
GPU_GROUP_OVERHEAD_MINUTES = 15
# Vulkan GPU roles prove that a client that disconnects mid-prefill does not
# poison its generation slot. The probe needs a 3,000-token prompt still in
# prefill when the server's one-second keepalive fires, so it runs on the
# slowest-prefilling model the release Vulkan role qualifies (Gemma 4 is still
# benchmarked on Intel but no longer gates releases). On the Intel B70 Qwen 3.8 27B prefills those tokens in about
# 1.65 s and the keepalive lands near 1.1 s; the server sees the disconnect
# only on its next keepalive write, so there the prefill completes and the
# probe proves slot recovery rather than an early abort. Its recovery bound
# never distinguished the two: Gemma 4 31B's uncancelled prefill also fit in it.
PREFILL_CANCELLATION_MODEL = "qwen38-27b-q4k-m"
REFERENCE_LIBRARY_NAME = re.compile(r"lib(?:ggml|llama)[A-Za-z0-9_.+-]*\.(?:so(?:\.[0-9]+)*|dylib|a)")
# Explicit engine/docs ancestry is reusable. Everything else is a release
# input by default, including new tooling/workflow names and driver setup.
# Catalog status/pins remain part of qualification despite living in src/.
REUSABLE_SOURCE_PREFIXES = ("src/", "docs/", "site/", "writing/", "research/", "assets/", "benchmarks/")


def install_signal_handlers():
    """Unwind owned subprocess/keychain cleanup on normal Actions cancellation."""
    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment_main_only(environment, branches):
    """One main-branch rule; tag rules, globs and broad protected access fail."""
    restriction = environment.get("deployment_branch_policy") if isinstance(environment, dict) else None
    return (isinstance(restriction, dict) and restriction.get("custom_branch_policies") is True and
            restriction.get("protected_branches") is False and isinstance(branches, list) and len(branches) == 1 and
            isinstance(branches[0], dict) and branches[0].get("name") == "main" and branches[0].get("type") == "branch")


def environment_requires_reviewers(environment):
    """A malformed reviewer entry cannot stand in for a configured approval."""
    rules = environment.get("protection_rules") if isinstance(environment, dict) else None
    if not isinstance(rules, list):
        return False
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("type") != "required_reviewers":
            continue
        reviewers = rule.get("reviewers")
        if not isinstance(reviewers, list) or not reviewers:
            return False
        for reviewer in reviewers:
            if not isinstance(reviewer, dict) or reviewer.get("type") not in ("User", "Team"):
                return False
            identity = reviewer.get("reviewer")
            if not isinstance(identity, dict) or type(identity.get("id")) is not int or identity["id"] <= 0:
                return False
        return True
    return False


def version(value):
    require(isinstance(value, str) and SEMVER.fullmatch(value), "invalid semantic version")
    return value


def source_sha(value):
    require(isinstance(value, str) and SHA.fullmatch(value), "source commit must be a full lowercase SHA")
    return value


def git_inspection(args, message, root=None, timeout=30):
    try:
        result = subprocess.run(["git", *args], cwd=root or ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ValueError(message + " timed out") from None
    require(result.returncode == 0, message)
    return result.stdout


def git_revision(ref, root=None):
    return source_sha(git_inspection(["rev-parse", "--verify", ref + "^{commit}"],
                                    "release source revision is unavailable", root).strip())


def frozen_checkout(root=None):
    """The dispatched workflow SHA, never a later tip of the main branch."""
    commit = git_revision("HEAD", root)
    dispatched = os.environ.get("GITHUB_SHA")
    if dispatched:
        require(commit == source_sha(dispatched), "release checkout differs from the dispatched workflow SHA")
    return commit


def require_source_ancestor(older, newer, root=None):
    git_inspection(["merge-base", "--is-ancestor", source_sha(older), source_sha(newer)],
                   "release source must be an ancestor of the frozen workflow", root)


def verify_release_sources(older, newer, root=None):
    """Fail before build/publication if the selected source uses other gates."""
    require_source_ancestor(older, newer, root)
    changed = git_inspection(["diff", "--name-only", "--no-renames", "-z", older, newer], "release input comparison failed", root)
    paths = [path for path in changed.split("\0") if path]
    reusable = lambda path: path != "src/model/catalog.zig" and (path.startswith(REUSABLE_SOURCE_PREFIXES) or
                                                                ("/" not in path and path.endswith(".md")))
    require(all(reusable(path) for path in paths),
            "release qualification inputs changed; prepare a fresh candidate from the current workflow")


def comparison_proves_ancestor(comparison, commit):
    """Require the requested immutable base, not just an API status string."""
    return (isinstance(comparison, dict) and comparison.get("status") in ("ahead", "identical") and
            type(comparison.get("behind_by")) is int and comparison["behind_by"] == 0 and
            isinstance(comparison.get("base_commit"), dict) and comparison["base_commit"].get("sha") == commit and
            isinstance(comparison.get("merge_base_commit"), dict) and comparison["merge_base_commit"].get("sha") == commit)


RESERVATION_MARKER = b"zinc-flock-reservation-v1\n"


@contextlib.contextmanager
def worker_reservation(path):
    """Kernel lock survives cancellation safely; unknown legacy reservations stay busy.

    Yields the locked descriptor, which release_gpu_group.py passes to its
    profile runs (see inherited_reservation)."""
    import fcntl
    path = Path(path)
    require(path.is_absolute() and path.parent.is_dir(), "worker reservation parent is missing")
    # Keep this file: unlinking a flock inode lets two processes lock different
    # files under the same name. The kernel releases it even after SIGKILL.
    descriptor = os.open(path.parent / ("." + path.name + ".flock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("GPU worker is reserved; no process was interrupted") from None
        marker_name = ".zinc-flock-reservation-v1"
        with tempfile.TemporaryDirectory(prefix="." + path.name + ".preparing-", dir=path.parent) as temporary:
            prepared = Path(temporary)
            with (prepared / marker_name).open("x") as stream:
                stream.write("zinc-flock-reservation-v1\n")
            try:
                rename_worker_directory(prepared, path)
            except FileExistsError:
                pass
        # Publish a fully marked directory atomically. Plain rename() could
        # replace an empty reservation owned by a live older harness.
        marker = path / marker_name
        require(path.is_dir() and not path.is_symlink() and marker.is_file() and not marker.is_symlink() and
                marker.read_bytes() == RESERVATION_MARKER and set(path.iterdir()) == {marker},
                "GPU worker is reserved; inspect the legacy reservation without interrupting its owner")
        try:
            yield descriptor
        finally:
            # Retire the marked directory before removing its contents, so a
            # kill during cleanup cannot leave an unmarked active reservation.
            require(not path.is_symlink() and set(path.iterdir()) == {marker}, "worker reservation changed while held")
            with tempfile.TemporaryDirectory(prefix="." + path.name + ".retiring-", dir=path.parent) as temporary:
                rename_worker_directory(path, Path(temporary) / "reservation")
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def inherited_reservation(path, descriptor_text):
    """Run inside the reservation a release_gpu_group.py parent holds for all its profiles.

    The parent keeps the lock and the published directory; this neither
    re-acquires nor retires them. It proves the descriptor is this worker's
    lock file, that it holds the lock, and that the reservation is published.
    """
    import fcntl
    import stat
    path = Path(path)
    require(isinstance(descriptor_text, str) and re.fullmatch(r"[0-9]{1,9}", descriptor_text) is not None,
            "inherited worker reservation descriptor is malformed")
    descriptor = int(descriptor_text)
    try:
        held = os.fstat(descriptor)
        named = os.stat(path.parent / ("." + path.name + ".flock"), follow_symlinks=False)
    except OSError:
        raise ValueError("inherited worker reservation is not open in this process; "
                         "only release_gpu_group.py sets " + GROUP_RESERVATION_FD) from None
    require(stat.S_ISREG(named.st_mode) and (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino),
            "inherited descriptor is not this worker's reservation")
    try:
        # The child shares the parent's open file description, so for the
        # owner this is a no-op; a descriptor that does not hold the lock
        # meets the current holder here. Never LOCK_UN: on a shared
        # description that would release the parent's reservation.
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError("GPU worker is reserved; no process was interrupted") from None
    marker = path / ".zinc-flock-reservation-v1"
    def published():
        return (path.is_dir() and not path.is_symlink() and marker.is_file() and not marker.is_symlink() and
                marker.read_bytes() == RESERVATION_MARKER and set(path.iterdir()) == {marker})
    require(published(), "inherited worker reservation is not published")
    yield descriptor
    require(published(), "worker reservation changed while held")


def rename_worker_directory(source, destination):
    """Atomic directory publication without replacing even an empty owner."""
    import ctypes
    import sys
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(os.fsencode(source), os.fsencode(destination), 4)  # RENAME_EXCL
    else:
        require(sys.platform.startswith("linux"), "unsupported GPU worker operating system")
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1)  # AT_FDCWD, RENAME_NOREPLACE
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, f"duplicate JSON key: {key}")
            obj[key] = value
        return obj
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


# Release tests point this at a copy of the live policy with a fixed launch
# scope, so the contract tests do not follow the scope of the next release.
POLICY_PATH = ROOT / "config/release/targets.json"


def policy(path=None):
    data = read_json(path or POLICY_PATH)
    require(data.get("schema_version") == 1, "unsupported release policy")
    soak_spec = data.get("lifecycle_soak")
    if soak_spec is not None:
        from model_lifecycle_soak import policy_settings
        policy_settings(soak_spec)
    ids = [t["id"] for t in data["targets"]]
    require(len(ids) == len(set(ids)) == 3, "release requires three unique targets")
    require({t["backend"] for t in data["targets"]} == {"vulkan", "metal", "rocm"}, "unexpected release backends")
    profiles = data["gpu_profiles"]
    require(len(profiles) == len({p["id"] for p in profiles}) > 0, "duplicate or empty GPU policy")
    require(all(p["target"] in ids for p in profiles), "unknown GPU artifact target")
    require(all(type(p.get("legacy", False)) is bool for p in profiles), "GPU profile legacy flag must be a boolean")
    # Optional fields are checked only when present, so a misspelled one must fail here.
    require(all(set(p) <= {"id", "target", "family", "runner_variable", "models", "benchmark_models", "legacy"} for p in profiles),
            "unknown GPU profile field")
    models = data["models"]
    model_ids = {m["id"] for m in models}
    require(len(model_ids) == len(models) > 0, "duplicate/empty model policy")
    for model in models:
        source_sha(model["revision"])
        require(DIGEST.fullmatch(model["sha256"]) and model["size_bytes"] > 0 and model["context"] >= 2048,
                "model policy requires pinned bytes and a context limit")
        window = model.get("sliding_window")
        require((window is None and not model["id"].startswith("gemma4-")) or
                (type(window) is int and 0 < window and window + 256 <= model["context"]),
                "Gemma policy requires a sliding-window boundary reference")
    probes = data.get("allocation_failure_probes", {})
    require(isinstance(probes, dict), "invalid allocation failure policy")
    for identifier, cases in probes.items():
        profile = next((p for p in profiles if p["id"] == identifier), None)
        require(profile is not None and profile["target"].endswith("rocm") and isinstance(cases, list) and cases,
                "allocation failure probes require a native Linux profile")
        for case in cases:
            require(isinstance(case, dict) and set(case) == {"initial_model", "replacement_model", "context"} and
                    case["initial_model"] in profile["models"] and case["replacement_model"] in profile["models"] and
                    case["initial_model"] != case["replacement_model"] and type(case["context"]) is int and
                    2048 <= case["context"] <= 262144, "invalid allocation failure probe")
    require(all(p.get("models") and set(p["models"]).issubset(model_ids) and len(set(p["models"])) == len(p["models"]) for p in profiles),
            "GPU profile is missing its required model matrix")
    # A role may benchmark and list more models than gate its release; every
    # release-qualified model must still be in that wider matrix.
    require(all("benchmark_models" not in p or (
                isinstance(p["benchmark_models"], list) and len(set(p["benchmark_models"])) == len(p["benchmark_models"]) and
                set(p["models"]) <= set(p["benchmark_models"]) <= model_ids) for p in profiles),
            "GPU profile benchmark matrix must contain its release models")
    source_sha(data["reference"]["commit"])
    generation = data["reference"].get("generation", {})
    require(set(generation) == {"batch_size", "micro_batch", "parallel", "kv_cache", "flash_attention"} and
            type(generation["batch_size"]) is int and type(generation["micro_batch"]) is int and
            1 <= generation["micro_batch"] <= generation["batch_size"] <= 4096 and
            type(generation["parallel"]) is int and generation["parallel"] == 1 and
            generation["kv_cache"] == "f32" and type(generation["flash_attention"]) is bool,
            "invalid reference generation policy")
    agreement = data["reference"].get("agreement", {})
    require(set(agreement) == {"cases", "tokens_per_case", "min_exact_fraction", "max_logprob_gap", "max_near_ties_per_case"} and
            type(agreement["cases"]) is int and agreement["cases"] > 0 and
            type(agreement["tokens_per_case"]) is int and 1 <= agreement["tokens_per_case"] <= 20 and
            type(agreement["min_exact_fraction"]) in (int, float) and 0.95 <= agreement["min_exact_fraction"] <= 1 and
            type(agreement["max_logprob_gap"]) in (int, float) and 0 <= agreement["max_logprob_gap"] <= 0.05 and
            type(agreement["max_near_ties_per_case"]) is int and 0 <= agreement["max_near_ties_per_case"] <= 1,
            "invalid reference agreement policy")
    require(data["toolchain"]["zig"] == (ROOT / ".zig-version").read_text().strip(), "release compiler differs from repository pin")
    source_sha(data["toolchain"]["vulkan_headers"]["commit"])
    require(DIGEST.fullmatch(data["toolchain"]["vulkan_headers"]["sha256"]), "Vulkan headers must be checksum-pinned")
    # Frozen policies from before ROCm 10.2 have no entry: their build image pinned ROCm.
    rocm = data["toolchain"].get("rocm")
    require(rocm is None or (
            set(rocm) == {"version", "apt_repository", "apt_suite", "key_url", "key_sha256", "packages"} and
            re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", rocm["version"]) and
            all(rocm[key].startswith("https://") for key in ("apt_repository", "key_url")) and
            DIGEST.fullmatch(rocm["key_sha256"]) and re.fullmatch(r"[a-z0-9]+", rocm["apt_suite"]) and
            isinstance(rocm["packages"], list) and rocm["packages"] and
            all(re.fullmatch(r"[a-z0-9.+-]+=" + re.escape(rocm["version"]) + r"-[0-9]+", package) for package in rocm["packages"])),
            "ROCm userspace must pin its key checksum and exact package versions")
    release_policy(data)
    return data


def release_policy(data=None):
    """Select the approved launch scope; preview builds retain the full registry."""
    data = policy() if data is None else data
    scope = data.get("release", {key: [row["id"] for row in data[key]] for key in ("targets", "gpu_profiles")})
    require(isinstance(scope, dict) and set(scope) == {"targets", "gpu_profiles"}, "invalid release scope")
    selected = {}
    for key in ("targets", "gpu_profiles"):
        ids = scope[key]
        require(isinstance(ids, list) and ids and all(isinstance(identifier, str) for identifier in ids) and
                len(set(ids)) == len(ids), "duplicate or empty release scope")
        rows = {row["id"]: row for row in data[key]}
        require(set(ids).issubset(rows), "unknown release scope entry")
        selected[key] = [rows[identifier] for identifier in ids]
    require({p["target"] for p in selected["gpu_profiles"]} == {t["id"] for t in selected["targets"]},
            "release profiles must cover exactly the selected archive targets")
    # Aggregation asks for cancellation evidence only from the probe model, so a
    # release Vulkan role without it would drop the check silently. Without an
    # explicit scope this is the full preview registry, whose smaller Vulkan
    # roles (RDNA3, Strix Halo) legitimately skip the 27B probe.
    if "release" in data:
        backends = {t["id"]: t["backend"] for t in data["targets"]}
        require(all(p["target"] in backends for p in selected["gpu_profiles"]), "unknown GPU artifact target")
        require(all(PREFILL_CANCELLATION_MODEL in p["models"] for p in selected["gpu_profiles"] if backends[p["target"]] == "vulkan"),
                "release Vulkan profiles must qualify the prefill-cancellation model")
    return {**data, **selected}


def reference_agreement(cases, expected_cases=None):
    """Validate and summarize measured choices; an accepted tie is never exact."""
    limits = policy()["reference"]["agreement"]
    require(isinstance(cases, list) and len(cases) == (limits["cases"] if expected_cases is None else expected_cases),
            "missing reference agreement cases")
    total, exact = 0, 0
    for case in cases:
        require(isinstance(case, dict) and set(case) == {"tokens", "near_ties"} and
                type(case["tokens"]) is int and 0 < case["tokens"] <= limits["tokens_per_case"] and
                isinstance(case["near_ties"], list) and len(case["near_ties"]) <= limits["max_near_ties_per_case"],
                "invalid reference agreement case")
        for tie in case["near_ties"]:
            require(isinstance(tie, dict) and set(tie) == {"position", "chosen_id", "reference_id", "rank", "logprob_gap"} and
                    all(type(tie[key]) is int for key in ("position", "chosen_id", "reference_id", "rank")) and
                    0 <= tie["position"] < case["tokens"] and tie["chosen_id"] >= 0 and tie["reference_id"] >= 0 and
                    tie["chosen_id"] != tie["reference_id"] and tie["rank"] == 2 and
                    type(tie["logprob_gap"]) in (int, float) and math.isfinite(tie["logprob_gap"]) and
                    0 <= tie["logprob_gap"] <= limits["max_logprob_gap"], "reference choice exceeds near-tie policy")
        total += case["tokens"]
        exact += case["tokens"] - len(case["near_ties"])
    require(total > 0 and exact / total >= limits["min_exact_fraction"], "reference exact-choice agreement is too low")
    return {"cases": cases, "total_tokens": total, "exact_tokens": exact, "near_tie_tokens": total - exact}


def verify_reference_agreement(data):
    require(isinstance(data, dict) and set(data) == {"cases", "total_tokens", "exact_tokens", "near_tie_tokens"} and
            all(type(data[key]) is int for key in ("total_tokens", "exact_tokens", "near_tie_tokens")),
            "missing reference agreement measurements")
    require(data == reference_agreement(data["cases"]), "reference agreement totals differ from measured cases")


def target(identifier, data=None):
    found = [t for t in (data or policy())["targets"] if t["id"] == identifier]
    require(len(found) == 1, f"unsupported release target: {identifier}")
    return found[0]


def archive_name(release_version, identifier):
    return f"zinc-v{version(release_version)}-{target(identifier)['id']}.tar.gz"


def safe_member(name, root):
    require(SAFE_PATH.fullmatch(name) is not None, "unsafe archive member characters")
    parts = PurePosixPath(name).parts
    require(not name.startswith("/") and parts and parts[0] == root, "unexpected archive root")
    require(all(p not in ("..", ".", "") for p in name.rstrip("/").split("/")), "unsafe archive member path")


def inventory(tree):
    tree = Path(tree)
    found = {}
    for path in sorted(tree.rglob("*")):
        require(not path.is_symlink(), "release trees cannot contain symbolic links")
        if path.is_file():
            relative = path.relative_to(tree).as_posix()
            require(SAFE_PATH.fullmatch(relative) is not None, "unsafe release filename")
            found[relative] = sha256(path)
        else:
            require(path.is_dir(), "unsupported release file type")
    return found


def verify_files(tree):
    tree = Path(tree)
    lines = (tree / "FILES.sha256").read_text().splitlines()
    expected = {}
    for line in lines:
        digest, separator, name = line.partition("  ")
        require(separator and DIGEST.fullmatch(digest) and SAFE_PATH.fullmatch(name), "invalid file inventory")
        require(name not in expected and name not in ("FILES.sha256", ".archive-sha256"), "duplicate/self-referencing file inventory")
        require(not name.startswith("/") and ".." not in name.split("/"), "unsafe inventory path")
        expected[name] = digest
    actual = inventory(tree)
    actual.pop("FILES.sha256", None)
    actual.pop(".archive-sha256", None)
    require(expected == actual, "release file inventory mismatch")
    return actual


def check_metadata(tree, release_version, identifier, commit=None):
    t = target(identifier)
    meta = read_json(Path(tree) / "VERSION.json")
    require(meta.get("schema_version") == 1 and meta.get("name") == "zinc", "unsupported package metadata")
    require(meta.get("version") == version(release_version) and meta.get("tag") == "v" + release_version, "package version mismatch")
    require(meta.get("target") == identifier and meta.get("backend") == t["backend"], "package target/backend mismatch")
    require(meta.get("optimize") == "ReleaseFast" and meta.get("cpu") == t["cpu"], "package build mode mismatch")
    require(meta.get("minimum_os") == t["minimum_os"] and meta.get("minimum_glibc") == t["minimum_glibc"], "package compatibility mismatch")
    source_sha(meta.get("commit"))
    if commit is not None:
        require(meta["commit"] == source_sha(commit), "package source commit mismatch")
    expected = {
        "format": "1", "version": meta["version"], "commit": meta["commit"],
        "target": identifier, "backend": t["backend"],
        "minimum_os": t["minimum_os"], "minimum_glibc": t["minimum_glibc"],
        "binary_sha256": sha256(Path(tree) / "bin/zinc"),
    }
    receipt = {}
    for line in (Path(tree) / "INSTALL-METADATA").read_text().splitlines():
        key, sep, value = line.partition("=")
        require(sep and key not in receipt, "invalid installer metadata")
        receipt[key] = value
    require(receipt == expected, "installer metadata mismatch")
    files = verify_files(tree)
    require("bin/zinc-tokenize" in files, "missing packaged tokenizer tool")
    assets = read_json(Path(tree) / "share/zinc/asset-manifest.json")
    require(assets.get("backend") == t["backend"] and assets.get("schema_version") == 1, "asset manifest backend mismatch")
    required = assets.get("files")
    require(isinstance(required, list) and len(required) == len(set(required)), "invalid asset manifest")
    require(all(isinstance(f, str) and f in files for f in required), "missing runtime asset")
    actual_assets = {f for f in files if f.startswith("share/zinc/shaders/")}
    require(set(required) == actual_assets, "runtime asset inventory mismatch")
    require(bool(required) or t["backend"] == "rocm", "empty runtime shader set")
    expected_files = {"bin/zinc", "bin/zinc-tokenize", "VERSION.json", "INSTALL-METADATA", "README.md", "LICENSE", "share/zinc/asset-manifest.json", *required}
    require(set(files) == expected_files, "unexpected packaged file")
    return meta


@contextlib.contextmanager
def bounded_tar(archive):
    # Bound the entire decompressed stream before tarfile parses PAX/long-name
    # metadata, not only the declared sizes of ordinary file members.
    with gzip.open(archive, "rb") as source, tempfile.TemporaryFile() as raw:
        total = 0
        for block in iter(lambda: source.read(1024 * 1024), b""):
            total += len(block)
            require(total <= MAX_UNPACKED_BYTES, "release archive expands beyond its limit")
            raw.write(block)
        raw.seek(0)
        with tarfile.open(fileobj=raw, mode="r:") as bundle:
            yield bundle


def extract_archive(archive, destination, release_version, identifier, commit=None):
    archive = Path(archive)
    require(archive.is_file() and archive.stat().st_size <= MAX_ARCHIVE_BYTES, "release archive missing or too large")
    root = archive_name(release_version, identifier).removesuffix(".tar.gz")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    require(not any(destination.iterdir()), "archive destination must be empty")
    with bounded_tar(archive) as bundle:
        members = []
        total_bytes = 0
        seen = set()
        for member in bundle:
            members.append(member)
            total_bytes += member.size
            require(len(members) <= MAX_MEMBERS, "invalid archive member count")
            require(total_bytes <= MAX_UNPACKED_BYTES, "release archive expands beyond its limit")
            safe_member(member.name, root)
            require(member.name.rstrip("/") not in seen, "duplicate archive member")
            seen.add(member.name.rstrip("/"))
            require(member.isdir() or member.isreg(), "archive links/devices are forbidden")
            require(not member.mode & 0o7000, "special archive permissions are forbidden")
        require(members, "empty release archive")
        # Every member was checked before extracting anything. Do not follow links.
        for member in members:
            path = destination / member.name
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, path.open("xb") as output:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(block)
                path.chmod(0o755 if member.name in (root + "/bin/zinc", root + "/bin/zinc-tokenize") else 0o644)
    tree = destination / root
    check_metadata(tree, release_version, identifier, commit)
    return tree


def probe_binary(tree, release_version, identifier, commit):
    t = target(identifier)
    result = subprocess.run([str(Path(tree).resolve() / "bin/zinc"), "--version"], cwd=Path(tree).parent,
                            capture_output=True, text=True, timeout=30,
                            env={k: v for k, v in os.environ.items() if not k.startswith("ZINC_")})
    require(result.returncode == 0, "packaged binary --version failed")
    lines = result.stdout.splitlines()
    require(lines and lines[0] == "zinc " + release_version, "binary version mismatch")
    fields = {}
    for line in lines[1:]:
        require(": " in line, "invalid binary identity output")
        key, value = line.split(": ", 1)
        require(key not in fields, "duplicate binary identity field")
        fields[key] = value
    require(fields.get("commit") == commit and fields.get("backends") == t["backend"], "binary commit/backend mismatch")
    # Zig 0.17 spells this mode `fast`; the public build flag retains the
    # ReleaseFast alias. Earlier tagged binaries report the long spelling.
    require(fields.get("optimize") in ("fast", "ReleaseFast"), "binary is not ReleaseFast")
    expected_target = "aarch64-macos-none" if t["backend"] == "metal" else "x86_64-linux-gnu"
    require(fields.get("target") == expected_target, "binary CPU/OS target mismatch")
    return fields
