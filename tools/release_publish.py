#!/usr/bin/env python3
"""Review and promote an attested candidate. Never build or replace release bytes."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from release import aggregate, verify_candidate
from release_lib import ROOT, environment_main_only, environment_requires_reviewers, policy, read_json, release_policy, require, sha256, source_sha, write_json, frozen_checkout, git_revision, git_inspection, verify_release_sources

REPOSITORY = "zolotukhin/zinc"
WORKFLOW = ".github/workflows/release-candidate.yml"
PUBLIC_FILES = {"release-manifest.json", "validation.json", "release-policy.json", "SHA256SUMS.txt", "install.sh", "release-notes.md", "provenance.jsonl"}
# Qualification roles and managed-catalog profiles use different names. An
# expanded stable launch must explicitly review this mapping with the catalog.
STARTER_CATALOG_PROFILES = {
    "vulkan-rdna4": "amd-rdna4-32gb",
    "vulkan-intel-xe2": "intel-arc",
}


def gh(args, body=None, optional=False):
    result = subprocess.run(["gh", *args], input=None if body is None else json.dumps(body), capture_output=True, text=True, timeout=300)
    if optional and result.returncode and "HTTP 404" in result.stderr:
        return None
    require(result.returncode == 0, "GitHub request failed: " + args[0])
    return result.stdout


def api(path, body=None, optional=False):
    args = ["api", "repos/" + REPOSITORY + "/" + path]
    if body is not None:
        args += ["--method", "POST", "--input", "-"]
    text = gh(args, body, optional)
    return None if text is None else json.loads(text)


def validate_run(run, run_id):
    require(str(run.get("id")) == str(run_id) and run.get("path") == WORKFLOW, "wrong candidate workflow/run")
    require(run.get("event") == "workflow_dispatch" and run.get("head_branch") == "main", "publish only manually frozen main candidates")
    require(run.get("head_repository", {}).get("full_name") == REPOSITORY, "fork candidate is forbidden")
    require(run.get("status") == "completed" and run.get("conclusion") == "success", "candidate workflow has not passed")
    return source_sha(run.get("head_sha"))


def validate_environment(environment, branch_response):
    require(environment_requires_reviewers(environment),
            "configure required reviewers on the release environment before publishing; an unprotected/missing environment cannot approve a release")
    require(branch_response is not None,
            "could not read release environment branch policies; inspect environment access and configuration before publishing")
    # Only one rule can be valid, so an exact count also rejects truncated
    # first pages. Recheck live metadata after approval, before any writes.
    require(isinstance(branch_response, dict) and type(branch_response.get("total_count")) is int and
            branch_response["total_count"] == 1 and environment_main_only(environment, branch_response.get("branch_policies")),
            "restrict the release environment to only the main branch before publishing")


def catalog_field(entry, name, pattern):
    values = re.findall(r"^\s*\." + re.escape(name) + r"\s*=\s*(" + pattern + r")\s*,", entry, re.M)
    require(len(values) == 1, "shipped catalog field is missing, duplicate or unsupported: " + name)
    return values[0]


def catalog_tested_profiles(entry, catalog):
    values = re.findall(r"^\s*\.tested_profiles\s*=\s*&\.\{([\s\S]*?)\}\s*,", entry, re.M)
    require(len(values) == 1, "starter tested profiles must be one explicit catalog list")
    text = re.sub(r"//[^\n]*", "", values[0]).strip()
    items = text.split(",") if text else []
    if items and not items[-1].strip():
        items.pop()
    aliases = dict(re.findall(r'^pub const ([a-z_][a-z_0-9]*)\s*=\s*"([a-z][a-z0-9-]*)";', catalog, re.M))
    profiles = []
    for item in items:
        item = item.strip()
        literal = re.fullmatch(r'"([a-z][a-z0-9-]*)"', item)
        require(literal is not None or item in aliases, "starter catalog profile must be an explicit string or string constant")
        profiles.append(literal.group(1) if literal else aliases[item])
    require(len(profiles) == len(set(profiles)), "starter catalog profiles are duplicated")
    return set(profiles)


def validate_catalog(catalog, release_version):
    for model in policy()["models"]:
        entry = re.search(r'\.id = "' + re.escape(model["id"]) + r'",([\s\S]*?)(?=\n    \},)', catalog)
        require(entry is not None, "release model is missing from the shipped catalog")
        text = entry.group(1)
        require('/resolve/' + model["revision"] + '/' + model["file"] + '?download=true' in text
                and '.sha256 = "' + model["sha256"] + '"' in text, "shipped model pin differs from release policy")
        require(int(catalog_field(text, "size_bytes", r"[0-9][0-9_]*").replace("_", "")) == model["size_bytes"],
                "shipped model size differs from release policy")
        context = int(catalog_field(text, "default_context_length", r"[0-9][0-9_]*").replace("_", ""))
        require(0 < context <= model["context"], "shipped model default context exceeds its qualification or is invalid")
        if model["id"] == "qwen3-0.6b-q8-0" and "-" not in release_version.split("+")[0]:
            require(catalog_field(text, "status", r"\.[a-z_]+") == ".supported",
                    "stable release requires the starter model to be qualified and promoted in the catalog; first run a nightly/RC, review the evidence, then build a new final-version candidate")
            require(catalog_field(text, "tested_backend", r"\.[a-z_]+") == ".vulkan" and
                    catalog_field(text, "recommended_for_chat", r"true|false") == "false" and
                    catalog_field(text, "thinking_stable", r"true|false") == "false",
                    "starter qualification is Vulkan inference only; chat/thinking require separate reviewed evidence")
            # The starter runs on Vulkan only. A launch without a Vulkan profile
            # (0.3.0 shipped ROCm alone) re-qualifies no starter profile, so
            # its catalog entry keeps the evidence of the release that did.
            profiles = [p["id"] for p in release_policy(policy())["gpu_profiles"] if model["id"] in p["models"]]
            if not profiles:
                continue
            require(all(p in STARTER_CATALOG_PROFILES for p in profiles),
                    "stable starter qualification needs an explicit catalog mapping for every selected profile")
            required = {STARTER_CATALOG_PROFILES[p] for p in profiles}
            require(required.issubset(catalog_tested_profiles(text, catalog)),
                    "stable starter catalog coverage is missing selected release profiles: " + ", ".join(sorted(required)))


def verify_remote_assets(directory, tag):
    directory = Path(directory)
    files = {p.name for p in directory.iterdir()}
    with tempfile.TemporaryDirectory(prefix="zinc-upload-audit-") as temporary:
        gh(["release", "download", tag, "--repo", REPOSITORY, "--dir", temporary])
        require({p.name for p in Path(temporary).iterdir()} == files, "uploaded asset inventory mismatch")
        require(all(sha256(Path(temporary) / name) == sha256(directory / name) for name in files), "uploaded bytes differ; release is not modified")


def verify_publication_sources(data, workflow_sha, refresh=False):
    if refresh:
        git_inspection(["fetch", "--no-tags", "origin", "+refs/heads/main:refs/remotes/origin/main"],
                       "release main refresh failed", ROOT, timeout=60)
    publisher = frozen_checkout(ROOT)
    verify_release_sources(data["commit"], workflow_sha, ROOT)
    verify_release_sources(workflow_sha, publisher, ROOT)
    # Approval can wait while main advances. A changed qualification contract
    # requires a new candidate even when the older bytes remain attested.
    verify_release_sources(publisher, git_revision("origin/main", ROOT), ROOT)


def verify_bundle(directory, run_id, run):
    directory = Path(directory)
    workflow_sha = validate_run(run, run_id)
    data = verify_candidate(directory)
    require(data.get("candidate_run") == str(run_id) and data.get("workflow_sha") == workflow_sha, "candidate belongs to a different workflow invocation")
    verify_publication_sources(data, workflow_sha)
    expected = PUBLIC_FILES | {a["filename"] for a in data["artifacts"]}
    require({p.name for p in directory.iterdir()} == expected and all(p.is_file() and not p.is_symlink() for p in directory.iterdir()), "unexpected candidate assets")
    require(sha256(directory / "release-policy.json") == data["policy_sha256"], "published policy differs from validated policy")
    lines = (directory / "SHA256SUMS.txt").read_text().splitlines()
    require(lines == [a["sha256"] + "  " + a["filename"] for a in data["artifacts"]], "candidate checksums differ from manifest")
    validation = read_json(directory / "validation.json")
    with tempfile.TemporaryDirectory(prefix="zinc-gate-") as temporary:
        reports = Path(temporary) / "reports"
        reports.mkdir()
        for index, report in enumerate(validation.get("profiles", [])):
            write_json(reports / f"{index}.json", report)
        # Aggregate into a separate directory, preserving original release bytes.
        gate = Path(temporary) / "candidate"
        gate.mkdir()
        for name in ["release-manifest.json", *[a["filename"] for a in data["artifacts"]]]:
            shutil.copyfile(directory / name, gate / name)
        aggregate(SimpleNamespace(directory=str(gate), results=str(reports), version=data["version"], commit=data["commit"]))
        require(read_json(gate / "validation.json") == validation, "validation report differs from recomputed gates")
    for name in sorted(expected - {"provenance.jsonl"}):
        gh(["attestation", "verify", str(directory / name), "--bundle", str(directory / "provenance.jsonl"),
            "--repo", REPOSITORY, "--signer-workflow", REPOSITORY + "/" + WORKFLOW,
            "--source-digest", workflow_sha, "--source-ref", "refs/heads/main", "--deny-self-hosted-runners"])
    for commit in (data["commit"], workflow_sha):
        subprocess.run(["git", "merge-base", "--is-ancestor", commit, "origin/main"], cwd=ROOT, check=True, capture_output=True)
    return data


def publish(directory, data, run_id):
    directory = Path(directory)
    tag = "v" + data["version"]
    marker = f"<!-- zinc-candidate-run: {run_id}; manifest: {sha256(directory / 'release-manifest.json')} -->"
    ref = api("git/ref/tags/" + tag, optional=True)
    existing = api("releases/tags/" + tag, optional=True)
    if existing:
        require(marker in existing.get("body", ""), "refusing to mutate an existing/published release")
        require(ref and ref.get("object", {}).get("type") == "commit" and ref["object"]["sha"] == data["commit"], "existing tag/source mismatch")
        if existing.get("draft") is False:
            verify_remote_assets(directory, tag)
            print("This candidate is already published; all existing bytes match")
            return
    if ref:
        require(ref.get("object", {}).get("type") == "commit" and ref["object"]["sha"] == data["commit"] and existing,
                "tag already exists without this exact candidate draft; inspect it manually")
    else:
        api("git/refs", {"ref": "refs/tags/" + tag, "sha": data["commit"]})
    if not existing:
        existing = api("releases", {"tag_name": tag, "name": "ZINC " + tag,
                                    "body": (directory / "release-notes.md").read_text() + "\n" + marker,
                                    "draft": True, "prerelease": "-" in data["version"].split("+")[0]})
    files = sorted(p.name for p in directory.iterdir())
    present = {asset["name"] for asset in existing.get("assets", [])}
    require(present.issubset(files), "draft contains unexpected assets")
    # Resume only this candidate's draft; no --clobber and no overwrite endpoint.
    for name in files:
        if name not in present:
            gh(["release", "upload", tag, str(directory / name), "--repo", REPOSITORY])
    verify_remote_assets(directory, tag)
    # gh uses PATCH here and keeps the existing asset bytes.
    gh(["release", "edit", tag, "--repo", REPOSITORY, "--draft=false"])
    print("Published https://github.com/" + REPOSITORY + "/releases/tag/" + tag)


def download_public(directory, data):
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    for name in sorted(PUBLIC_FILES | {a["filename"] for a in data["artifacts"]}):
        url = "https://github.com/" + REPOSITORY + "/releases/download/v" + data["version"] + "/" + name
        with urllib.request.urlopen(url, timeout=180) as response, (destination / name).open("xb") as stream:
            size = 0
            while block := response.read(1024 * 1024):
                size += len(block)
                require(size <= 128 * 1024 * 1024, "published asset exceeds its size limit")
                stream.write(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--public-download")
    args = parser.parse_args()
    require(re.fullmatch(r"[1-9][0-9]*", args.run), "invalid candidate run ID")
    require(os.environ.get("GITHUB_REF") == "refs/heads/main" and os.environ.get("GITHUB_REPOSITORY") == REPOSITORY,
            "publisher must run from the project's main workflow")
    run = api("actions/runs/" + args.run)
    validate_run(run, args.run)
    environment = api("environments/release", optional=True)
    branches = api("environments/release/deployment-branch-policies", optional=True) if environment else None
    validate_environment(environment, branches)
    directory = Path(args.directory)
    if not directory.exists():
        gh(["run", "download", args.run, "--repo", REPOSITORY, "--name", "release-candidate", "--dir", str(directory)])
    data = verify_bundle(directory, args.run, run)
    catalog = subprocess.check_output(["git", "show", data["commit"] + ":src/model/catalog.zig"], cwd=ROOT, text=True)
    validate_catalog(catalog, data["version"])
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
            stream.write("version=" + data["version"] + "\ncommit=" + data["commit"] + "\n")
            stream.write("matrix=" + json.dumps({"include": release_policy(policy())["targets"]}, separators=(",", ":")) + "\n")
    summary = f"Candidate [{args.run}](https://github.com/{REPOSITORY}/actions/runs/{args.run}): **v{data['version']}**, source `{data['commit']}`. All {len(data['required_profiles'])} GPU profiles passed.\n\n"
    summary += "\n".join("- `" + a["filename"] + "` — `" + a["sha256"] + "`" for a in data["artifacts"]) + "\n"
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
            stream.write(summary)
    if args.publish:
        # Refresh main after attestation/download work and immediately before
        # the first tag or release mutation. A read failure fails closed too.
        verify_publication_sources(data, data["workflow_sha"], refresh=True)
        publish(directory, data, args.run)
    if args.public_download:
        download_public(args.public_download, data)
        for file in directory.iterdir():
            require(sha256(Path(args.public_download) / file.name) == sha256(file), "public download differs from candidate")
        print("Every public download matches the tested candidate bytes")
    print("Candidate provenance, source, archive checksums and hardware evidence verified")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        sys.exit("release publication: " + str(error))
