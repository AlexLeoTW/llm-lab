"""Archive a finished run into its model or role folder, commit it, and push.

  runs/<run-id>/                      raw run on the Ollama host (git-ignored)
  models/<family>/runs/<run-id>.tar.gz   archive, stored in Git LFS
  models/<family>/runs/SHA256SUMS        one line per archive
  roles/<role>/runs/…                    the same, for a role's runs
  runs/<run-id>.published.json        marker that cleanup trusts once the push is verified
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tarfile

from . import config, privacy
from .paths import MODELS, ROOT, RUNS


class PublishError(RuntimeError):
    pass


LFS_POINTER = "version https://git-lfs.github.com/spec/v1"
NO_LFS = "Git LFS is not set up in this checkout: install git-lfs and run `git lfs install`."


def git(*args: str, check: bool = True) -> str:
    result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if check and result.returncode:
        raise PublishError(f"git {' '.join(args)}: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def locate(run: str) -> Path:
    for candidate in (RUNS / run, Path(run)):
        if (candidate / "run.json").is_file():
            return candidate.resolve()
    raise PublishError(f"no run named {run!r} under {RUNS.relative_to(ROOT)}/")


def home(name: str) -> Path | None:
    """The folder that owns the runs of a model family or role."""
    for folder, toml in ((MODELS / name, "model.toml"), (MODELS.parent / "roles" / name, "role.toml")):
        if (folder / toml).is_file():
            return folder
    return None


def marker_path(run_dir: Path) -> Path:
    return run_dir.with_name(f"{run_dir.name}.published.json")


def archive_bytes(run_dir: Path) -> bytes:
    """A reproducible tar.gz: sorted members, fixed owners, no gzip timestamp."""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        paths = [run_dir, *sorted(run_dir.rglob("*"))]
        for path in paths:
            if path.suffix == ".tmp":
                continue
            info = tar.gettarinfo(str(path), arcname=str(path.relative_to(run_dir.parent)))
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if path.is_file():
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
            else:
                tar.addfile(info)
    return buffer.getvalue()


@dataclass
class Plan:
    run_dir: Path
    run_id: str
    family: str
    status: str
    archive: Path
    digest: str
    data: bytes
    branch: str
    warnings: list[str]

    def actions(self, push: bool) -> list[str]:
        rel = self.archive.relative_to(ROOT)
        steps = [f"write {rel} ({len(self.data) / 1024:.0f} KiB, sha256 {self.digest[:16]}…)",
                 f"update {rel.parent}/SHA256SUMS",
                 f"git commit -- {rel} {rel.parent}/SHA256SUMS",]
        if push:
            steps.append(f"git push origin {self.branch}")
        return steps

    def as_dict(self, push: bool) -> dict:
        return {"run_id": self.run_id, "family": self.family, "status": self.status,
                "archive": str(self.archive.relative_to(ROOT)), "sha256": self.digest,
                "branch": self.branch, "warnings": self.warnings, "actions": self.actions(push)}


def plan(run: str) -> Plan:
    run_dir = locate(run)
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    family = info.get("family") or info.get("profile")
    folder = home(family)
    if folder is None:
        raise PublishError(f"run {run_dir.name} belongs to unknown family or role {family!r}")
    status = info.get("status")
    if status == "running" and "finished_at" not in info:
        raise PublishError(f"run {run_dir.name} is still running (or was killed without writing a status)")
    warnings = []
    if status != "complete":
        warnings.append(f"run status is {status!r}; the report will show its gaps")
    private = config.private_strings()
    if leaks := privacy.problems(run_dir, private):
        raise PublishError(f"run {run_dir.name} is not safe to publish:\n  " + "\n  ".join(leaks))
    if not private:
        warnings.append("lab.local.toml lists no private strings, so only network addresses were checked")
    data = archive_bytes(run_dir)
    digest = sha256(data).hexdigest()
    archive = folder / "runs" / f"{run_dir.name}.tar.gz"
    if archive.exists() and sha256(archive.read_bytes()).hexdigest() != digest:
        raise PublishError(f"{archive.relative_to(ROOT)} already exists with different contents")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":
        raise PublishError("detached HEAD; check out a branch before publishing")
    if "git-lfs" not in git("config", "--get", "filter.lfs.clean", check=False):
        raise PublishError(NO_LFS)
    return Plan(run_dir, run_dir.name, family, status, archive, digest, data, branch, warnings)


def update_sums(sums: Path, name: str, digest: str) -> None:
    lines = {}
    if sums.exists():
        for line in sums.read_text().splitlines():
            if line.strip():
                value, _, file = line.partition("  ")
                lines[file] = value
    lines[name] = digest
    sums.write_text("".join(f"{lines[f]}  {f}\n" for f in sorted(lines)))


def execute(p: Plan, push: bool = True, log=print) -> dict:
    p.archive.parent.mkdir(parents=True, exist_ok=True)
    p.archive.write_bytes(p.data)
    sums = p.archive.parent / "SHA256SUMS"
    update_sums(sums, p.archive.name, p.digest)
    rel, rel_sums = str(p.archive.relative_to(ROOT)), str(sums.relative_to(ROOT))
    if git("check-attr", "filter", "--", rel).split(": ")[-1] != "lfs":
        raise PublishError(f"{rel} is not routed to Git LFS; check .gitattributes")
    git("add", "--", rel, rel_sums)
    blob = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-p", f":{rel}"], capture_output=True).stdout
    if not blob.startswith(LFS_POINTER.encode()):
        git("reset", "-q", "--", rel, rel_sums)
        raise PublishError(f"{rel} was staged as a plain Git object, not an LFS pointer. {NO_LFS}")
    staged = subprocess.run(["git", "-C", str(ROOT), "diff", "--cached", "--quiet", "--", rel, rel_sums])
    if staged.returncode == 0:
        log("Archive already committed.")
    else:
        git("commit", "-m", f"chore(runs): add {p.run_id}", "--", rel, rel_sums)
    commit = git("rev-parse", "HEAD")
    pushed = False
    if push:
        log(f"Pushing {p.branch} to origin…")
        git("push", "origin", p.branch)
        pushed = bool(git("branch", "-r", "--contains", commit))
        if not pushed:
            raise PublishError("push finished but no remote branch contains the commit")
    marker = {"run_id": p.run_id, "archive": rel, "sha256": p.digest, "commit": commit,
              "branch": p.branch, "pushed": pushed}
    marker_path(p.run_dir).write_text(json.dumps(marker, indent=2) + "\n")
    return marker


def verified_published(run_dir: Path) -> tuple[bool, str]:
    """True when the run's archive is committed, matches its checksum, and is on a remote branch."""
    path = marker_path(run_dir)
    if not path.is_file():
        return False, "not published"
    marker = json.loads(path.read_text())
    if not marker.get("pushed"):
        return False, "published without push"
    archive = ROOT / marker["archive"]
    folder = home(json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("family") or "")
    if not archive.is_file() and folder:  # the folder moved after the run was published
        archive = folder / "runs" / archive.name
    if not archive.is_file() or sha256(archive.read_bytes()).hexdigest() != marker["sha256"]:
        return False, "archive missing or changed in this checkout"
    if git("branch", "-r", "--contains", marker["commit"], check=False):
        return True, f"pushed in {marker['commit'][:12]}"
    # A rebase or squash merge replaces the commit but keeps the archive: find it by content.
    pointer = f"oid sha256:{marker['sha256']}"
    refs = git("for-each-ref", "--format=%(refname:short) %(symref)", "refs/remotes", check=False).splitlines()
    for ref in (line.split()[0] for line in refs if len(line.split()) == 1):  # skip origin/HEAD
        if pointer in git("cat-file", "-p", f"{ref}:{archive.relative_to(ROOT)}", check=False):
            return True, f"archive on {ref}"
    return False, "archive not on any remote branch (try git fetch --prune)"
