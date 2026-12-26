"""Facts about the machine a run was recorded on, shared by the evidence scripts."""
import json
import platform
import subprocess
from pathlib import Path

LM_STUDIO_VERSION_FILE = Path.home() / ".lmstudio" / ".internal" / "historical-version-info.json"
LMS = Path.home() / ".lmstudio" / "bin" / "lms"


def _run(cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip() or "not recorded"
    except (OSError, subprocess.SubprocessError):
        return "not recorded"


def hardware() -> dict:
    """OS, CPU, RAM, GPU and LM Studio's engines and loaded model ("not recorded" when a probe fails)."""
    def cim(cls, prop):
        return _run(["powershell", "-NoProfile", "-Command",
                     f"(Get-CimInstance {cls} | ForEach-Object {{ $_.{prop} }}) -join '; '"])
    ram = cim("Win32_ComputerSystem", "TotalPhysicalMemory")
    return {"os": platform.platform(), "cpu": cim("Win32_Processor", "Name"),
            "ram_gb": round(int(ram) / 2**30, 1) if ram.isdigit() else "not recorded",
            "gpu": _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
            "lm_studio_engines": _run([str(LMS), "runtime", "ls"]),
            "loaded_model": _run([str(LMS), "ps"])}


def lm_studio_version() -> str:
    """LM Studio's own record of its last app version; not read from the running server."""
    try:
        info = json.loads(LM_STUDIO_VERSION_FILE.read_text(encoding="utf-8"))
        target = next(t for t in info["targetHistories"] if t["target"] == "lmstudio")
        return (f"{target['lastRecordedAppVersion']} build {target['lastRecordedAppBuildVersion']} "
                f"(last recorded app version in {LM_STUDIO_VERSION_FILE.name}, not read from the server)")
    except (OSError, ValueError, KeyError, StopIteration):
        return "not recorded"


def code_state(folder) -> dict:
    """The git commit the code ran from, and whether tracked files differed from it ("not recorded" without git)."""
    def git(*args):
        try:
            done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None
    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    return {"code_commit": commit or "not recorded",
            "uncommitted_changes": "not recorded" if status is None else bool(status)}
