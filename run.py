#!/usr/bin/env python3
"""One-line start for the temray lens designer.

    python3 run.py              # macOS / Linux   (Windows: py run.py)

First run: creates ./.venv, installs requirements.txt (~250 MB of wheels, a few
minutes), then starts the GUI server and opens http://127.0.0.1:8765.  Later
runs skip the install unless requirements.txt changed.

Options (anything else is passed on to gui/server.py, e.g. --port 8800):
    --setup-only   create/update the environment and exit
    --test         run the test suite (python -m pytest -q tests) and exit
    --no-open      do not open a browser tab
    --no-uv        do not use uv even if it is installed (plain venv + pip)

Environment: uses `uv` when available (it also fetches a suitable Python);
otherwise needs Python 3.11-3.13 on PATH.  This file only uses the standard
library and runs under any Python >= 3.8, so it can be started with an older
interpreter: it then looks for a suitable one to build the environment.
"""
import hashlib
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(HERE, ".venv")
REQ = os.path.join(HERE, "requirements.txt")
WIN = os.name == "nt"
VPY = os.path.join(VENV, "Scripts" if WIN else "bin", "python.exe" if WIN else "python")
PY_OK = ((3, 11), (3, 12), (3, 13))          # versions with tested wheels for every requirement


def say(msg):
    print("[run] " + msg, flush=True)


def sh(cmd):
    say("$ " + " ".join(cmd))
    subprocess.check_call(cmd, cwd=HERE)


def py_version(exe):
    try:
        out = subprocess.check_output([exe, "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                                      stderr=subprocess.DEVNULL, text=True)
        return tuple(int(x) for x in out.split())
    except Exception:
        return None


def find_python():
    """A Python 3.11-3.13 interpreter for the venv, or None."""
    if sys.version_info[:2] in PY_OK:
        return sys.executable
    names = ["python3.13", "python3.12", "python3.11", "python3", "python"]
    if WIN and shutil.which("py"):
        for v in ("3.13", "3.12", "3.11"):
            try:
                exe = subprocess.check_output(["py", "-" + v, "-c", "import sys; print(sys.executable)"],
                                              stderr=subprocess.DEVNULL, text=True).strip()
                if exe:
                    return exe
            except Exception:
                pass
    for n in names:
        exe = shutil.which(n)
        if exe and py_version(exe) in PY_OK:
            return exe
    return None


def req_stamp():
    h = hashlib.sha1(open(REQ, "rb").read()).hexdigest()[:12]
    return os.path.join(VENV, ".temray-requirements-" + h)


def setup(use_uv):
    stamp = req_stamp()
    if os.path.exists(VPY) and os.path.exists(stamp):
        return
    uv = shutil.which("uv") if use_uv else None
    if uv:
        if not os.path.exists(VPY):
            sh([uv, "venv", "--python", "3.13", VENV])
        sh([uv, "pip", "install", "--python", VPY, "-r", REQ])
    else:
        if not os.path.exists(VPY):
            base = find_python()
            if base is None:
                say("No suitable Python found (need 3.11, 3.12 or 3.13; this is %d.%d)." % sys.version_info[:2])
                say("Easiest fix: install uv (https://docs.astral.sh/uv/), then run this again;")
                say("uv downloads a matching Python by itself.  Or install Python 3.13 from python.org.")
                sys.exit(1)
            sh([base, "-m", "venv", VENV])
        sh([VPY, "-m", "pip", "install", "--upgrade", "pip"])
        sh([VPY, "-m", "pip", "install", "-r", REQ])
    for f in os.listdir(VENV):                       # one stamp per requirements version
        if f.startswith(".temray-requirements-"):
            os.remove(os.path.join(VENV, f))
    open(stamp, "w").write("installed from requirements.txt\n")
    say("environment ready: " + VENV)


def main():
    args = sys.argv[1:]
    flags = {a for a in args if a in ("--setup-only", "--test", "--no-open", "--no-uv")}
    rest = [a for a in args if a not in flags]
    setup(use_uv="--no-uv" not in flags)
    if "--setup-only" in flags:
        return
    if "--test" in flags:
        sys.exit(subprocess.call([VPY, "-m", "pytest", "-q", "tests"], cwd=HERE))
    cmd = [VPY, os.path.join("gui", "server.py")] + ([] if "--no-open" in flags else ["--open"]) + rest
    say("starting the GUI (first start compiles the tracer, ~10 s) ...")
    sys.exit(subprocess.call(cmd, cwd=HERE))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        say("command failed (exit %s): %s" % (e.returncode, " ".join(map(str, e.cmd))))
        sys.exit(e.returncode or 1)
    except KeyboardInterrupt:
        pass
