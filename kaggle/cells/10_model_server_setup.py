# =====================================================================
# MC AI PLE | CELL S1: MODEL SERVER SETUP (llama.cpp + Gemma 4 26B A4B)
# Settings: Accelerator = GPU T4 x2, Internet = on. No secrets needed.
# Run S1 at the start of every GPU session, then S2.
#
# What it does:
#   1. reports the GPUs, CUDA toolkit, RAM and disk
#   2. builds llama-server at llama.cpp commit 1d88cb05 (tag b11749, the
#      build the HLE notebook used) for compute capability 7.5, or reuses
#      one already built this session or attached as a Kaggle dataset
#   3. downloads Gemma 4 26B A4B (Q4_K_M GGUF, pinned Hugging Face commit
#      and SHA-256) and its vision projector (mmproj-F16) into /tmp
# The build takes 10-30 minutes the first time. To skip it later: Save
# Version, then make a PRIVATE dataset from this notebook's output folder
# /kaggle/working/ple_server/llama-b11749 and attach it (Add Input).
#
# PRE-REGISTERED PREDICTIONS:
#   S1  two GPUs with >= 14.5 GiB each
#   S2  llama-server at commit 1d88cb05 built or reused, both CUDA devices listed
#   S3  the Gemma file's SHA-256 equals the pin
#   S4  the mmproj file downloads and its SHA-256 equals the pin (pinned Dec 11
#       from the first download at revision c099eb48)
# Possible, not a failure: the saved HLE build may not run on this image
# (CUDA 13.0 now, 12.8 then); S1 then rebuilds.
# =====================================================================
import os, sys, re, json, time, glob, shutil, hashlib, subprocess, platform

PLE_DIR = "/kaggle/working/ple_server"
LLAMA_TAG = "b11749"
LLAMA_COMMIT = "1d88cb05f1a257f90741538ca3aca6c1b015c6d3"
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_HOME = os.path.join(PLE_DIR, "llama-" + LLAMA_TAG)
SERVER_BIN = os.path.join(LLAMA_HOME, "llama-server")
MODEL = dict(key="gemma-4-26B-A4B", repo="unsloth/gemma-4-26B-A4B-it-GGUF",
             rev="c099eb48e663fd284577b04978a94ffccb261841", file="gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
             size=16947541728, sha256="f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f")
MMPROJ = dict(repo=MODEL["repo"], rev=MODEL["rev"], file="mmproj-F16.gguf", sha256="418a6d8723067cd712235facbbc5cba6c8fbbd413fc1292d2aace5a027d5a42f")
os.makedirs(PLE_DIR, exist_ok=True)
S1_LOG = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "checks": {}}


def run(cmd, timeout=600, env=None, cwd=None):
    """Runs a command; returns (exit code, stdout + stderr). Never raises."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -1, "%s: %s" % (type(e).__name__, e)


def check(name, ok, detail=""):
    S1_LOG["checks"][name] = bool(ok)
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  (" + detail + ")") if detail else ""))
    return ok


def cuda_root():
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    return os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))


def lib_env(folder=LLAMA_HOME):
    """LD_LIBRARY_PATH with the server folder and the CUDA runtime libraries (never the stubs)."""
    root = cuda_root()
    dirs = [folder, os.path.join(root, "lib64"), os.path.join(root, "targets", "x86_64-linux", "lib")]
    return dict(os.environ, LD_LIBRARY_PATH=":".join(dirs + [os.environ.get("LD_LIBRARY_PATH", "")]))


def libcuda():
    """The CUDA driver library for the linker, or None."""
    root = cuda_root()
    dirs = [os.path.join(root, "lib64", "stubs"), os.path.join(root, "targets", "x86_64-linux", "lib", "stubs")]
    dirs += [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    dirs += ["/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"]
    for d in dirs:
        for name in ("libcuda.so", "libcuda.so.1"):
            if os.path.isfile(os.path.join(d, name)):
                return os.path.join(d, name)
    rc, out = run(["ldconfig", "-p"])
    m = re.findall(r"libcuda\.so(?:\.1)? \([^)]*\) => (\S+)", out) if rc == 0 else []
    return m[0] if m else None


def gpus():
    """[(index, name, total MiB, used MiB, driver, compute capability)] from nvidia-smi."""
    q = "index,name,memory.total,memory.used,driver_version,compute_cap"
    rc, out = run(["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits"])
    found = []
    for line in out.strip().splitlines() if rc == 0 else []:
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 6 and f[0].isdigit():
            found.append((int(f[0]), f[1], int(float(f[2])), int(float(f[3])), f[4], f[5]))
    return found


def environment():
    g = gpus()
    print("ENVIRONMENT")
    for x in g:
        print("  GPU %d: %s, %d MiB, driver %s, compute capability %s" % (x[0], x[1], x[2], x[4], x[5]))
    if not g:
        print("  no NVIDIA GPU visible: set Accelerator = GPU T4 x2 and restart the session")
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
    rc, out = run([nvcc, "--version"]) if nvcc else (1, "")
    cuda = re.findall(r"release ([0-9.]+)", out)
    disk = {d: round(shutil.disk_usage(d).free / 2 ** 30, 1) for d in ("/kaggle/working", "/tmp") if os.path.isdir(d)}
    with open("/proc/meminfo") as fh:
        ram = round(int(fh.readline().split()[1]) / 2 ** 20, 1)
    print("  CUDA toolkit %s | Python %s | %d CPUs | %.1f GiB RAM | free disk GiB %s" % (
        cuda[0] if cuda else "?", platform.python_version(), os.cpu_count() or 0, ram, disk))
    env = dict(gpus=[list(x) for x in g], cuda=cuda[0] if cuda else None, nvcc=nvcc, ram_gib=ram, disk_free_gib=disk)
    S1_LOG["environment"] = env
    return env


def server_version(binary=SERVER_BIN):
    """The --version text if the binary runs and is the pinned commit, else None."""
    if not os.path.exists(binary):
        return None
    rc, out = run([binary, "--version"], timeout=60, env=lib_env(os.path.dirname(binary)))
    return out.strip() if rc == 0 and ("commit " + LLAMA_COMMIT[:7]) in out else None


def from_input():
    """Copies a saved build from an attached Kaggle dataset if it runs and is the pinned commit."""
    found = []
    for depth in range(1, 6):
        found += glob.glob("/kaggle/input/" + "*/" * depth + "llama-server")
    for cand in sorted(found):
        folder = os.path.dirname(cand)
        os.makedirs(LLAMA_HOME, exist_ok=True)
        for name in os.listdir(folder):
            if name.startswith("llama-server") or ".so" in name:
                shutil.copy2(os.path.join(folder, name), os.path.join(LLAMA_HOME, name))
                os.chmod(os.path.join(LLAMA_HOME, name), 0o755)
        if server_version():
            print("  llama-server copied from %s" % folder)
            return True
        print("  %s does not run on this image; ignored" % folder)
    return False


def build(env):
    """Builds llama-server at the pinned commit for this GPU, unless a working one is already here."""
    if server_version():
        print("  llama-server at commit %s already here: reused" % LLAMA_COMMIT[:7])
        return True
    if from_input():
        return True
    ccs = sorted({x[5].replace(".", "") for x in env["gpus"] if x[5]})
    if not ccs or not env["nvcc"]:
        print("  cannot build: need a GPU with a known compute capability and nvcc")
        return False
    src = "/tmp/llama.cpp-" + LLAMA_TAG
    if not os.path.isdir(os.path.join(src, ".git")):
        shutil.rmtree(src, ignore_errors=True)
        rc, out = run(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG, LLAMA_REPO, src], timeout=900)
        if rc != 0:
            print(out[-2000:])
            return False
    rc, head = run(["git", "-C", src, "rev-parse", "HEAD"])
    if head.strip() != LLAMA_COMMIT:
        print("  tag %s resolves to %s, not the pinned %s: refusing to build" % (LLAMA_TAG, head.strip(), LLAMA_COMMIT))
        return False
    cmake = shutil.which("cmake")
    if not cmake:
        run([sys.executable, "-m", "pip", "install", "-q", "cmake"], timeout=600)
        cmake = shutil.which("cmake")
    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
    bdir = os.path.join(src, "build")
    benv = dict(os.environ, PATH=os.path.dirname(env["nvcc"]) + ":" + os.environ.get("PATH", ""), CUDACXX=env["nvcc"])
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(ccs),
             "-DCMAKE_CUDA_COMPILER=" + env["nvcc"], "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"]
    # Kaggle's toolkit has no libcuda.so for the linker: pass the driver library, else build without CUDA VMM.
    lib = libcuda()
    tries = ([["-DCUDA_cuda_driver_LIBRARY=" + lib]] if lib else []) + [["-DGGML_CUDA_NO_VMM=ON"]]
    t0, out = time.time(), ""
    for extra in tries:
        shutil.rmtree(bdir, ignore_errors=True)
        rc, out = run([cmake, "-S", src, "-B", bdir] + gen + flags + extra, timeout=1200, env=benv)
        print("  configure with %s: %s" % (extra[0], "ok" if rc == 0 else "failed"))
        if rc == 0:
            S1_LOG["cuda_driver"] = extra[0]
            break
    print("  building llama-server %s for compute capability %s with %d CPUs (expect 10-30 min) ..."
          % (LLAMA_TAG, "/".join(ccs), os.cpu_count() or 1), flush=True)
    if rc == 0:
        rc, out2 = run([cmake, "--build", bdir, "--target", "llama-server", "-j", str(os.cpu_count() or 2)],
                       timeout=7200, env=benv)
        out += out2
    with open(os.path.join(PLE_DIR, "build.log"), "w") as fh:
        fh.write(out)
    if rc != 0:
        print("  BUILD FAILED; last lines of build.log:")
        print("\n".join(out.splitlines()[-40:]))
        return False
    os.makedirs(LLAMA_HOME, exist_ok=True)
    for name in os.listdir(os.path.join(bdir, "bin")):
        if name.startswith("llama-server") or ".so" in name:
            shutil.copy2(os.path.join(bdir, "bin", name), os.path.join(LLAMA_HOME, name))
    S1_LOG["build_minutes"] = round((time.time() - t0) / 60, 1)
    print("  built in %.1f min -> %s" % (S1_LOG["build_minutes"], LLAMA_HOME))
    return server_version() is not None


def devices():
    rc, out = run([SERVER_BIN, "--list-devices"], timeout=120, env=lib_env())
    return [l.strip() for l in out.splitlines() if re.search(r"CUDA\d", l)]


def sha256_of(path, chunk=16 * 2 ** 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def fetch(spec, root="/tmp/ple_models"):
    """Downloads a pinned file (revision first, then main if the file is not at that revision);
    returns (path, sha256, revision used) or (None, None, None)."""
    from huggingface_hub import hf_hub_download
    os.makedirs(root, exist_ok=True)
    for rev in (spec["rev"], "main"):
        t0 = time.time()
        try:
            path = hf_hub_download(repo_id=spec["repo"], filename=spec["file"], revision=rev, local_dir=root)
        except Exception as e:
            print("  %s at %s: %s" % (spec["file"], rev[:8], type(e).__name__))
            continue
        marker, stamp = path + ".sha256", "%d:%d" % (os.path.getsize(path), int(os.path.getmtime(path)))
        saved = open(marker).read().split() if os.path.exists(marker) else []
        got = saved[1] if len(saved) == 2 and saved[0] == stamp else sha256_of(path)  # re-hash if the file changed
        open(marker, "w").write(stamp + " " + got)
        print("  %s: %.2f GiB at revision %s, %.0f s, sha256 %s" % (
            spec["file"], os.path.getsize(path) / 2 ** 30, rev[:8], time.time() - t0, got))
        if spec.get("sha256") and got != spec["sha256"]:
            print("  SHA-256 differs from the pin: file deleted")
            os.remove(path)
            os.remove(marker)
            return None, None, None
        return path, got, rev
    return None, None, None


print("=" * 70)
print("MC AI PLE | CELL S1: MODEL SERVER SETUP")
print("=" * 70)
ENV = environment()
big = [x for x in ENV["gpus"] if x[2] >= 14.5 * 1024]
check("S1 two GPUs with >= 14.5 GiB", len(big) >= 2, "%d found" % len(big))
built = build(ENV)
S1_LOG["server_version"] = server_version() if built else None
devs = devices() if built else []
check("S2 llama-server %s built or reused, both CUDA devices listed" % LLAMA_COMMIT[:7], built and len(devs) >= 2,
      "; ".join(devs)[:160] or "no CUDA devices listed")
MODEL_PATH, sha, rev = fetch(MODEL)
check("S3 Gemma file SHA-256 equals the pin", MODEL_PATH is not None and sha == MODEL["sha256"])
MMPROJ_PATH, msha, mrev = fetch(MMPROJ)
S1_LOG.update(model_path=MODEL_PATH, mmproj_path=MMPROJ_PATH, mmproj_sha256=msha, mmproj_revision=mrev)
check("S4 mmproj SHA-256 equals the pin", MMPROJ_PATH is not None and msha == MMPROJ["sha256"], (msha or "")[:16])
with open(os.path.join(PLE_DIR, "s1_setup.json"), "w") as fh:
    json.dump(S1_LOG, fh, indent=1)
print("S1 done: %d of %d passed. Next: cell S2 (start the server and test it)." % (
    sum(S1_LOG["checks"].values()), len(S1_LOG["checks"])))
print("LAST LINE OF S1")
