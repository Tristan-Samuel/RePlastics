#!/usr/bin/env python3
"""Start or stop the Runpod pod used by runpod_train.sh.

The global volume is mounted at /workspace and keeps the photo zip.
Direct SSH (a public 22/tcp mapping) is required because the proxy
SSH endpoint cannot rsync. The API key is read and never printed.
"""

from pathlib import Path
import argparse
import json
import os
import shlex
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.runpod.io"
ROOT = Path(__file__).resolve().parent
ENV_PATH = ROOT / ".runpod_env.sh"
SSH_CONFIG_PATH = ROOT / ".runpod_ssh_config"
MIN_VRAM_GB = 16
ACTIVE = ("PROVISIONING", "STARTING", "RUNNING", "EXITED", "ERROR")


def log(message):
    print(message, flush=True)


def api_key():
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    config = Path.home() / ".runpod" / "config.toml"
    if config.is_file():
        for line in config.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("api_key"):
                value = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value
    raise SystemExit(
        "No Runpod API key. Set RUNPOD_API_KEY, or save one with "
        "`runpod login`. The key is not printed."
    )


def format_http_error(exc):
    raw = exc.read().decode("utf-8", errors="replace")
    try:
        body = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        body = {}
    title = body.get("title") or f"HTTP {exc.code}"
    detail = body.get("detail") or raw.strip()
    extra = body.get("errors") or []
    lines = [f"Runpod API: {title}"]
    if detail:
        lines.append(detail)
    lines.extend(extra)
    return "\n".join(lines)


def request(method, path, body=None, query=None):
    url = API + path
    if query:
        cleaned = {key: value for key, value in query.items() if value not in (None, "")}
        if cleaned:
            url += "?" + urllib.parse.urlencode(cleaned)
    data = None if body is None else json.dumps(body).encode("utf-8")
    key = api_key()
    delay = 2
    last_network = None
    for attempt in range(4):
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", "Bearer " + key)
        req.add_header("Accept", "application/json")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                raw = response.read().decode("utf-8")
                if not raw:
                    return {}
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                exc.close()
                time.sleep(delay)
                delay *= 2
                continue
            raise SystemExit(format_http_error(exc))
        except urllib.error.URLError as exc:
            last_network = exc
            if attempt < 3:
                time.sleep(delay)
                delay *= 2
                continue
    raise SystemExit(f"Runpod API unreachable: {last_network.reason}")


def paginate(path, item_key):
    items = []
    cursor = None
    while True:
        page = request("GET", path, query={"limit": 100, "cursor": cursor})
        items.extend(page.get(item_key) or [])
        pagination = page.get("pagination") or {}
        if not pagination.get("hasNextPage"):
            return items
        cursor = pagination.get("nextCursor")
        if not cursor:
            return items


def key_blob(line):
    parts = line.split()
    if len(parts) < 2:
        return None
    return parts[0] + " " + parts[1]


def local_identities():
    override = os.environ.get("RUNPOD_SSH_KEY", "").strip()
    if override:
        private = Path(override).expanduser()
        public = Path(str(private) + ".pub")
        if not private.is_file() or not public.is_file():
            raise SystemExit(
                f"RUNPOD_SSH_KEY must be a private key with {public.name} beside it."
            )
        blob = key_blob(public.read_text(encoding="utf-8").strip())
        if blob is None:
            raise SystemExit(f"{public} is not a public key.")
        return [(blob, private)]

    ssh_dir = Path.home() / ".ssh"
    found = []
    if not ssh_dir.is_dir():
        return found
    for public in sorted(ssh_dir.glob("*.pub")):
        private = public.with_suffix("")
        if not private.is_file():
            continue
        blob = key_blob(public.read_text(encoding="utf-8").strip())
        if blob is not None:
            found.append((blob, private))
    return found


def matching_identity():
    registered = request("GET", "/v2/account/ssh-keys").get("keys") or []
    registered_blobs = {key_blob(line) for line in registered}
    registered_blobs.discard(None)
    identities = local_identities()
    if not registered_blobs:
        hint = ""
        for _blob, private in identities:
            hint = f" Paste {private}.pub on that page."
            break
        raise SystemExit(
            "This Runpod account has no SSH public key."
            + hint
            + " Credentials → SSH public keys. A pod started without one cannot take the zip."
        )
    matches = [private for blob, private in identities if blob in registered_blobs]
    if not matches:
        raise SystemExit(
            "None of the public keys in ~/.ssh match the keys on this Runpod account. "
            "Add the .pub for the key you want, or set RUNPOD_SSH_KEY to that private key."
        )
    for private in matches:
        if "ed25519" in private.name:
            return private
    return matches[0]


def choose_volume(volumes, requested):
    if requested:
        for volume in volumes:
            if requested in (volume.get("id"), volume.get("name")):
                return volume
        listing = "\n".join(
            f"  {volume.get('id')}  {volume.get('name')}" for volume in volumes
        ) or "  (none)"
        raise SystemExit(f"No global volume named {requested}.\n{listing}")
    if len(volumes) == 1:
        return volumes[0]
    if not volumes:
        raise SystemExit(
            "This account has no global volume. Create one in the Runpod console, then re-run."
        )
    listing = "\n".join(
        f"  {volume.get('id')}  {volume.get('name')}" for volume in volumes
    )
    raise SystemExit(
        "More than one global volume. Pass --volume with an id or name.\n" + listing
    )


def price_of(gpu, cloud):
    price = (gpu.get("price") or {}).get(cloud.lower())
    if isinstance(price, (int, float)):
        return float(price)
    return None


def describe_gpu(gpu, cloud):
    price = price_of(gpu, cloud)
    price_text = f"${price:.2f}/hr" if price is not None else "price unavailable"
    memory = gpu.get("memory")
    memory_text = f"{memory} GB" if memory else "VRAM unknown"
    stock = gpu.get("availability") or "unlisted"
    name = gpu.get("name") or gpu.get("id")
    return f"{name} ({gpu.get('id')}), {memory_text}, {price_text}, stock {stock}"


def match_gpu(gpus, query):
    needle = query.strip().lower()
    exact = [
        gpu
        for gpu in gpus
        if needle in (str(gpu.get("id", "")).lower(), str(gpu.get("name", "")).lower())
    ]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        listing = "\n".join(f"  {gpu.get('id')}" for gpu in exact)
        raise SystemExit(f"More than one GPU matches {query}.\n{listing}")
    partial = [
        gpu
        for gpu in gpus
        if needle in str(gpu.get("id", "")).lower()
        or needle in str(gpu.get("name", "")).lower()
    ]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        listing = "\n".join(f"  {gpu.get('id')}" for gpu in partial)
        raise SystemExit(f"More than one GPU matches {query}.\n{listing}")
    if query.strip().lower().startswith("nvidia"):
        return {"id": query.strip(), "name": query.strip(), "availability": None}
    listing = "\n".join(f"  {gpu.get('name')}  {gpu.get('id')}" for gpu in gpus[:30])
    raise SystemExit(f"No GPU matches {query}.\n{listing}")


def pick_gpu(gpus, query, cloud):
    """Cheapest in-stock card with enough VRAM, unless query names one."""
    if query:
        return match_gpu(gpus, query)
    ranked = []
    for gpu in gpus:
        if gpu.get("availability") in (None, "NONE"):
            continue
        memory = int(gpu.get("memory") or 0)
        if memory < MIN_VRAM_GB:
            continue
        price = price_of(gpu, cloud)
        if price is None:
            continue
        ranked.append((price, -memory, str(gpu.get("id")), gpu))
    if not ranked:
        raise SystemExit(
            "No "
            + cloud.lower()
            + " GPU with at least 16 GB is in stock for this CUDA version. "
            "Pass --gpu, or --cuda any if the image can run on an older driver."
        )
    ranked.sort()
    return ranked[0][3]


def mount_path(pod, volume_id):
    mounts = (pod.get("mounts") or {}).get("global") or []
    for entry in mounts:
        if entry.get("volumeId") == volume_id:
            return entry.get("path") or "/workspace"
    return None


def choose_pod(pods, name, volume_id):
    named = [
        pod
        for pod in pods
        if pod.get("name") == name and pod.get("status") in ACTIVE
    ]
    if not named:
        return None
    order = {status: index for index, status in enumerate(ACTIVE)}
    named.sort(
        key=lambda pod: (
            order.get(pod.get("status"), 99),
            str(pod.get("createdAt") or ""),
        )
    )
    # Prefer a live pod over a stopped one, and the newest of those.
    running = [pod for pod in named if pod.get("status") in ("PROVISIONING", "STARTING", "RUNNING")]
    pool = running or named
    pool.sort(key=lambda pod: str(pod.get("createdAt") or ""))
    chosen = pool[-1]
    if mount_path(chosen, volume_id) is None:
        raise SystemExit(
            f"Pod {chosen.get('id')} is already named {name} and does not have this volume. "
            f"Run ./runpod_train.sh --stop --name {name} or pass a different --name."
        )
    if len(named) > 1:
        log(
            f"Several pods are named {name}. Using {chosen.get('id')} ({chosen.get('status')})."
        )
    return chosen


def write_env(values):
    lines = [f"{key}={shlex.quote(str(value))}" for key, value in values.items()]
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ssh_config_quote(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def write_ssh_config(endpoint, identity):
    # Host keys change every time the public port is reassigned.
    text = "\n".join(
        [
            "Host runpod",
            f"  HostName {ssh_config_quote(endpoint['host'])}",
            f"  User {ssh_config_quote(endpoint['username'])}",
            f"  Port {int(endpoint['port'])}",
            f"  IdentityFile {ssh_config_quote(identity)}",
            "  IdentitiesOnly yes",
            "  BatchMode yes",
            "  StrictHostKeyChecking no",
            "  UserKnownHostsFile /dev/null",
            "  ServerAliveInterval 30",
            "  ServerAliveCountMax 240",
            "  ConnectTimeout 20",
            "  LogLevel ERROR",
            "",
        ]
    )
    SSH_CONFIG_PATH.write_text(text, encoding="utf-8")


def direct_ssh(pod):
    direct = (pod.get("ssh") or {}).get("direct") or {}
    if direct.get("host") and direct.get("port") and direct.get("username"):
        return direct
    return None


def remember(pod, volume_id, identity, endpoint=None):
    gpu = pod.get("gpu") or {}
    values = {
        "POD_ID": pod.get("id") or "",
        "VOLUME_PATH": mount_path(pod, volume_id) or "/workspace",
        "GPU_ID": gpu.get("id") or "",
        "HOURLY": pod.get("cost") if pod.get("cost") is not None else "",
        "SSH_KEY": str(identity),
    }
    if endpoint is not None:
        values.update(
            {
                "SSH_HOST": endpoint["host"],
                "SSH_PORT": endpoint["port"],
                "SSH_USER": endpoint["username"],
            }
        )
    write_env(values)


def wait_until_ssh(pod_id, volume_id, identity, seconds):
    deadline = time.time() + seconds
    last = None
    while time.time() < deadline:
        pod = request("GET", f"/v2/pods/{pod_id}")
        status = pod.get("status")
        if status != last:
            cost = pod.get("cost")
            rate = f" ${cost}/hr" if cost is not None else ""
            log(f"Pod {pod_id} is {status}.{rate}")
            last = status
        remember(pod, volume_id, identity, direct_ssh(pod))
        if status in ("EXITED", "ERROR", "TERMINATED"):
            raise SystemExit(
                f"Pod {pod_id} went {status} before SSH was ready. "
                "It is still there. ./runpod_train.sh --stop"
            )
        endpoint = direct_ssh(pod)
        if status == "RUNNING" and endpoint is not None:
            write_ssh_config(endpoint, identity)
            return pod
        time.sleep(5)
    raise SystemExit(
        f"Pod {pod_id} did not get a direct SSH port in time. "
        "Direct SSH is what the zip upload uses. The pod is still billed. "
        "./runpod_train.sh --stop"
    )


def list_gpus(cloud, cuda):
    query = {
        "include": "AVAILABILITY",
        "product": "POD",
        "cloud": cloud,
    }
    if cuda and cuda != "any":
        query["minCudaVersion"] = cuda
    page = request("GET", "/v2/catalog/gpus", query=query)
    return page.get("gpus") or []


def create_pod(args, gpu, volume_id):
    gpu_body = {"id": gpu["id"], "count": 1}
    if args.cuda and args.cuda != "any":
        gpu_body["minCudaVersion"] = args.cuda
    body = {
        "name": args.name,
        "cloud": args.cloud,
        "image": args.image,
        "disk": args.disk,
        "ports": ["22/tcp"],
        "startSsh": True,
        "gpu": gpu_body,
        "mounts": {
            "global": [{"volumeId": volume_id, "path": "/workspace"}],
        },
    }
    log(
        "Creating a "
        + args.cloud.lower()
        + " pod: "
        + describe_gpu(gpu, args.cloud)
        + "."
    )
    log("The GPU bills from this moment until ./runpod_train.sh --stop, or until training finishes.")
    return request("POST", "/v2/pods", body=body)


def ensure(args):
    identity = matching_identity()
    volumes = paginate("/v2/global-volumes", "globalVolumes")
    volume = choose_volume(volumes, args.volume or os.environ.get("RUNPOD_VOLUME_ID", ""))
    volume_id = volume["id"]
    log(f"Global volume {volume.get('name')} ({volume_id}) at /workspace.")
    pods = paginate("/v2/pods", "pods")
    pod = choose_pod(pods, args.name, volume_id)
    if pod is None:
        gpu = pick_gpu(list_gpus(args.cloud, args.cuda), args.gpu, args.cloud)
        if args.gpu and gpu.get("availability") == "NONE":
            log(f"{gpu.get('id')} shows no stock. Asking Runpod anyway.")
        pod = create_pod(args, gpu, volume_id)
        remember(pod, volume_id, identity)
    else:
        status = pod.get("status")
        gpu_id = (pod.get("gpu") or {}).get("id") or "GPU"
        cost = pod.get("cost")
        rate = f" at ${cost}/hr" if cost is not None else ""
        log(f"Reusing pod {pod.get('id')} ({gpu_id}, {status}){rate}.")
        remember(pod, volume_id, identity)
        if status in ("EXITED", "ERROR"):
            log("Container disk was wiped. The zip on the volume is still there.")
            request("POST", f"/v2/pods/{pod['id']}/action", body={"action": "start"})
    wait_until_ssh(pod["id"], volume_id, identity, args.wait)
    log(f"SSH config is {SSH_CONFIG_PATH.name}.")


def stop(args):
    if args.id:
        try:
            request("DELETE", f"/v2/pods/{args.id}")
        except SystemExit as exc:
            if "not found" in str(exc).lower():
                log(f"Pod {args.id} is already gone.")
                return
            raise
        log(f"Terminated pod {args.id}. The global volume is unchanged.")
        return

    named = [
        pod
        for pod in paginate("/v2/pods", "pods")
        if pod.get("name") == args.name and pod.get("status") != "TERMINATED"
    ]
    if not named:
        log(f"No pod named {args.name}.")
        return
    if len(named) > 1:
        listing = "\n".join(
            f"  {pod.get('id')}  {pod.get('status')}" for pod in named
        )
        raise SystemExit(
            f"Several pods are named {args.name}. Re-run with the id:\n"
            f"./runpod_train.sh --stop --pod POD_ID\n{listing}"
        )
    pod_id = named[0]["id"]
    request("DELETE", f"/v2/pods/{pod_id}")
    log(f"Terminated pod {pod_id}. The global volume is unchanged.")


def parse_args():
    parser = argparse.ArgumentParser(description="Start or stop the training pod.")
    sub = parser.add_subparsers(dest="command", required=True)

    ensure_parser = sub.add_parser("ensure")
    ensure_parser.add_argument("--name", required=True)
    ensure_parser.add_argument("--cloud", default="COMMUNITY")
    ensure_parser.add_argument("--gpu", default="")
    ensure_parser.add_argument("--volume", default="")
    ensure_parser.add_argument("--image", required=True)
    ensure_parser.add_argument("--disk", type=int, default=20)
    ensure_parser.add_argument("--cuda", default="12.8")
    ensure_parser.add_argument("--wait", type=int, default=1200)

    stop_parser = sub.add_parser("stop")
    stop_parser.add_argument("--name", default="")
    stop_parser.add_argument("--id", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "ensure":
        ensure(args)
        return
    if args.command == "stop":
        if not args.id and not args.name:
            raise SystemExit("Pass --id or --name.")
        stop(args)
        return
    raise SystemExit(f"Unknown command {args.command}")


if __name__ == "__main__":
    main()
