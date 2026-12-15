#!/usr/bin/env python3
"""SSH helper for Baseten workloads (training jobs and inference models).

This script is installed to ~/.ssh/baseten/proxy-command.py by `truss ssh setup`.
It is fully self-contained (only Python stdlib imports, no truss dependency).

It has two modes, both invoked by SSH automatically:

  1. Sign mode (Match exec): Signs an SSH certificate and caches the JWT.
     Invoked as: proxy-command.py --sign <hostname>

  2. Proxy mode (ProxyCommand): Connects to the SSH proxy using the cached JWT.
     Invoked as: proxy-command.py <hostname>

Hostname formats:
  training-job-<job_id>-<node>.<remote>.ssh.baseten.co                            (training)
  model-<model_id>-<deployment_id>.<remote>.ssh.baseten.co                        (inference, specific deployment)
  model-<model_id>-<deployment_id>-<replica_id>.<remote>.ssh.baseten.co           (inference, specific deployment + replica)
"""

import configparser
import contextlib
import dataclasses
import io
import json
import os
import selectors
import socket
import ssl
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

# Stamped by `truss train ssh setup` with the truss version at install time.
# Sent to the signing API so the server can reject outdated clients.
CLIENT_VERSION = "{{CLIENT_VERSION}}"

# Stamped by `truss train ssh setup --default-remote <name>`.
# Used when the hostname has no explicit remote and ~/.trussrc has multiple entries.
# Empty string means no default was configured.
DEFAULT_REMOTE = "{{DEFAULT_REMOTE}}"

# Stamped by `truss ssh setup` with truss's remote_url -> REST API mapping, as JSON.
# Used when the hostname has no api prefix, so the remote's remote_url picks the API.
_API_URL_MAPPING_JSON = "{{API_URL_MAPPING}}"

BASETEN_SSH_DIR = Path(
    os.environ.get("BASETEN_SSH_DIR", Path.home() / ".ssh" / "baseten")
)
TRUSSRC_PATH = Path(os.environ.get("USER_TRUSSRC_PATH", Path.home() / ".trussrc"))
JWT_CACHE_DIR = BASETEN_SSH_DIR / ".jwt-cache"
SIGN_ERROR_DIR = BASETEN_SSH_DIR / ".sign-errors"
SIGN_ERROR_MAX_AGE_SECONDS = 60

HOSTNAME_SUFFIX = ".ssh.baseten.co"
HOSTNAME_PREFIX_TRAINING = "training-job-"
HOSTNAME_PREFIX_MODEL = "model-"

WORKLOAD_TRAINING = "training"
WORKLOAD_MODEL = "model"

BASETEN_REST_API_URL = os.environ.get("BASETEN_BASE_URL", "https://api.baseten.co")

STATUS_OK = 0x00


def _load_api_url_mapping():
    try:
        return json.loads(_API_URL_MAPPING_JSON)
    except ValueError:
        return {}


API_URL_MAPPING = _load_api_url_mapping()


def error(msg):
    print(f"baseten-ssh: {msg}", file=sys.stderr)
    sys.exit(1)


def tls_cert_error(exc):
    """Exit with an actionable message for TLS certificate verification failures."""
    error(
        f"TLS certificate verification failed ({exc}). The Python running this "
        f"script ({sys.executable}) may have no SSL root certificates installed. "
        "See https://docs.baseten.co/training/ssh#missing-python-certificates"
    )


def find_key_path():
    """Find the SSH private key (ed25519 or RSA fallback)."""
    for name in ("id_ed25519", "id_rsa"):
        path = BASETEN_SSH_DIR / name
        if path.exists():
            return path
    return None


@dataclasses.dataclass
class ParsedHostname:
    """Result of parsing an SSH hostname."""

    workload_type: str
    id: str
    replica: Optional[str]
    deployment_id: Optional[str]
    remote: Optional[str]
    api_prefix: Optional[str]


def parse_hostname(hostname):
    """Parse hostname into a ParsedHostname.

    Supported formats:
      training-job-<job_id>-<node>[.<remote>[.<api_prefix>]].ssh.baseten.co
      model-<model_id>-<deployment_id>[.<remote>[.<api_prefix>]].ssh.baseten.co
      model-<model_id>-<deployment_id>-<replica_id>[.<remote>[.<api_prefix>]].ssh.baseten.co
    """
    if not hostname.endswith(HOSTNAME_SUFFIX):
        error(f"Invalid hostname: {hostname} (expected *.ssh.baseten.co)")

    prefix = hostname[: -len(HOSTNAME_SUFFIX)]
    dot_idx = prefix.find(".")
    if dot_idx == -1:
        workload_part = prefix
        remote = None
        api_prefix = None
    else:
        workload_part = prefix[:dot_idx]
        rest = prefix[dot_idx + 1 :]
        parts = rest.split(".", 1)
        remote = parts[0]
        api_prefix = parts[1] if len(parts) > 1 else None

    if workload_part.startswith(HOSTNAME_PREFIX_TRAINING):
        return _parse_training_hostname(hostname, workload_part, remote, api_prefix)
    elif workload_part.startswith(HOSTNAME_PREFIX_MODEL):
        return _parse_model_hostname(hostname, workload_part, remote, api_prefix)
    else:
        error(
            f"Invalid hostname: {hostname} "
            f"(expected training-job-<job_id>-<node> or model-<model_id>)"
        )


def _parse_training_hostname(hostname, workload_part, remote, api_prefix):
    remainder = workload_part[len(HOSTNAME_PREFIX_TRAINING) :]

    dash_idx = remainder.rfind("-")
    if dash_idx == -1:
        error(f"Invalid hostname: {hostname} (cannot parse job_id and node)")

    job_id = remainder[:dash_idx]
    replica_str = remainder[dash_idx + 1 :]

    if not replica_str:
        error(f"Invalid hostname: {hostname} (empty replica)")
    if not replica_str.isdigit():
        error(f"Invalid hostname: {hostname} (replica must be a number)")
    if not job_id:
        error(f"Invalid hostname: {hostname} (empty job_id)")

    return ParsedHostname(
        workload_type=WORKLOAD_TRAINING,
        id=job_id,
        replica=replica_str,
        deployment_id=None,
        remote=remote,
        api_prefix=api_prefix,
    )


def _parse_model_hostname(hostname, workload_part, remote, api_prefix):
    remainder = workload_part[len(HOSTNAME_PREFIX_MODEL) :]
    if not remainder:
        error(f"Invalid hostname: {hostname} (empty model_id)")

    # Model and deployment IDs are [a-z0-9]+ (no hyphens). Split on the first
    # two dashes: model_id, deployment_id, then replica_id (which may contain
    # hyphens).
    parts = remainder.split("-", 2)
    if len(parts) < 2:
        error(
            f"Invalid hostname: {hostname} "
            f"(expected model-<model_id>-<deployment_id>[-<replica_id>])"
        )
    model_id = parts[0]
    deployment_id = parts[1]
    replica = parts[2] if len(parts) >= 3 else None

    if not model_id:
        error(f"Invalid hostname: {hostname} (empty model_id)")
    if not deployment_id:
        error(f"Invalid hostname: {hostname} (empty deployment_id)")
    if replica is not None and not replica:
        error(f"Invalid hostname: {hostname} (empty replica_id)")

    return ParsedHostname(
        workload_type=WORKLOAD_MODEL,
        id=model_id,
        replica=replica,
        deployment_id=deployment_id,
        remote=remote,
        api_prefix=api_prefix,
    )


def _read_trussrc():
    """Read and return the parsed ~/.trussrc config."""
    if not TRUSSRC_PATH.exists():
        error("~/.trussrc not found. Run 'truss login' first.")

    config = configparser.ConfigParser()
    config.read(TRUSSRC_PATH)
    return config


def resolve_remote(remote, config):
    """Resolve the remote name. If None, default to the only remote in ~/.trussrc."""
    if remote is None:
        sections = config.sections()
        if len(sections) == 1:
            remote = sections[0]
        elif len(sections) == 0:
            error("No remotes configured in ~/.trussrc. Run 'truss login' first.")
        elif DEFAULT_REMOTE:
            remote = DEFAULT_REMOTE
        else:
            error(
                f"Multiple remotes in ~/.trussrc: {', '.join(sections)}. "
                f"Specify one in the hostname, for example:\n"
                f"  ssh training-job-<job_id>-<node>.<remote>.ssh.baseten.co\n"
                f"  ssh model-<model_id>-<deployment_id>.<remote>.ssh.baseten.co\n"
                f"Or re-run: truss ssh setup --default-remote <name>"
            )
    return remote


def load_trussrc(remote, config=None):
    """Read ~/.trussrc and return (api_key, remote_url) for the given remote."""
    if config is None:
        config = _read_trussrc()

    if not config.has_section(remote):
        error(
            f"Remote '{remote}' not found in ~/.trussrc. Available: {', '.join(config.sections())}"
        )

    api_key = config.get(remote, "api_key", fallback=None)
    remote_url = config.get(remote, "remote_url", fallback=None)

    if not api_key:
        error(f"No api_key for remote '{remote}' in ~/.trussrc")
    if not remote_url:
        error(f"No remote_url for remote '{remote}' in ~/.trussrc")

    return api_key, remote_url


def resolve_rest_api_url(api_prefix=None, remote_url=None):
    """Determine the REST API URL.

    If api_prefix is set (from hostname), use https://api.<prefix>.baseten.co.
    Otherwise map the remote's remote_url, unless BASETEN_BASE_URL overrides it.
    Otherwise use the default production URL.
    """
    if api_prefix:
        return f"https://api.{api_prefix}.baseten.co"
    if remote_url and "BASETEN_BASE_URL" not in os.environ:
        mapped = API_URL_MAPPING.get(remote_url.strip("/"))
        if mapped:
            return mapped
    return BASETEN_REST_API_URL


def api_request(url, api_key, method="GET", body=None, extra_headers=None):
    """Make an API request, return parsed JSON or raise on error."""
    headers = {
        "Authorization": f"Api-Key {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    headers["X-Client-Version"] = CLIENT_VERSION

    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            err_body = json.loads(e.read())
            # API errors can come in different formats
            if isinstance(err_body, dict):
                msg = (
                    err_body.get("error")
                    or err_body.get("detail")
                    or err_body.get("message")
                    or str(err_body)
                )
            elif isinstance(err_body, list) and err_body:
                msg = err_body[0] if isinstance(err_body[0], str) else str(err_body[0])
            else:
                msg = str(err_body)
        except Exception:
            msg = e.reason
        error(f"API error ({e.code}): {msg}")
    except urllib.error.URLError as e:
        if isinstance(e.reason, ssl.SSLCertVerificationError):
            tls_cert_error(e.reason)
        error(f"Cannot reach API: {e.reason}")


def resolve_project_id(rest_url, api_key, job_id):
    """Look up project_id for a job via the search API."""
    resp = api_request(
        f"{rest_url}/v1/training_jobs/search",
        api_key,
        method="POST",
        body={"job_id": job_id},
    )

    jobs = resp if isinstance(resp, list) else resp.get("training_jobs", [])
    if not jobs:
        error(f"Job '{job_id}' not found. Is the job ID correct?")

    return jobs[0]["training_project"]["id"]


def sign_training_certificate(
    rest_url, api_key, project_id, job_id, public_key, replica, key_path
):
    """Call the training SSH signing endpoint. Returns (jwt, proxy_address)."""
    resp = api_request(
        f"{rest_url}/v1/training_projects/{project_id}/jobs/{job_id}/ssh/sign",
        api_key,
        method="POST",
        body={"public_key": public_key, "replica_id": replica},
    )

    cert_path = key_path.parent / (key_path.name + "-cert.pub")
    cert_path.write_text(resp["ssh_certificate"])
    return resp["jwt"], resp["proxy_address"]


def sign_model_certificate(rest_url, api_key, parsed, public_key, key_path):
    """Call the inference SSH signing endpoint. Returns (jwt, proxy_address)."""
    body = {"public_key": public_key}
    if parsed.replica:
        body["replica_id"] = parsed.replica

    url = (
        f"{rest_url}/v1/models/{parsed.id}/deployments/{parsed.deployment_id}/ssh/sign"
    )

    resp = api_request(url, api_key, method="POST", body=body)

    cert_path = key_path.parent / (key_path.name + "-cert.pub")
    cert_path.write_text(resp["ssh_certificate"])
    return resp["jwt"], resp["proxy_address"]


# --- JWT cache: shared between sign mode and proxy mode ---


def _jwt_cache_path(parsed):
    parts = [
        parsed.workload_type,
        f"remote-{parsed.remote or 'default'}",
        f"api-{parsed.api_prefix or 'default'}",
        parsed.id,
    ]
    if parsed.deployment_id:
        parts.append(parsed.deployment_id)
    if parsed.replica:
        parts.append(parsed.replica)
    return JWT_CACHE_DIR / f"{'-'.join(parts)}.json"


def save_jwt_cache(parsed, jwt_token, proxy_address):
    """Save JWT and proxy address for the proxy command to read."""
    JWT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _jwt_cache_path(parsed)
    path.write_text(json.dumps({"jwt": jwt_token, "proxy_address": proxy_address}))


def load_jwt_cache(parsed):
    """Load cached JWT and proxy address. Returns (jwt, proxy_address) or None."""
    path = _jwt_cache_path(parsed)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return data["jwt"], data["proxy_address"]
    except (json.JSONDecodeError, KeyError):
        return None


# --- Sign mode (Match exec) ---


def _sign_for_parsed(parsed, rest_url, api_key, key_path):
    """Sign a certificate for the given parsed hostname. Returns (jwt, proxy_address)."""
    public_key = key_path.with_suffix(".pub").read_text().strip()

    if parsed.workload_type == WORKLOAD_TRAINING:
        project_id = resolve_project_id(rest_url, api_key, parsed.id)
        return sign_training_certificate(
            rest_url,
            api_key,
            project_id,
            parsed.id,
            public_key,
            parsed.replica,
            key_path,
        )
    else:
        return sign_model_certificate(rest_url, api_key, parsed, public_key, key_path)


def _sign_error_path(hostname):
    safe = "".join(c if c.isalnum() or c in "-." else "_" for c in hostname)
    return SIGN_ERROR_DIR / f"{safe}.txt"


def main_sign():
    """Sign mode: called by Match exec before SSH loads identity files.

    Signs the certificate, writes it to disk, and caches the JWT for the
    ProxyCommand to use. Exits 0 even on failure, because on a non-zero exit
    OpenSSH skips the Match block and fails with "Could not resolve hostname";
    the reason is saved instead, for proxy mode to print.
    """
    if len(sys.argv) < 3:
        error("Usage: proxy-command.py --sign <hostname>")

    hostname = sys.argv[2]

    key_path = find_key_path()
    if not key_path:
        reason = "baseten-ssh: SSH keypair not found. Run 'truss ssh setup' first."
    else:
        reason = _try_sign(hostname, key_path)
    try:
        path = _sign_error_path(hostname)
        path.unlink(missing_ok=True)
        if reason:
            SIGN_ERROR_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
            with os.fdopen(os.open(path, flags, 0o600), "w") as f:
                f.write(reason)
    except OSError:
        pass  # proxy mode then signs again itself and prints the real error
    if reason:
        sys.exit(0)


def _try_sign(hostname, key_path):
    """Sign, returning None on success or the one-line failure reason."""
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            _sign(hostname, key_path)
        return None
    except SystemExit:  # error() already wrote the reason to stderr
        return stderr.getvalue().strip() or "baseten-ssh: Signing failed."
    except Exception as e:
        detail = " ".join(str(e).split())  # keep it to one line
        return f"baseten-ssh: Signing failed: {type(e).__name__}: {detail}"


def _sign(hostname, key_path):
    parsed = parse_hostname(hostname)
    # Drop the old token first, so a failed sign can't leave it for proxy mode.
    with contextlib.suppress(OSError):
        _jwt_cache_path(parsed).unlink(missing_ok=True)
    config = _read_trussrc()
    remote = resolve_remote(parsed.remote, config)
    api_key, remote_url = load_trussrc(remote, config)
    rest_url = resolve_rest_api_url(parsed.api_prefix, remote_url)

    jwt_token, proxy_address = _sign_for_parsed(parsed, rest_url, api_key, key_path)
    save_jwt_cache(parsed, jwt_token, proxy_address)


# --- Proxy mode (ProxyCommand) ---


def connect_proxy(proxy_address, jwt_token):
    """TLS connect to proxy, send JWT, return connected socket."""
    host, port_str = proxy_address.rsplit(":", 1)
    port = int(port_str)

    raw_sock = socket.create_connection((host, port), timeout=10)

    if os.environ.get("BASETEN_SSH_PROXY_INSECURE", "").lower() in ("1", "true"):
        tls_sock = raw_sock
    else:
        ctx = ssl.create_default_context()
        try:
            tls_sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        except ssl.SSLCertVerificationError as e:
            tls_cert_error(e)

    # Send length-prefixed JWT
    jwt_bytes = jwt_token.encode()
    tls_sock.sendall(struct.pack("!I", len(jwt_bytes)))
    tls_sock.sendall(jwt_bytes)

    # Read status byte
    status = tls_sock.recv(1)
    if not status or status[0] != STATUS_OK:
        tls_sock.close()
        error(
            "SSH proxy rejected the connection. Is the workload and SSH server running?"
        )

    return tls_sock


def relay_selectors(tls_sock):
    """Bidirectional relay using selectors (macOS/Linux)."""
    stdin_fd = sys.stdin.buffer.fileno()
    stdout_fd = sys.stdout.buffer.fileno()

    sel = selectors.DefaultSelector()
    sel.register(stdin_fd, selectors.EVENT_READ, "stdin")
    sel.register(tls_sock, selectors.EVENT_READ, "socket")

    try:
        while True:
            events = sel.select()
            for key, _ in events:
                if key.data == "stdin":
                    data = os.read(stdin_fd, 65536)
                    if not data:
                        return
                    tls_sock.sendall(data)
                elif key.data == "socket":
                    data = tls_sock.recv(65536)
                    if not data:
                        return
                    os.write(stdout_fd, data)
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass
    finally:
        sel.close()


def relay_threads(tls_sock):
    """Bidirectional relay using threads (Windows)."""
    done = threading.Event()

    def stdin_to_socket():
        try:
            while not done.is_set():
                data = os.read(sys.stdin.buffer.fileno(), 65536)
                if not data:
                    break
                tls_sock.sendall(data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            done.set()

    def socket_to_stdout():
        try:
            while not done.is_set():
                data = tls_sock.recv(65536)
                if not data:
                    break
                os.write(sys.stdout.buffer.fileno(), data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            done.set()

    t1 = threading.Thread(target=stdin_to_socket, daemon=True)
    t2 = threading.Thread(target=socket_to_stdout, daemon=True)
    t1.start()
    t2.start()
    done.wait()


def main_proxy():
    """Proxy mode: called by ProxyCommand after sign mode has run."""
    if len(sys.argv) < 2:
        error("Usage: proxy-command.py <hostname>")

    hostname = sys.argv[1]

    # Report a failure that sign mode saved for this host.
    saved = _sign_error_path(hostname)
    try:
        age = time.time() - saved.stat().st_mtime
        reason = saved.read_text().strip()
        saved.unlink()
    except OSError:
        reason = None
    if reason and age < SIGN_ERROR_MAX_AGE_SECONDS:
        print(reason, file=sys.stderr)
        sys.exit(1)

    key_path = find_key_path()
    if not key_path:
        error("SSH keypair not found. Run 'truss ssh setup' first.")

    parsed = parse_hostname(hostname)

    # Try to use cached JWT from sign mode
    cached = load_jwt_cache(parsed)
    if cached:
        jwt_token, proxy_address = cached
    else:
        # Fallback: sign here if Match exec didn't run (e.g. old SSH config)
        config = _read_trussrc()
        remote = resolve_remote(parsed.remote, config)
        api_key, remote_url = load_trussrc(remote, config)
        rest_url = resolve_rest_api_url(parsed.api_prefix, remote_url)
        jwt_token, proxy_address = _sign_for_parsed(parsed, rest_url, api_key, key_path)

    # Connect to proxy
    tls_sock = connect_proxy(proxy_address, jwt_token)

    # Relay stdin/stdout
    try:
        if sys.platform == "win32":
            relay_threads(tls_sock)
        else:
            relay_selectors(tls_sock)
    finally:
        tls_sock.close()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--sign":
        main_sign()
    else:
        main_proxy()
