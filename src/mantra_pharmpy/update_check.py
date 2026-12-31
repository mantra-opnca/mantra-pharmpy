"""`mantra-pharmpy update-check`: whether a newer release of the adapter is published.

Only this command asks. Nothing else in the package reaches the network or prints a notice. An
answer that cannot be had (offline, a timeout, a rate limit, no release) is a result like any
other: it says why, and the exit status is 0. The request carries no token and nothing about the
person or their work.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .version import ADAPTER_VERSION

SCHEMA = "mantra-pharmpy.update-check/v1alpha1"
URL_VARIABLE = "MANTRA_PHARMPY_UPDATE_URL"
LATEST_RELEASE = "https://api.github.com/repos/mantra-opnca/mantra-pharmpy/releases/latest"
RELEASES_PAGE = "https://github.com/mantra-opnca/mantra-pharmpy/releases"
TIMEOUT_SECONDS = 5.0


def _version_key(text: str) -> tuple[tuple[int, ...], bool, str] | None:
    """`MAJOR.MINOR.PATCH` with an optional pre-release, which sorts before its release."""
    numbers, dash, pre = text.removeprefix("v").split("+")[0].partition("-")
    parts = numbers.split(".")
    if len(parts) != 3 or not all(p.isascii() and p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts), not dash, pre


def _fetch(url: str, timeout: float) -> dict:
    request = urllib.request.Request(
        url, headers={"Accept": "application/vnd.github+json", "User-Agent": "mantra-pharmpy-update-check"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read(1_000_000))


def update_check(installed: str = ADAPTER_VERSION, timeout: float = TIMEOUT_SECONDS) -> dict:
    """Ask for the newest release once. Never raises for an answer that cannot be had."""
    check = {
        "schema_version": SCHEMA, "status": "unavailable", "installed": installed,
        "latest": None, "release_url": RELEASES_PAGE, "detail": None,
    }
    try:
        release = _fetch(os.environ.get(URL_VARIABLE) or LATEST_RELEASE, timeout)
    except urllib.error.HTTPError as error:
        meaning = {404: "no release is published", 403: "the request limit may be reached",
                   429: "the request limit is reached"}.get(error.code)
        check["detail"] = f"HTTP {error.code}" + (f": {meaning}" if meaning else "")
        return check
    except TimeoutError:
        check["detail"] = f"no answer within {timeout:g} s"
        return check
    except Exception as error:  # a check that cannot be made never fails the command
        check["detail"] = str(getattr(error, "reason", error))
        return check
    tag = release.get("tag_name") if isinstance(release, dict) else None
    if not isinstance(tag, str):
        check["detail"] = "the answer names no release"
        return check
    check["latest"] = tag.removeprefix("v")
    check["release_url"] = release.get("html_url") or RELEASES_PAGE
    here, there = _version_key(installed), _version_key(tag)
    if here is None or there is None:
        check["detail"] = f"`{tag}` and `{installed}` cannot be compared"
    else:
        check["status"] = "newer" if there > here else "current"
    return check


def render_text(check: dict) -> str:
    installed, latest, url = check["installed"], check["latest"], check["release_url"]
    if check["status"] == "newer":
        return f"mantra-pharmpy {latest} is available; this is {installed}\n{url}"
    if check["status"] == "current":
        return f"mantra-pharmpy {installed} is current; the newest release is {latest}\n{url}"
    return f"no answer about newer releases; this is {installed}\n{check['detail']}\n{url}"
