#!/usr/bin/env python3
"""Make the fork's two signing keys (once) and put their PUBLIC halves into the tree.  Run on the release PC, from the repository root.

    python -I tools/fork/fork_keys.py --key-dir D:/StrataFoxKeys            # make the keys that do not exist yet, write the public halves
    python -I tools/fork/fork_keys.py --key-dir D:/StrataFoxKeys --check    # exit 1 unless the tree already carries these keys; writes nothing

The key folder must be OUTSIDE the repository (feed_tool refuses a folder inside a git checkout).  Back it up: without these keys no later release
can be signed, and every installed copy of the fork trusts only them.  Nothing here prints a private key.

  <key-dir>/feed/feed-key.json, feed-key.pub.json   the feed key (Ed25519, tools/packaging/feed_tool.py keygen): signs strata-feed.json and every package manifest
  <key-dir>/tauri/strata-fox-updater.key(.pub)      the desktop app's updater key (minisign, `tauri signer generate --ci`, no password): signs the installers

Written into the tree (commit them):
  terminal/strata_control/update_keys.json   keys = [the fork's feed key, upstream's feed key]; app_minisign_public = the fork's app key
  app/desktop/src-tauri/tauri.conf.json      plugins.updater.pubkey = the fork's app key (the base file: update_recovery.rs embeds it with include_str!)
  tools/fork/fork.json                       feed_key_id, upstream_feed_key_id

Why upstream's feed key stays trusted: the fork's feed carries upstream's own Linux, Mac, AMD and Intel engine packages, whose manifests upstream signed.
Side effect: a Control of the fork also accepts upstream's feed if someone points it there by hand (the default feed is the fork's).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FORK_JSON = REPO / "tools" / "fork" / "fork.json"
UPDATE_KEYS = REPO / "terminal" / "strata_control" / "update_keys.json"
TAURI_CONF = REPO / "app" / "desktop" / "src-tauri" / "tauri.conf.json"
APP_DIR = REPO / "app" / "desktop"
sys.path.insert(0, str(REPO / "terminal"))
sys.path.insert(0, str(REPO / "tools" / "packaging"))


def inside_repo(p: Path) -> bool:
    try:
        p.resolve().relative_to(REPO.resolve())
        return True
    except ValueError:
        return False


def feed_key(key_dir: Path, make: bool) -> dict:
    d = key_dir / "feed"
    pub = d / "feed-key.pub.json"
    if not pub.exists():
        if not make:
            raise SystemExit("no feed key in %s (run without --check to make it)" % d)
        import feed_tool
        feed_tool.keygen(d)
        print("made the feed key in %s" % d)
    keys = json.loads(pub.read_text(encoding="utf-8"))["keys"]
    if len(keys) != 1:
        raise SystemExit("%s must hold exactly one key" % pub)
    return keys[0]


def npx() -> str:
    exe = shutil.which("npx.cmd") or shutil.which("npx")
    if not exe:
        raise SystemExit("npx (Node.js) is not on PATH: it is needed for `tauri signer generate`")
    return exe


def app_key(key_dir: Path, make: bool) -> str:
    d = key_dir / "tauri"
    key = d / "strata-fox-updater.key"
    pub = Path(str(key) + ".pub")
    if not pub.exists():
        if not make:
            raise SystemExit("no app updater key in %s (run without --check to make it)" % d)
        if key.exists():
            raise SystemExit("%s exists without its .pub: refusing to overwrite a key" % key)
        d.mkdir(parents=True, exist_ok=True)
        if not (APP_DIR / "node_modules" / "@tauri-apps" / "cli").exists():
            print("installing the desktop app's npm packages (npm ci) for the Tauri CLI ...", flush=True)
            subprocess.run([shutil.which("npm.cmd") or shutil.which("npm") or "npm", "ci"], cwd=APP_DIR, check=True)
        # --ci: no prompts, no password (the release script signs with TAURI_SIGNING_PRIVATE_KEY_PASSWORD="")
        r = subprocess.run([npx(), "tauri", "signer", "generate", "--ci", "-w", str(key)], cwd=APP_DIR, capture_output=True, text=True)
        if r.returncode != 0 or not pub.exists():
            raise SystemExit("tauri signer generate failed (exit %d): %s" % (r.returncode, (r.stderr or "").strip()[-400:]))
        print("made the app updater key in %s" % d)
    value = pub.read_text(encoding="utf-8").strip()      # the .pub file holds the base64 text Tauri's config and Control take as is
    from strata_control import signing
    signing.minisign_public(value)                        # a real minisign public key (raises otherwise)
    return value


def set_tauri_pubkey(text: str, value: str) -> str:
    """Replace plugins.updater.pubkey in the file's own text (the file's formatting is kept; a JSON round-trip would rewrite it)."""
    conf = json.loads(text)
    old = conf["plugins"]["updater"]["pubkey"]
    if old == value:
        return text
    needle = '"pubkey": "%s"' % old
    if text.count(needle) != 1:
        raise SystemExit("tauri.conf.json: the pubkey line is not where expected")
    return text.replace(needle, '"pubkey": "%s"' % value)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key-dir", required=True, type=Path, help="a folder outside the repository (back it up)")
    ap.add_argument("--check", action="store_true", help="only check that the tree carries the keys of --key-dir")
    a = ap.parse_args(argv)
    if inside_repo(a.key_dir):
        raise SystemExit("--key-dir %s is inside the repository: choose a folder where a key cannot be committed" % a.key_dir)
    fk = feed_key(a.key_dir, not a.check)
    ak = app_key(a.key_dir, not a.check)
    fork = json.loads(FORK_JSON.read_text(encoding="utf-8"))
    uk_text = UPDATE_KEYS.read_text(encoding="utf-8-sig")
    uk = json.loads(uk_text)
    upstream_id = fork.get("upstream_feed_key_id") or "5d1bc23abbeffd0d"
    upstream = [k for k in uk["keys"] if k["key_id"] == upstream_id]
    if not upstream:
        raise SystemExit("update_keys.json no longer holds upstream's feed key %s: restore it from git before running this" % upstream_id)
    want_keys = [{"alg": fk["alg"], "key_id": fk["key_id"], "public": fk["public"]}, upstream[0]]
    problems = []
    if uk["keys"] != want_keys:
        problems.append("update_keys.json keys are not [fork %s, upstream %s]" % (fk["key_id"], upstream_id))
    if uk.get("app_minisign_public") != ak:
        problems.append("update_keys.json app_minisign_public is not the fork's app key")
    with open(TAURI_CONF, encoding="utf-8", newline="") as fh:   # newline="": the file keeps its CRLF line endings
        tc_text = fh.read()
    if json.loads(tc_text)["plugins"]["updater"]["pubkey"] != ak:
        problems.append("tauri.conf.json plugins.updater.pubkey is not the fork's app key")
    if fork.get("feed_key_id") != fk["key_id"] or fork.get("upstream_feed_key_id") != upstream_id:
        problems.append("tools/fork/fork.json feed_key_id / upstream_feed_key_id are not set")
    if a.check:
        for p in problems:
            print("TODO " + p)
        print("KEYS OK: the tree carries feed key %s (+ upstream %s) and the fork's app key" % (fk["key_id"], upstream_id) if not problems else "KEYS NOT APPLIED")
        return 1 if problems else 0
    uk["keys"] = want_keys
    uk["app_minisign_public"] = ak
    UPDATE_KEYS.write_text(json.dumps(uk, indent=2) + "\n", encoding="utf-8", newline="")
    TAURI_CONF.write_text(set_tauri_pubkey(tc_text, ak), encoding="utf-8", newline="")
    fork["feed_key_id"] = fk["key_id"]
    fork["upstream_feed_key_id"] = upstream_id
    FORK_JSON.write_text(json.dumps(fork, indent=1) + "\n", encoding="utf-8", newline="")
    print("feed key %s and the fork's app key are in the tree (upstream's feed key %s stays trusted)." % (fk["key_id"], upstream_id))
    print("Commit terminal/strata_control/update_keys.json, app/desktop/src-tauri/tauri.conf.json and tools/fork/fork.json.")
    print("Back up %s now, and keep it out of git." % a.key_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
