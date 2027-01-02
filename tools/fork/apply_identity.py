#!/usr/bin/env python3
"""Point the places a user's Strata reads its updates from at the fork's GitHub releases (tools/fork/fork.json), not upstream's.

    python -I tools/fork/apply_identity.py            # rewrite (idempotent)
    python -I tools/fork/apply_identity.py --check    # exit 1 and list what still names upstream's home; writes nothing

What it changes, and nothing else:
  - the update feed default (terminal/strata_cli/update_cmd.py), and a remembered upstream feed is moved to the fork's on the next update;
  - the one-line installers' feed (tools/packaging/install.ps1, install.sh) and make_local_feed.py's copy of it;
  - the desktop app's updater endpoint (app/desktop/src-tauri/tauri.conf.json);
  - the release pages, release API and release-tag links the app and Control show (the tag links get the fork's tag suffix);
  - the git remote a native (checkout) install may update from (app/host/server/native-control.mjs);
  - the tests that pin those addresses.
URLs of files that really are upstream's (carried drafters and dsv41 packages, the old prebuilt zips of setup.py) are left alone.
The signing keys are a separate step: tools/fork/fork_keys.py.  Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CFG = json.loads((REPO / "tools" / "fork" / "fork.json").read_text(encoding="utf-8"))

#: files whose upstream release URLs are the fork's home (a plain replacement of the release address)
RELEASE_URL_FILES = [
    "terminal/strata_cli/update_cmd.py",
    "tools/packaging/install.ps1",
    "tools/packaging/install.sh",
    "tools/packaging/make_local_feed.py",
    "app/desktop/src-tauri/tauri.conf.json",
    "app/host/server/updates.mjs",
    "app/host/server/engine-library.mjs",
    "app/host/server/app-update-failure.mjs",
    "app/host/server/bundled-engine.mjs",
    "app/host/server/update-review.mjs",
    "app/host/src/components/AppUpdateReview.tsx",
    "terminal/strata_control/engine_component.py",
    "terminal/tests/terminal/test_net_install_sh.py",
    "terminal/tests/terminal/test_feed_aarch64.py",
    "terminal/tests/terminal/test_release_config.py",
    "terminal/tests/terminal/test_engine_component.py",
    "terminal/tests/terminal/test_drafting_tuned.py",   # its default_feed() test expects the project's own feed
    "app/host/tests/updates.test.mjs",
    "app/host/tests/update-review.test.mjs",
    "app/host/tests/bundled-engine.test.mjs",
]
#: test_net_install_sh.py: the list of OLD one-liners docs must not use stays upstream's, and so does the README's Linux / Mac line (install.sh): the fork
#: builds no Linux or Mac Control, so a Linux or Mac PC installs upstream's Strata.  Only the Windows line (install.ps1) is the fork's.
KEEP_LINES = re.compile(r"^\s*(OLD = \(|\"curl -fsSLO |\"irm https://github\.com/Niko1221/Strata/releases/latest/download/install\.ps1 \| iex\"\)"
                        r"|self\.assertIn\(\"curl -fsSL --connect-timeout 15 --max-time 120 https://github\.com/Niko1221/Strata/releases/latest/download/install\.sh )")


def edits(up: str, fork: str, suffix: str) -> list[tuple[str, str, str]]:
    """(file, old, new) special cases, applied after the plain replacements.  Every `new` contains its own marker, so a second run finds nothing to do."""
    fork_re = re.escape(fork).replace("/", r"\/")
    up_re = re.escape(up).replace("/", r"\/")
    up_feed = "https://github.com/%s/releases/latest/download/" % up
    return [
        # a remembered upstream feed (a PC that used upstream before this Control) moves to the fork's feed
        ("terminal/strata_cli/update_cmd.py",
         '    if remembered == DEFAULT_FEED:                    # the common feed remembered from before: a Linux ARM64 machine reads its own file\n',
         '    if remembered in UPSTREAM_FEEDS:                  # fork: a feed remembered from upstream\'s releases moves to this fork\'s\n'
         '        remembered = DEFAULT_FEED\n'
         '    if remembered == DEFAULT_FEED:                    # the common feed remembered from before: a Linux ARM64 machine reads its own file\n'),
        ("terminal/strata_cli/update_cmd.py",
         'ENV_FEED = "STRATA_UPDATE_FEED"\n',
         '#: fork: upstream\'s feeds; a remembered one is replaced by DEFAULT_FEED (tools/fork/apply_identity.py)\n'
         'UPSTREAM_FEEDS = ("%sstrata-feed.json", "%sstrata-feed-linux-aarch64.json")\n'
         'ENV_FEED = "STRATA_UPDATE_FEED"\n' % (up_feed, up_feed)),
        # a native checkout updates from the fork's remote
        ("app/host/server/native-control.mjs", "github\\.com\\/%s(?:\\.git)?" % up_re, "github\\.com\\/%s(?:\\.git)?" % fork_re),
        # the README's Windows one-liner installs the fork (Linux / Mac keep upstream's line, see KEEP_LINES)
        ("README.md",
         "irm -TimeoutSec 120 https://github.com/%s/releases/latest/download/install.ps1 | iex" % up,
         "irm -TimeoutSec 120 https://github.com/%s/releases/latest/download/install.ps1 | iex" % fork),
        # release-tag links carry the fork's tag suffix
        ("app/host/server/update-review.mjs",
         "releases/tag/v' + target.replace(/^v/, '') : null,",
         "releases/tag/v' + target.replace(/^v/, '') + '%s' : null," % suffix),
        ("app/host/src/components/AppUpdateReview.tsx",
         "releases/tag/v' + review.target.replace(/^v/, '') : '';",
         "releases/tag/v' + review.target.replace(/^v/, '') + '%s' : '';" % suffix),
        ("app/host/tests/update-review.test.mjs",
         "releases/tag/v1.2.3');",
         "releases/tag/v1.2.3%s');" % suffix),
        # the checkout-mode release list accepts the fork's tags (v0.2.48-Fox)
        ("app/host/server/updates.mjs",
         r"const match = /^v?(\d+)\.(\d+)\.(\d+)(?:\+[\w.-]+)?$/.exec(value ?? '');",
         r"const match = /^v?(\d+)\.(\d+)\.(\d+)(?:-[A-Za-z][\w.]*)?(?:\+[\w.-]+)?$/.exec(value ?? '');   // fork tags: v0.2.48-Fox"),
    ]


def apply(check: bool) -> list[str]:
    up, fork, suffix = CFG["upstream_repo"], CFG["repo"], CFG["tag_suffix"]
    pairs = [("https://github.com/%s/releases" % up, "https://github.com/%s/releases" % fork),
             ("https://api.github.com/repos/%s/releases" % up, "https://api.github.com/repos/%s/releases" % fork),
             ("GitHub Releases of %s" % up, "GitHub Releases of %s" % fork),
             ("latest GitHub release of %s" % up, "latest GitHub release of %s" % fork)]
    todo = []
    texts = {}

    def load(rel):
        if rel not in texts:
            with open(REPO / rel, encoding="utf-8", newline="") as fh:     # newline="": keep the file's own line endings
                raw = fh.read()
            texts[rel] = [raw, raw.replace("\r\n", "\n"), "\r\n" if "\r\n" in raw else "\n"]
        return texts[rel]

    for rel in RELEASE_URL_FILES:
        t = load(rel)
        lines = t[1].split("\n")
        out = []
        for ln in lines:
            if rel.endswith("test_net_install_sh.py") and KEEP_LINES.match(ln):
                out.append(ln)
                continue
            new = ln
            for a, b in pairs:
                if a in new and not (rel.endswith("update_cmd.py") and "UPSTREAM_FEEDS" in new):
                    new = new.replace(a, b)
            if new != ln:
                todo.append("%s: %s" % (rel, ln.strip()[:120]))
            out.append(new)
        t[1] = "\n".join(out)
    for rel, old, new in edits(up, fork, suffix):
        t = load(rel)
        if new in t[1]:
            continue
        if old not in t[1]:
            todo.append("%s: MISSING anchor %r (the file changed upstream: update tools/fork/apply_identity.py)" % (rel, old[:80]))
            continue
        t[1] = t[1].replace(old, new, 1)
        todo.append("%s: %s" % (rel, new.strip().splitlines()[0][:120]))
    if not check:
        for rel, (raw, text, nl) in texts.items():
            new_raw = text.replace("\n", nl)
            if new_raw != raw:
                (REPO / rel).write_text(new_raw, encoding="utf-8", newline="")
    return todo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="list what still needs changing; write nothing")
    a = ap.parse_args(argv)
    todo = apply(a.check)
    missing = [t for t in todo if "MISSING anchor" in t]
    for t in todo:
        print(("TODO " if a.check else "changed ") + t)
    if a.check:
        print("IDENTITY OK: every update address is the fork's (%s)" % CFG["repo"] if not todo else "IDENTITY NOT APPLIED: %d place(s)" % len(todo))
        return 1 if todo else 0
    if missing:
        print("IDENTITY INCOMPLETE: %d anchor(s) not found" % len(missing))
        return 1
    print("identity applied (%d change(s)); run it again with --check" % len(todo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
