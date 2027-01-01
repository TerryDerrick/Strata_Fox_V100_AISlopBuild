# Strata Fox releases

A Fox release is upstream Strata's release with the fork's changes, published from this repository's GitHub releases and signed with
the fork's own keys. It uses upstream's release tools (`tools/packaging/release/`) unchanged in behaviour, plus three small options
added for forks: a tag suffix, carried files from another repository, and the tag author.

| | Upstream v0.2.48 | Fox release |
| --- | --- | --- |
| Tag | `v0.2.48` | `v0.2.48-Fox` (a second build of the same upstream release: `engine_revision` 2 in `fork.json` gives `v0.2.48-Fox.2`) |
| App version | 0.2.48 | 0.2.48 (the tag suffix is only in the tag: the app, Control and the updaters compare numbers) |
| Engines and Control | 0.1.100 | 0.1.100.1, one part above upstream's, so the updater prefers the fork's builds |
| Built | every platform | on one Windows PC: the Windows installer, the Windows Control zip, and every Windows CUDA engine with a build script in the tree (strata-engine, q4-lite, ling32, nemochonk, glimmer, dsv41, hy4), cuda12 and cuda13 |
| Carried | | every other engine package, from upstream's release of the same version, by URL and SHA-256: Linux, Mac, AMD, Intel, aarch64, and Inkling (no Windows build script in the tree) |
| Not shipped | | the AppImage, the dmg, the Mac app and the Linux/Mac Control. Linux and Mac users use upstream Strata |
| Signed with | upstream's keys | the fork's feed key and app updater key. The fork also trusts upstream's feed key, because the carried packages are signed with it |

A Windows PC with a Fox install updates from this repository: the feed, the one-line installer and the app's updater endpoint all point
here (`tools/fork/apply_identity.py`). A PC that used upstream before moves to the fork's feed on its first update.

## Files

| File | What it does |
| --- | --- |
| `fork.json` | The fork's identity: repository, tag suffix, tag author, engine revision, key ids. |
| `apply_identity.py` | Points every update address at the fork. **Re-run it after each merge of upstream main**; `--check` verifies. |
| `fork_keys.py` | Makes the two signing keys once, outside the repository, and writes their public halves into the tree. |
| `release_fox.py` | The release driver: `prepare`, `doctor`, `plan`, `build`, `assemble`, `publish`. |

## One-time setup

1. **Tools on the release PC:**
   - Visual Studio 2022 Build Tools with the C++ workload (it brings CMake and Ninja)
   - CUDA **12.9 and 13.0** side by side. Upstream's engine script insists on exactly these releases; CUDA 13 builds compile on a V100 PC but cannot run there.
   - Python 3.10+ with the `py` launcher
   - Node.js, pnpm (or corepack), Rust (rustup), Git, 7-Zip
   - the GitHub CLI, logged in (`gh auth login`)
   - about 250 GB free disk space
2. **Keys.** From the repository root:

   ```
   python -I tools/fork/fork_keys.py --key-dir D:\StrataFoxKeys
   ```

   This makes `feed/feed-key.json` (Ed25519) and `tauri/strata-fox-updater.key` (minisign, no password). **Back the folder up and keep
   it out of git:** every installed copy trusts only these keys, and no later release can be signed without them. Commit the three
   files the script changes (`update_keys.json`, `tauri.conf.json`, `fork.json`).

## A release

```
python -I tools/fork/release_fox.py prepare
```

This bumps `engine/CMakeLists.txt` to 0.1.100.1 and fills `docs/data/release.json` for the Fox tag. It also runs
`tools/release_manifest.py --write/--check` and commits `release: v0.2.48-Fox`. Push it and merge it into `main`: the release commit
must be main's head. Then, on `main`:

```
python -I tools/fork/release_fox.py doctor   --key-dir D:\StrataFoxKeys
python -I tools/fork/release_fox.py plan     --key-dir D:\StrataFoxKeys
python -I tools/fork/release_fox.py build    --key-dir D:\StrataFoxKeys
python -I tools/fork/release_fox.py assemble --key-dir D:\StrataFoxKeys
python -I tools/fork/release_fox.py publish  --key-dir D:\StrataFoxKeys
```

- **`doctor`** lists anything missing: tools, exact CUDA releases, keys, identity, a clean tree at `origin/main`.
- **`plan`** does four things:
  - makes a detached release worktree in `../strata-fox-release/<tag>/src`;
  - runs the source gate;
  - downloads upstream's feeds for the same version;
  - writes `plan.json`: the carried rules, feed sequences above upstream's, the fork's key id, and `without: appimage, dmg, macapp`.
- **`build`** takes hours. It builds 14 engine packages, then the Control, then the installer. The installer build stages the
  Control, clones and builds the pinned Harness, runs `tauri build`, signs with the app key and checks the Harness inside the
  `setup.exe`.
  - Every step logs to `logs/<step>.log` and is skipped once done.
  - `--only ling32,control` runs part of the build; `--variants cuda12` limits the CUDA variants.
  - `--force <step>` repeats a step.
- **`assemble`** runs upstream's tools in order:
  1. `assemble_release.py --real` signs the packages and builds both feeds, `install-manifest.txt` and `SHA256SUMS.txt`.
  2. `check_release.py --heads` checks every carried URL on GitHub.
  3. `verify_control_keys.py`, then `finalize_assets.py`.
  4. It writes the release body (`release-body.md`) and fills in its download table.

  **Read the body before publishing.**
- **`publish`** runs upstream's `publish_github.py` stages:
  1. `check`;
  2. `git`, which tags the release commit on `main` (tag author from `fork.json`);
  3. `draft`, which creates a **draft** release;
  4. `upload`, with `strata-feed.json` last;
  5. `verify`.

  Nobody sees a draft.
- After reviewing the draft on GitHub, run `publish --flip`. It makes the draft public and the latest release, and verifies it again.

## After an upstream merge

1. Merge upstream `main`.
2. Run `python -I tools/fork/apply_identity.py` and commit any changes. If it reports a missing anchor, upstream changed one of those
   lines: update the script.
3. Run `python -I tools/fork/fork_keys.py --key-dir D:\StrataFoxKeys --check`.
4. Run `prepare` again. It refuses a tree that is not an upstream release (the release manifest must say `vX.Y.Z` with 3-part engine
   versions).

## What was tested before the first release

- Upstream's release tool tests: 44 of 44 pass, including new tests for the tag suffix, the tag author and carried files in another
  repository.
- A dry run on a non-release PC:
  - `prepare` passed: the manifest check is OK at 0.1.100.1.
  - `plan` ran against upstream's real v0.2.48 feeds: 99 upstream packages carried, sequences 175 and 167.
  - `assemble_release.py` and `check_release.py` ran with stand-in Windows packages and a test key: **CHECK RELEASE OK**.
- **Not run yet:** the real builds (`build`), the installer signing and `publish`. They need the release PC and the real keys.
