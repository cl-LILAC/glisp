# Agent Instructions (`cl-LILAC/glisp`)

`glisp` is the Generix Lisp shader processor and EGL library bundled with Generix desktop generations.

## Engineering Rules

1. **Work in a dedicated git worktree** on a feature branch; never edit directly on `main`.
2. Verify shader compilation, EGL builds (`x86_64` and `aarch64` compatibility), and Generix integration tests before merging.

## Generix Handbook (Required on Every Change)

Whenever you add, modify, refactor, or remove user-visible behavior, apps, commands, settings, keybindings, Lisp APIs, wire protocols, or host/OS tools:

1. Check drift in the sibling [`cl-LILAC/generix-handbook`](https://github.com/cl-LILAC/generix-handbook) checkout (`make drift`, `make drift-os`, `make drift-repo REPO=<repo>`, or `bin/lilac-handbook which ...`).
2. Update, add, refactor, or remove the affected chapters under `generix-handbook/pages/` (plus `covers`, typed refs, `command-lines.sexp`, and `INVESTIGATIONS.md` when applicable) following `generix-handbook/CONTRIBUTING.md`.
3. Verify with `make test lint` and `make check` (plus the relevant volume/integration tests). Only advance a chapter's `verified` commit after running its checks against that revision.

Use `make drift-repo REPO=glisp` (and `make companion-test`) in `../generix-handbook`.

## Post-Merge Generation Packaging

- Because `glisp` shims are bundled into Tier 1 Generix desktop generations, after merging changes to `main` and addressing Handbook drift, automatically prepare and preflight the next Herbarium desktop generation (`gen-NNN`) via `../lilac-os/scripts/lilac-release` and **ask for explicit operator confirmation before publishing**.
