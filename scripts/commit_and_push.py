"""Закоммитить текущие изменения и отправить историю в origin частями.

Скрипт нужен для случаев, когда GitHub обрывает один большой HTTP-push:
он коммитит рабочее дерево (если есть изменения) и последовательно двигает
удалённую ветку по коммитам небольшими пачками.

Запуск:
    python scripts/commit_and_push.py
    python scripts/commit_and_push.py --message "chore: update article"
    python scripts/commit_and_push.py --chunk-size 4 --remote origin --branch main
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MESSAGE = "chore: clean repository and update short article"


def git(args: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    command = [
        "git",
        "-C",
        str(ROOT),
        "-c",
        "safe.directory=*",
        "-c",
        "http.version=HTTP/1.1",
        *args,
    ]
    return subprocess.run(
        command,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )


def run_or_die(args: list[str], *, timeout: int = 300) -> str:
    result = git(args, timeout=timeout)
    if result.returncode != 0:
        print(result.stdout or "", flush=True)
        raise SystemExit(f"git {' '.join(args)} failed with {result.returncode}")
    return (result.stdout or "").strip()


def commit_worktree(message: str) -> bool:
    status = run_or_die(["status", "--porcelain"])
    if not status:
        print("working tree is clean; commit not needed", flush=True)
        return False
    run_or_die(["add", "-A"])
    staged = git(["diff", "--cached", "--quiet"])
    if staged.returncode == 0:
        print("nothing staged; commit not created", flush=True)
        return False
    result = git(["commit", "-m", message])
    if result.returncode != 0:
        print(result.stdout or "", flush=True)
        raise SystemExit(f"git commit failed with {result.returncode}")
    print((result.stdout or "").strip().splitlines()[0], flush=True)
    return True


def remote_head(remote: str, branch: str) -> str | None:
    result = git(["ls-remote", remote, f"refs/heads/{branch}"])
    if result.returncode != 0:
        print(result.stdout or "", flush=True)
        raise SystemExit("не удалось получить состояние remote")
    lines = [line for line in (result.stdout or "").splitlines() if line.strip()]
    if not lines:
        return None
    return lines[0].split()[0]


def push_commit(remote: str, branch: str, sha: str, *, retries: int = 3) -> bool:
    for attempt in range(1, retries + 1):
        result = git(
            ["push", remote, f"{sha}:refs/heads/{branch}"],
            timeout=600,
        )
        if result.returncode == 0:
            print(f"  pushed {sha[:8]}", flush=True)
            return True
        text = (result.stdout or "").strip()
        print(
            f"  push {sha[:8]} attempt {attempt}/{retries} failed: "
            f"{text.splitlines()[-1] if text else 'no output'}",
            flush=True,
        )
        time.sleep(2 * attempt)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--message", default=DEFAULT_MESSAGE)
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--skip-commit", action="store_true")
    args = parser.parse_args()

    if not args.skip_commit:
        commit_worktree(args.message)

    branch = run_or_die(["rev-parse", "--abbrev-ref", "HEAD"])
    if branch != args.branch:
        raise SystemExit(
            f"текущая ветка {branch!r}, ожидалась {args.branch!r}; "
            "переключитесь или укажите --branch"
        )

    local_head = run_or_die(["rev-parse", "HEAD"])
    remote_sha = remote_head(args.remote, args.branch)
    print(f"local HEAD:  {local_head}", flush=True)
    print(f"remote HEAD: {remote_sha or '(empty)'}", flush=True)

    if remote_sha == local_head:
        print("remote already up to date", flush=True)
        return

    if remote_sha:
        ancestor = git(["merge-base", "--is-ancestor", remote_sha, local_head])
        if ancestor.returncode != 0:
            raise SystemExit(
                "remote HEAD не является предком local HEAD; "
                "нужен force-push или ручное решение"
            )
        commits = run_or_die(
            ["rev-list", "--reverse", f"{remote_sha}..{local_head}"]
        ).splitlines()
    else:
        commits = run_or_die(["rev-list", "--reverse", local_head]).splitlines()

    print(f"commits to push: {len(commits)}", flush=True)
    if not commits:
        print("nothing to push", flush=True)
        return

    chunk_size = max(1, int(args.chunk_size))
    for start in range(0, len(commits), chunk_size):
        batch = commits[start : start + chunk_size]
        print(
            f"chunk {start // chunk_size + 1}: "
            f"{batch[0][:8]}..{batch[-1][:8]}",
            flush=True,
        )
        if not push_commit(args.remote, args.branch, batch[-1]):
            print("  chunk failed, trying commits one by one", flush=True)
            for sha in batch:
                if not push_commit(args.remote, args.branch, sha):
                    raise SystemExit(f"не удалось отправить коммит {sha}")

    final = git(
        ["push", "-u", args.remote, f"HEAD:refs/heads/{args.branch}"],
        timeout=600,
    )
    if final.returncode != 0:
        print(final.stdout or "", flush=True)
        raise SystemExit(f"final push failed with {final.returncode}")
    print((final.stdout or "").strip() or "final push ok", flush=True)
    print(f"done: {args.remote}/{args.branch} -> {local_head}", flush=True)


if __name__ == "__main__":
    main()
