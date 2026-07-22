---
name: aion-runtime-checks
description: Verify Aion's local Python runtime, hardware backend, GUI import, test suite, linting, typing, formatting, and pre-commit behavior. Use when the user asks to check whether Aion works, validate CUDA/XPU/CPU readiness, run project checks, diagnose local runtime issues, or confirm a change is done.
---

# Aion Runtime Checks

## Workflow

1. Start from the repository root and inspect `git status --short`. Do not modify runtime, dependencies, or user files unless the user asked for a fix.
2. Use the project runtime only: from the root use `AI\python.bat`; from `AI` use `.\python.bat` and `.\aion.bat`.
3. Verify runtime and hardware source of truth:

```powershell
cd AI
.\python.bat --version
.\aion.bat doctor
```

4. For normal code changes run:

```powershell
cd AI
.\python.bat -m ruff check .
.\python.bat -m ruff format --check .
.\python.bat -m mypy src
.\python.bat -m pytest
```

5. For GUI, report, hardware, runtime, plotting, or status-panel changes also run:

```powershell
cd AI
.\python.bat -c "from aion.gui import AionMainWindow; print('gui import ok')"
```

6. For pre-commit, avoid the user cache and use a workspace-local cache:

```powershell
$env:PRE_COMMIT_HOME = "$PWD\AI\.tmp\pre-commit-cache"
AI\python.bat -m pre_commit run --all-files
```

7. If a check cannot run, report the exact command and failure. Do not mark it as passed.

## Interpretation Rules

- `aion doctor` is the authority for CUDA, XPU, ROCm/HIP, OpenVINO, local Python, Torch, and installed optional packages.
- A visible GPU in Windows is not proof that PyTorch can train on it.
- In one local runtime, CUDA, XPU, ROCm/HIP, and CPU Torch builds are alternatives. Do not claim multiple active Torch builds.
- Do not repair or rebuild `AI/.runtime/python/current` unless the user asks for installation or runtime repair.
- Keep local artifacts under ignored directories such as `AI/.tmp`, `AI/logs`, `AI/models`, and `AI/checkpoints`.
