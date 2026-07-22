# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Conventional Commit message validation for local `commit-msg` hooks.
- Semantic Versioning parsing, precedence comparison, bump helpers, and doctor diagnostics.
- Keep a Changelog tracking with project-local changelog inspection in `aion doctor`.

## [0.1.0] - 2026-07-03

### Added

- Initial local Aion project baseline with CLI, GUI, tokenizer, training, generation,
  evaluation, OpenVINO, logging, and source-review documentation workflows.
- Sparse MoE model path with per-token active experts for local experimentation.
- Project-local Python runtime and quality gates for formatting, linting, typing, and tests.
