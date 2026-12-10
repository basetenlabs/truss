#!/usr/bin/env bash
set -e

uv sync --locked
uv run --locked pre-commit install
git lfs install
