#!/usr/bin/env bash
groundmark_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
export TMPDIR="$groundmark_root/.cache/tmp"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$TMPDIR"
