#!/bin/bash
# -----------------------------------------------------------------------------
# Install the bencher.dev CLI.
#
# Uses the official install script. Set BENCHER_VERSION to pin a version;
# otherwise the latest release is installed.
#
# $HOME is shared between CSCS clusters of different architectures (x86_64 on
# Eiger, aarch64 on Daint), so the binary is installed into an arch-specific
# prefix (via CARGO_HOME) rather than ~/.cargo/bin.
# -----------------------------------------------------------------------------

set -euo pipefail

BENCHER_PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/bencher/$(uname -m)"
export CARGO_HOME="$BENCHER_PREFIX"
export PATH="$BENCHER_PREFIX/bin:$PATH"

if ! bencher --version >/dev/null 2>&1; then
  mkdir -p "$BENCHER_PREFIX"
  curl --proto '=https' --tlsv1.2 -sSfL https://bencher.dev/download/install-cli.sh | sh -s -- --no-modify-path
fi

bencher --version
