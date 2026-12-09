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

# Test the binary in our own prefix explicitly: a bare `bencher` lookup could pick up
# a stale/foreign-arch binary elsewhere on PATH (and bash would cache that path).
if ! "$BENCHER_PREFIX/bin/bencher" --version >/dev/null 2>&1; then
  mkdir -p "$BENCHER_PREFIX"
  curl --proto '=https' --tlsv1.2 -sSfL https://bencher.dev/download/install-cli.sh | sh -s -- --no-modify-path
fi

hash -r
"$BENCHER_PREFIX/bin/bencher" --version
