#!/bin/bash
# Run once on the NOTS login node: installs the Claude Code binary into ~/.local/bin (no Node.js needed).
# Light work, fine on a login node. Sign-in happens later, inside the first session.
set -euo pipefail
curl -fsSL https://claude.ai/install.sh | bash
grep -q '.local/bin' ~/.bashrc || echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
"$HOME/.local/bin/claude" --version
