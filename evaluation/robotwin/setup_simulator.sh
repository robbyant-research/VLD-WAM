#!/usr/bin/env bash
# Run inside a dedicated Python 3.10 environment, never the model environment.
set -euo pipefail
root=${1:?Usage: setup_simulator.sh /path/to/RoboTwin}
commit=bf44be51cf5717a5595ce59447f2cf5263d2aa95
if [[ ! -d "$root/.git" ]]; then
    git clone https://github.com/RoboTwin-Platform/RoboTwin.git "$root"
    git -C "$root" checkout "$commit"
fi
[[ $(git -C "$root" rev-parse HEAD) == "$commit" ]] || {
    echo "Expected RoboTwin $commit; refusing to change an existing checkout" >&2; exit 1;
}
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use dedicated Python 3.10"'
python -m pip install -r "$(dirname "${BASH_SOURCE[0]}")/requirements.txt"
# Match upstream mplib patch in the dedicated simulator environment.
python - <<'PY'
from pathlib import Path
import mplib.planner
p = Path(mplib.planner.__file__)
s = p.read_text()
old = 'if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:'
new = 'if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:'
if old not in s and new not in s:
    raise RuntimeError('Unknown mplib planner; patch must be reviewed')
p.write_text(s.replace(old, new))
PY
if [[ ! -d "$root/envs/curobo/.git" ]]; then
    git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git "$root/envs/curobo"
fi
[[ $(git -C "$root/envs/curobo" rev-parse HEAD) == d64c4b005459db10c5dd867d8b30a87d5bda9bdb ]] || {
    echo "Expected pinned cuRobo v0.7.8 source" >&2; exit 1;
}
# Evaluation locates RoboTwin through this editable checkout; keep it under envs/curobo.
python -m pip install --no-build-isolation -e "$root/envs/curobo"
echo 'Simulator installed. Extract the RoboTwin assets from README.md before evaluation.'
