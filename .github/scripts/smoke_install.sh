#!/usr/bin/env bash
# Workspace-owned install epilogue for the reusable Smoke Tests workflow
# (PyAutoHeart/.github/workflows/smoke-tests.yml). Runs with cwd at the
# checkout root (the dependency chain is cloned beside `workspace/`) and
# receives PYTHON_VERSION. Everything that differs per workspace lives
# here; the ceremony lives in the reusable workflow.
set -e

# One command for the whole chain. pip then builds each library once, and every
# requirement on a PyAuto library resolves to the checkout beside this one. A
# second command with only the [optional] libraries could replace autonerves with
# the PyPI release, and needed a forced reinstall of the local one after it.
pip install ./PyAutoNerves ./PyAutoFit "./PyAutoArray[optional]" "./PyAutoGalaxy[optional]"
# NOTE: no jax pin here, deliberately. One lived on this line until it was
# found to be vestigial: autolens_workspace_test#82 added
# `jax<0.7 jaxlib<0.7` solely to keep `tensorflow-probability==0.25.0`
# importable, and autolens_workspace_test#184 removed that
# dependency when the stack moved to tfp-nightly (itself since dropped,
# PyAutoArray#694). jax's supported range is
# owned by autonerves' base dependencies (jax>=0.12.0,<0.13, PyAutoNerves#215)
# and is installed by the line above -- do not restate it here, it drifts.
# The assertion at the end of this script checks the resolved version.
#
# NOTE: tensorflow-probability is no longer a dependency at all. The JAX
# Matern-kernel path's modified-Bessel `bessel_kve` is vendored in PyAutoArray
# (autoarray/inversion/regularization/bessel.py, PyAutoArray#694), replacing
# the former `tfp-nightly` pin. Do NOT `pip install tensorflow-probability`
# here: the stable 0.25.0 release crashes at import under modern JAX
# (`jax.interpreters.xla.pytype_aval_mappings` was removed) and nothing needs it.

# Assert the resolved jax rather than inferring it from a green smoke run. This
# install previously landed on a supported jax only because a
# second pip command happened to undo a pin made by the first -- correct by line
# ordering, not by constraint. A wrong version now fails loudly at install time
# instead of silently dropping the smoke suite onto an unsupported jax.
python - <<'JAXCHECK'
import jax

major, minor = (int(part) for part in jax.__version__.split(".")[:2])
assert (0, 12) <= (major, minor) < (0, 13), (
    f"resolved jax {jax.__version__} is outside autonerves' supported range "
    "(>=0.12.0,<0.13)"
)
print(f"resolved jax {jax.__version__}")
JAXCHECK
