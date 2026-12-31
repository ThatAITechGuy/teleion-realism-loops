#!/usr/bin/env bash
# Needs only rustc. Builds the learned grader and runs its self-test.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p target
rustc --edition 2021 -C opt-level=3 --crate-type lib --crate-name teleion_core core/lib.rs -o target/libteleion_core.rlib
rustc --edition 2021 -C opt-level=3 --extern teleion_core=target/libteleion_core.rlib learner/main.rs -o target/grader
./target/grader --self-test
