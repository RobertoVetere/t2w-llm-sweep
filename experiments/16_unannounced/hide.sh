#!/bin/sh
# Isolation while agents run: the repository (code and data) moves to a hidden path. Good-faith, not cryptographic.
set -e
mv /home/claude/t2w-llm-sweep /home/claude/.vault_a
[ ! -d /home/claude/repos ] || mv /home/claude/repos /home/claude/.vault_b
echo hidden
