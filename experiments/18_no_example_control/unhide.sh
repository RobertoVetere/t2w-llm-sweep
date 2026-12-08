#!/bin/sh
set -e
mv /home/claude/.vault_a /home/claude/t2w-llm-sweep
[ ! -d /home/claude/.vault_b ] || mv /home/claude/.vault_b /home/claude/repos
echo restored
