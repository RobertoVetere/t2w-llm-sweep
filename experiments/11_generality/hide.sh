#!/bin/sh
# Aislamiento durante las ejecuciones de agentes: el repositorio y los datos pasan a una ruta oculta.
set -e
mv /home/claude/t2w-llm-sweep /home/claude/.vault_a
mv /home/claude/repos /home/claude/.vault_b
echo oculto
