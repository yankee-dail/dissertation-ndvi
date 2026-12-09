#!/usr/bin/env bash
# Коміт нових файлів рецензій IJC/EEET і злиття гілок у master.
# Запуск із кореня репозиторію:  bash commit_and_merge.sh
# Комітить ЛИШЕ перелічені файли; paper_*/ і DISSERTATION_REWRITE.md не чіпає.
set -euo pipefail

MAIN="master"
WORK="monograph-experiments"
RESULTS="ijc-review-experiments"
FILES=(README.md results/eeet_revision/example_maps.npz results/eeet_revision/poltava_dependence.json scripts/field_state_bootstrap.py)

cd "$(git rev-parse --show-toplevel)"

# 0. Не починати посеред незавершеного злиття
if [ -e .git/MERGE_HEAD ]; then
  echo "Є незавершене злиття (git merge --abort або завершіть його вручну)"; exit 1
fi

# 1. Коміт у робочу гілку
git checkout "$WORK"
git pull --ff-only origin "$WORK"
for f in "${FILES[@]}"; do
  [ -e "$f" ] || { echo "Немає файлу: $f"; exit 1; }
done
git add -f "${FILES[@]}"
if git diff --cached --quiet; then
  echo "Нового для коміту немає - пропускаю коміт"
else
  git commit -m "EEET review: README section, example maps, bootstrap with 1000 resamples"
  git push origin "$WORK"
fi

# 2. Злиття обох гілок у master
git fetch origin
git checkout "$MAIN"
git pull --ff-only origin "$MAIN"
for b in "$WORK" "$RESULTS"; do
  echo "== merge origin/$b -> $MAIN"
  if ! git merge --no-edit "origin/$b"; then
    echo "Конфлікт під час злиття $b. Розв'яжіть конфлікти, потім: git add <файли> && git commit, і запустіть скрипт ще раз."
    exit 1
  fi
done
git push origin "$MAIN"

echo
echo "Готово: $MAIN містить $WORK і $RESULTS."
git log --oneline -5
