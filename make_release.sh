#!/usr/bin/env bash
# Новий реліз на GitHub із гілки master; якщо репозиторій пов'язано з Zenodo,
# Zenodo створить нову версію архіву автоматично.
# Запуск:  bash make_release.sh            (тег за замовчуванням v1.7)
#          bash make_release.sh v1.8       (свій тег)
# Потрібен GitHub CLI: brew install gh && gh auth login
set -euo pipefail

TAG="${1:-v1.7}"
MAIN="master"

cd "$(git rev-parse --show-toplevel)"
command -v gh >/dev/null || { echo "Немає gh: brew install gh && gh auth login"; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "gh не авторизовано: gh auth login"; exit 1; }

git fetch origin --tags
if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
  echo "Тег $TAG уже існує. Наявні теги:"; git tag --sort=-v:refname | head -5
  echo "Запустіть із новим тегом: bash make_release.sh v1.8"; exit 1
fi

# реліз робимо лише з актуального master, без незакомічених змін у відстежуваних файлах
git checkout "$MAIN"
git pull --ff-only origin "$MAIN"
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "У відстежуваних файлах є незакомічені зміни - спершу закомітьте їх"; exit 1
fi

NOTES=$(cat <<'EOF'
Results and scripts added during the review of two manuscripts.

IJC (leakage-free evaluation of Sentinel-2 cloud gap reconstruction):
- constant-width conformal baseline (scripts/conformal_unnormalized.py; results/ijc_review/conformal_unnormalized/)
- UnCRtainTS: target rule x input frames x cloud mask (scripts/uncrtaints_protocol_factors.py; results/ijc_review/uncrtaints_factors/)
- official UnCRtainTS test script on america/106+132 and on 132 only (results/ijc_review/uncrtaints_official/)

EEET (calibrated uncertainty for daily crop monitoring):
- cluster bootstrap over patches and dates and the conditional miss rate for Poltava (scripts/field_state_bootstrap.py; results/eeet_revision/poltava_dependence.json, poltava_plot_series.npz)
- example reconstruction, error and interval maps (scripts/example_maps.py; results/eeet_revision/example_maps.npz)

Colab driver: colab/ijc_review_experiments.py (experiments A-D).
README maps every table and figure of both papers to its script and result files.
EOF
)

gh release create "$TAG" --target "$MAIN" --title "$TAG: results for the IJC and EEET reviews" --notes "$NOTES"
echo
echo "Реліз $TAG створено. Через кілька хвилин перевірте на zenodo.org нову версію архіву і її DOI."
