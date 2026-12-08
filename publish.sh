#!/bin/bash
# One-time setup: puts this project on GitHub as Axiorz/football-slips (public), stores the
# football-data key as a private secret, switches on the hourly refresh and the public page.
# Your bet log (my-bets.json) and engine/.env are never uploaded: see .gitignore.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"

gh auth setup-git
if ! git remote get-url origin >/dev/null 2>&1; then
  gh repo create football-slips --public --source . --remote origin \
    --description "Football betting dashboard, refreshed hourly"
fi
grep '^FOOTBALL_DATA_TOKEN=' engine/.env | cut -d= -f2 | tr -d '\n' | gh secret set FOOTBALL_DATA_TOKEN
gh api -X POST repos/Axiorz/football-slips/pages -f build_type=workflow >/dev/null 2>&1 || true
git push -u origin main
echo
echo "Done. First refresh is starting. Page address:"
echo "  https://axiorz.github.io/football-slips/"
echo "Check progress with:  gh run list --limit 3"
