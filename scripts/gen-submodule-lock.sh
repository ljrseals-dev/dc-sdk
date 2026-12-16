#!/usr/bin/env bash
# Generate a manifest of declared submodules and their committed gitlink SHAs.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
[[ -f .gitmodules ]] || { echo "ERROR: .gitmodules is missing" >&2; exit 1; }

tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
missing=0
printf '# dc-sdk SUBMODULES.lock\n# path\turl\tgitlink_sha\tstatus\n' > "$tmp"

while IFS=' ' read -r key path; do
  [[ -n "${key:-}" && -n "${path:-}" ]] || continue
  name="${key#submodule.}"
  name="${name%.path}"
  url="$(git config -f .gitmodules --get "submodule.$name.url" || true)"
  [[ -n "$url" ]] || { echo "ERROR: missing URL for submodule $name" >&2; missing=1; url="MISSING_URL"; }
  entry="$(git ls-tree HEAD -- "$path")"
  sha=""
  if [[ "$entry" == "160000 commit "* ]]; then
    sha="$(printf '%s\n' "$entry" | awk '{print $3}')"
    status="PINNED"
  else
    sha="-"
    status="MISSING_GITLINK"
    printf 'ERROR: .gitmodules declares %s but HEAD has no gitlink at %s\n' "$name" "$path" >&2
    missing=1
  fi
  printf '%s\t%s\t%s\t%s\n' "$path" "$url" "$sha" "$status" >> "$tmp"
done < <(git config -f .gitmodules --get-regexp '^submodule\..*\.path$' || true)

if [[ "$(wc -l < "$tmp")" -le 2 ]]; then
  echo "ERROR: no submodules declared in .gitmodules" >&2
  missing=1
fi
mv "$tmp" SUBMODULES.lock
trap - EXIT
echo "wrote SUBMODULES.lock"
(( missing == 0 )) || exit 1
