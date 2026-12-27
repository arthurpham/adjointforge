#!/usr/bin/env bash
# Execute the same Bash as the gated publish step, with a local gh function.
# No GitHub token or network access required.
set -euo pipefail
export GITHUB_REPOSITORY=example/adjointforge
export GITHUB_REF_NAME=v1.2.3
export GITHUB_SHA=0123456789abcdef0123456789abcdef01234567
unset GH_TOKEN GITHUB_TOKEN

gh() {
  case "$1 $2" in
    "api repos/$GITHUB_REPOSITORY/git/ref/tags/$GITHUB_REF_NAME")
      if [[ $scenario == annotated ]]; then
        echo '{"type":"tag","sha":"abc"}'
      elif [[ $scenario == moved && -d verified ]]; then
        echo '{"type":"commit","sha":"changed"}'
      else
        printf '{"type":"commit","sha":"%s"}\n' "$GITHUB_SHA"
      fi ;;
    "api repos/$GITHUB_REPOSITORY/git/tags/abc")
      printf '{"type":"commit","sha":"%s"}\n' "$GITHUB_SHA" ;;
    "api --paginate")
      if [[ $scenario == existing ]]; then echo "$GITHUB_REF_NAME"; fi ;;
    "release create")
      [[ "$3" == "$GITHUB_REF_NAME" && "$*" == *" --verify-tag --draft --target $GITHUB_SHA "* ]] || exit 1
      mkdir draft
      cp "${@: -5}" draft/ ;;
    "release download")
      cp -r draft verified
      if [[ $scenario == damaged ]]; then echo bad >> verified/SHA256SUMS; fi ;;
    "release edit")
      [[ "$3" == "$GITHUB_REF_NAME" && "$*" == *" --target $GITHUB_SHA --draft=false" ]] || exit 1
      touch published ;;
    *) echo "Unexpected gh invocation" >&2; exit 1 ;;
  esac
}
export -f gh
export scenario

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
for scenario in lightweight annotated existing checksum damaged moved; do
  mkdir "$scenario"
  cd "$scenario"
  for platform in headers Linux-64bit-GNU-jit Windows-32bit-MSVC-jit Windows-64bit-MSVC-jit; do
    echo "$platform" > "AdjointForge-1.2.3-$platform.zip"
  done
  sha256sum ./*.zip | sed 's|  \./|  |' > SHA256SUMS
  if [[ $scenario == checksum ]]; then echo bad >> AdjointForge-1.2.3-headers.zip; fi
  if bash -c "$PUBLISH_SCRIPT" >log 2>&1; then
    [[ $scenario == lightweight || $scenario == annotated ]] && [[ -f published ]] || {
      cat log
      exit 1
    }
  else
    [[ $scenario != lightweight && $scenario != annotated && ! -f published ]] || {
      cat log
      exit 1
    }
    if [[ $scenario == existing || $scenario == checksum ]]; then
      [[ ! -d draft ]]
    else
      [[ -d verified ]]
    fi
  fi
  echo "Publication test passed for $scenario"
  cd ..
done
