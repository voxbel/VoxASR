#!/usr/bin/env bash
# The release a pushed tag makes, or why it makes none:
#
#     tools/image/release.sh <tag> <commit> <main>
#
# <tag> is vX.Y.Z, digits only; <commit> is the tagged commit and <main> the commit main points at, which must contain
# it. X.Y.Z must be voxasr-server's version, the one `voxasr --version` prints. Prints `version=X.Y.Z` and
# `tags=X.Y.Z X.Y`, with `latest` added when X.Y.Z is the highest vX.Y.Z tag in the repository, so a patch to an older
# line does not move it back; and `latest=true` or `latest=false` by the same rule, for the GitHub Release. Run at the repository's top level, with its tags fetched.
set -euo pipefail

usage="usage: release.sh <tag> <commit> <main>"
tag=${1:?$usage} commit=${2:?$usage} main=${3:?$usage}

if [[ ! $tag =~ ^v([0-9]+)\.([0-9]+)\.([0-9]+)$ ]]; then
  echo "$tag is not vX.Y.Z" >&2
  exit 1
fi
version=${tag#v}
minor=${BASH_REMATCH[1]}.${BASH_REMATCH[2]}

if ! git merge-base --is-ancestor "$commit" "$main"; then
  echo "$tag's commit $commit is not on main" >&2
  exit 1
fi

# voxasr-server's version as Cargo resolves it: its own, or the workspace's when it inherits.
crate=$(python3 -I -c '
import sys, tomllib
v = tomllib.load(open(sys.argv[1], "rb"))["package"]["version"]
if isinstance(v, dict) and v.get("workspace") is True:
    v = tomllib.load(open(sys.argv[2], "rb"))["workspace"]["package"]["version"]
print(v)' crates/server/Cargo.toml Cargo.toml)
if [ "$crate" != "$version" ]; then
  echo "$tag is not voxasr-server's version, $crate" >&2
  exit 1
fi

highest=$(git tag -l 'v*' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -n 1)
tags="$version $minor"
latest=false
if [ "$highest" = "$tag" ]; then
  tags="$tags latest"
  latest=true
fi
echo "version=$version"
echo "tags=$tags"
echo "latest=$latest"
