#!/bin/bash
# Publish site/ to the gh-pages branch, which GitHub Pages serves (Settings > Pages > Deploy from a
# branch > gh-pages, / (root)). The site's source lives on the `website` branch (not main): edits are pushed
# there directly, no pull request. The site is copied as is, plus the two images it shares with the code
# (docs/legion.png and web/legion.svg) and the Models page's tables filled in from README.md, all three read
# from the remote's main at publish time, and a .nojekyll file; site/tools, this script and the README stay out.
#
#   site/publish.sh                 commit the site on top of gh-pages (or as its first commit) and push it
#   site/publish.sh --no-push       make the commit only, and print it
#   site/publish.sh --out DIR       only write the site to DIR, to preview it (python3 -m http.server -d DIR)
#   site/publish.sh --out DIR --sample   the same with a Benchmarks page made of sample files (never published)
#   site/publish.sh --check         build the whole site into a temporary directory and run every check
#                                   (posts, tags, charts, privacy of every page), then delete it; no publish;
#                                   first blog.py --self-test (the chart kinds, on blog/_template.md)
#   options: --remote NAME (default origin), --branch NAME (default gh-pages),
#            --main REF (where README.md and the images come from; default: the remote's main, fetched)
#
# Each publish is one new commit on gh-pages whose tree is exactly the site, so it never needs a force push.
set -euo pipefail

remote=origin branch=gh-pages out="" push=1 main="" check=0 sample=0
while [ $# -gt 0 ]; do
    case "$1" in
        --out) out=$2; shift 2 ;;
        --remote) remote=$2; shift 2 ;;
        --branch) branch=$2; shift 2 ;;
        --main) main=$2; shift 2 ;;
        --no-push) push=0; shift ;;
        --check) check=1; shift ;;
        --sample) sample=1; shift ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "publish.sh: unknown option $1" >&2; exit 2 ;;
    esac
done

if [ "$sample" = 1 ] && { [ -z "$out" ] || [ "$check" = 1 ]; }; then
    echo "publish.sh: --sample is only for a preview, with --out DIR" >&2; exit 2
fi

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
site=$repo/site

# README.md, docs/legion.png and web/legion.svg come from main, where the code and its README live.
if [ -z "$main" ]; then
    git -C "$repo" fetch -q "$remote" main
    main=$(git -C "$repo" rev-parse FETCH_HEAD)
fi
from_main=$(mktemp -d)
tmp=""
finish() { # the Benchmarks page's warnings once more as the last thing on the screen, then tidy up
    if [ -s "$from_main/warnings" ]; then
        printf '\n' >&2
        cat "$from_main/warnings" >&2
    fi
    rm -rf "$from_main" ${tmp:+"$tmp"}
}
trap finish EXIT
for f in README.md docs/legion.png web/legion.svg; do
    mkdir -p "$from_main/$(dirname "$f")"
    git -C "$repo" show "$main:$f" > "$from_main/$f"
done

# The results people submitted, for the Benchmarks page (none yet: no page and no menu entry).
mkdir "$from_main/benchmarks"
if git -C "$repo" cat-file -e "$main:benchmarks" 2>/dev/null; then
    if ! git -C "$repo" archive "$main" benchmarks | tar -x -C "$from_main"; then
        [ "$check" = 0 ] || exit 1
        echo "publish.sh: WARNING: benchmarks/ on main cannot be read, so the site has NO Benchmarks page now" >> "$from_main/warnings"
        rm -rf "$from_main/benchmarks"
    fi
fi

stage() { # stage <dir>: the published tree
    local dir=$1
    mkdir -p "$dir"
    (cd "$site" && find . -path ./tools -prune -o -type f ! -name publish.sh ! -name README.md -print) |
        while read -r f; do mkdir -p "$dir/$(dirname "$f")"; cp "$site/$f" "$dir/$f"; done
    # The Models page's benchmark tables come from the README's at publish time.
    python3 "$site/tools/readme_tables.py" "$from_main/README.md" "$site/models.html" > "$dir/models.html"
    # The blog from blog/*.md: the posts, both post lists, the tag pages and feed.xml (fails on any error).
    python3 "$site/tools/blog.py" "$dir"
    # The home page's contributors strip, from the GitHub API (keeps only its Contribute link if that fails).
    [ "$check" = 1 ] || python3 "$site/tools/contributors.py" "$dir/index.html" || true
    # The Benchmarks pages, and their menu entry on every page. What people sent in never stops the rest of the
    # site: a bad file is left out, and if nothing works the site goes out without the page. --check does fail.
    if [ "$sample" = 1 ]; then
        python3 "$site/tools/benchmarks.py" --sample "$dir"
    elif [ "$check" = 1 ]; then
        python3 "$site/tools/benchmarks.py" --strict "$from_main/benchmarks" "$dir" "$repo" "$main"
    elif ! python3 "$site/tools/benchmarks.py" ${out:+--preview} "$from_main/benchmarks" "$dir" "$repo" "$main" \
        2>> "$from_main/warnings"; then
        rm -rf "$dir/benchmarks"
        echo "publish.sh: WARNING: the Benchmarks page failed, so the site has NO Benchmarks page now" >> "$from_main/warnings"
    fi
    cp "$from_main/docs/legion.png" "$dir/assets/legion.png"
    cp "$from_main/web/legion.svg" "$dir/assets/legion.svg"
    # Every page's official address, and sitemap.xml for search engines.
    python3 "$site/tools/sitemap.py" "$dir"
    touch "$dir/.nojekyll"
    # No host names, addresses or local paths on any page.
    python3 "$site/tools/blog.py" --check-tree "$dir"
}

if [ "$check" = 1 ]; then
    python3 "$site/tools/blog.py" --self-test "$site"
    python3 "$site/tools/benchmarks.py" --self-test
    tmp=$(mktemp -d)
    stage "$tmp/site"
    echo "check passed: the site builds and every check holds (nothing published)"
    exit 0
fi

if [ -n "$out" ]; then
    # A preview goes to a new or empty directory, or one an earlier preview wrote (it is emptied, so pages
    # removed from site/ go too), and never inside site/, which stage() copies from.
    mkdir -p "$out"
    out=$(cd "$out" && pwd -P)
    case "$out/" in "$(cd "$site" && pwd -P)/"*)
        echo "publish.sh: --out must be outside $site" >&2; exit 2 ;;
    esac
    if [ -n "$(ls -A "$out")" ]; then
        if [ ! -e "$out/.legion-site-preview" ]; then
            echo "publish.sh: $out is not empty and not an earlier preview; give a new directory" >&2; exit 2
        fi
        find "$out" -mindepth 1 -delete
    fi
    stage "$out"
    touch "$out/.legion-site-preview"
    echo "site written to $out"
    exit 0
fi

tmp=$(mktemp -d)
stage "$tmp/site"

cd "$repo"
gitdir=$(git rev-parse --absolute-git-dir)
src=$(git rev-parse --short HEAD)
parent=""
# ls-remote --exit-code: 0 = the branch exists, 2 = it does not (first publish); anything else is a failed
# lookup, and committing then would start a new history instead of building on the published one.
status=0
git ls-remote --exit-code --heads "$remote" "$branch" >/dev/null || status=$?
case $status in
    0) git fetch -q "$remote" "$branch"; parent=$(git rev-parse FETCH_HEAD) ;;
    2) ;;
    *) echo "publish.sh: could not read $branch from $remote (ls-remote exit $status)" >&2; exit 1 ;;
esac

tree=$(cd "$tmp/site" && export GIT_INDEX_FILE=$tmp/index &&
    git --git-dir="$gitdir" --work-tree=. add -A -f . && git --git-dir="$gitdir" write-tree)

if [ -n "$parent" ] && [ "$(git rev-parse "$parent^{tree}")" = "$tree" ]; then
    echo "gh-pages already has this site ($src); nothing to publish"
    exit 0
fi

commit=$(git commit-tree "$tree" ${parent:+-p "$parent"} -m "Publish the website from $src (main $(git rev-parse --short "$main"))")
echo "site commit $commit (from $src)"
if [ "$push" = 1 ]; then
    git push "$remote" "$commit:refs/heads/$branch"
fi
