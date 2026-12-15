# `zvm` — Optional Zig + ZLS Version Manager

Both `neutrino` and `tau` include a `.zvm` file at the repository root containing `0.17.1`. It is **completely optional** — any standard Zig `0.17.1` installation on `PATH` works identically.

`zvm` is a single self-contained POSIX `/bin/sh` script that installs Zig toolchains alongside their matching `zls` release, switches defaults, and auto-selects the pinned version whenever a `.zvm` file is found walking up from `$PWD`.

## Usage

```sh
zvm install 0.17.1    # download Zig 0.17.1 + clone & build matching zls
zvm use 0.17.1        # set default (links $ZVM_HOME/bin/{zig,zls} -> zvm)
zvm pin 0.17.1        # write ./.zvm for this directory and subdirectories
zvm ls                # list installed versions & active pin
zvm current           # print effective Zig version in $PWD
```

Install by saving the script below as `~/.local/bin/zvm` (`chmod +x ~/.local/bin/zvm`), adding `$ZVM_HOME/bin` (default `~/.app/zig/bin`) to `PATH`, and running `zvm install 0.17.1 && zvm use 0.17.1`.

## Script (`zvm`)

<details>
<summary>Show POSIX <code>/bin/sh</code> script</summary>

```sh
#!/bin/sh
# zvm — install zig toolchains, pick the default one, pin one per directory.
#
#   zvm                 pick the default interactively (fzf)
#   zvm use <ver>       make <ver> the default; "0.17" picks the newest 0.17.x
#   zvm pin [<ver>]     pin <ver> for this directory and below (writes ./.zvm)
#   zvm install <ver>   download zig <ver>, then clone and build its zls
#   zvm ls              list installed versions and their zls
#   zvm current         print the zig version in effect in this directory
set -eu

root=${ZVM_HOME:-$HOME/.app/zig}
zls_upstream=https://github.com/zigtools/zls
zig_index=https://ziglang.org/download/index.json

say() { printf 'zvm: %s\n' "$*" >&2; }
die() { say "$*"; exit 1; }
usage() { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; }

versions() {
    for d in "$root"/versions/*/; do
        if [ -x "${d}zig/zig" ]; then
            d=${d%/}
            printf '%s\n' "${d##*/}"
        fi
    done | sort -V
}

match() {
    if [ -x "$root/versions/$1/zig/zig" ]; then
        printf '%s\n' "$1"
    else
        versions | awk -v w="$1" 'index($1, w ".") == 1' | tail -1
    fi
}

default_version() {
    [ -L "$root/current/zig" ] || return 0
    target=$(readlink "$root/current/zig")
    target=${target%/zig}
    printf '%s\n' "${target##*/}"
}

find_pin() {
    pin=${ZVM_VERSION:-}
    pin_src='$ZVM_VERSION'
    [ -z "$pin" ] || return 0
    dir=$PWD
    while :; do
        if [ -f "$dir/.zvm" ]; then
            read -r pin <"$dir/.zvm" || true
            pin_src=$dir/.zvm
            return 0
        fi
        [ -n "$dir" ] || return 0
        dir=${dir%/*}
    done
}

effective() {
    find_pin
    if [ -n "$pin" ]; then
        ver=$(match "$pin")
        [ -n "$ver" ] || die "zig $pin (pinned by $pin_src) is not installed — run: zvm install $pin"
    else
        ver=$(default_version)
        [ -n "$ver" ] || die "no default zig version — run: zvm use <ver>"
    fi
}

launch() {
    effective
    case "$1" in
        zig) exe=$root/versions/$ver/zig/zig ;;
        zls) exe=$root/versions/$ver/zls/zig-out/bin/zls ;;
    esac
    [ -x "$exe" ] || die "$1 is missing for zig $ver — run: zvm install $ver"
    shift
    exec "$exe" "$@"
}

case "${0##*/}" in
    zig|zls) launch "${0##*/}" "$@" ;;
esac

current() { effective; printf '%s\n' "$ver"; }

zls_of() {
    [ -x "$root/versions/$1/zls/zig-out/bin/zls" ] || return 0
    git -C "$root/versions/$1/zls" describe --tags --exact-match 2>/dev/null || echo '?'
}

zls_tag() {
    git -C "$root/src/zls" tag -l "$1.*" | grep -E '^[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1
}

build_zls() {
    ver=$1
    minor=$(printf '%s\n' "$ver" | cut -d. -f1,2)
    src=$root/src/zls
    dst=$root/versions/$ver/zls

    if [ ! -d "$src/.git" ]; then
        say "cloning the zls source repo into $src"
        mkdir -p "$root/src"
        git clone --quiet "$zls_upstream" "$src"
    elif [ "${2:-}" = fetch ]; then
        git -C "$src" fetch --quiet --tags origin || say "could not refresh zls tags, using local tags"
    fi

    tag=$(zls_tag "$minor")
    if [ -z "$tag" ]; then
        git -C "$src" fetch --quiet --tags origin
        tag=$(zls_tag "$minor")
    fi
    [ -n "$tag" ] || die "zls has no $minor.x release for zig $ver"

    if [ ! -d "$dst" ]; then
        git -c advice.detachedHead=false clone --quiet --depth 1 \
            --branch "$tag" "file://$src" "$dst" 2>/dev/null ||
            die "could not clone zls $tag from $src"
    fi
    say "building zls $tag with zig $ver"
    (cd "$dst" && "$root/versions/$ver/zig/zig" build -Doptimize=ReleaseSafe)
    [ -x "$dst/zig-out/bin/zls" ] || die "zls build produced no binary in $dst"
}

installed() {
    v=$(match "$1")
    [ -n "$v" ] || die "zig $1 is not installed (have: $(versions | tr '\n' ' ')) — run: zvm install $1"
    printf '%s\n' "$v"
}

list() {
    def=$(default_version)
    find_pin
    pinned=
    if [ -n "$pin" ]; then pinned=$(match "$pin"); fi
    versions | while read -r v; do
        zls=$(zls_of "$v")
        mark=' '; note=
        if [ "$v" = "$def" ]; then mark='*'; fi
        if [ "$v" = "$pinned" ]; then note="   <- pinned by $pin_src"; fi
        printf '%s %-10s zls %-10s%s\n' "$mark" "$v" "${zls:-not built}" "$note"
    done
    if [ -n "$pin" ] && [ -z "$pinned" ]; then
        say "zig $pin is pinned by $pin_src but not installed — run: zvm install $pin"
    fi
}

use() {
    ver=$(installed "$1")
    [ -x "$root/versions/$ver/zls/zig-out/bin/zls" ] || build_zls "$ver"
    self=$(cd "$(dirname "$0")" && pwd)/${0##*/}
    mkdir -p "$root/current" "$root/bin"
    ln -sfn "../versions/$ver/zig" "$root/current/zig"
    ln -sfn "../versions/$ver/zls/zig-out/bin" "$root/current/zls"
    ln -sfn "$self" "$root/bin/zig"
    ln -sfn "$self" "$root/bin/zls"
    say "default is now zig $ver with zls $(zls_of "$ver")"
    find_pin
    if [ -n "$pin" ]; then say "note: this directory stays on zig $pin, pinned by $pin_src"; fi
    case ":$PATH:" in
        *":$root/bin:"*) ;;
        *) say "add $root/bin to PATH" ;;
    esac
}

pin_here() {
    ver=$(installed "$1")
    [ -x "$root/versions/$ver/zls/zig-out/bin/zls" ] || build_zls "$ver"
    printf '%s\n' "$1" >.zvm
    say "pinned zig $ver with zls $(zls_of "$ver") in $PWD/.zvm"
}

install() {
    ver=$1
    printf '%s\n' "$ver" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' ||
        die "install wants a full release version, e.g. 0.17.1 (got: $ver)"
    dst=$root/versions/$ver

    if [ -x "$dst/zig/zig" ]; then
        say "zig $ver is already installed"
    else
        arch=$(uname -m)
        if [ "$arch" = arm64 ]; then arch=aarch64; fi
        case "$(uname -s)" in
            Linux)  os=linux ;;
            Darwin) os=macos ;;
            *)      die "unsupported OS: $(uname -s)" ;;
        esac
        tarball=zig-$arch-$os-$ver.tar.xz
        tmp=$(mktemp -d "${TMPDIR:-/tmp}/zvm.XXXXXX")
        trap 'rm -rf "$tmp"' EXIT INT TERM

        curl -fsSL "$zig_index" -o "$tmp/index.json" || die "could not fetch $zig_index"
        url=$(sed -n "s|.*\"tarball\": \"\\(.*/$tarball\\)\".*|\\1|p" "$tmp/index.json")
        sum=$(grep -A1 "/$tarball\"" "$tmp/index.json" |
            sed -n 's/.*"shasum": "\([0-9a-f]*\)".*/\1/p')
        [ -n "$url" ] && [ -n "$sum" ] || die "no zig $ver release for $arch-$os"

        say "downloading $url"
        curl -fL --progress-bar "$url" -o "$tmp/$tarball" || die "download failed"
        if command -v sha256sum >/dev/null 2>&1; then
            got=$(sha256sum "$tmp/$tarball" | cut -d' ' -f1)
        else
            got=$(shasum -a 256 "$tmp/$tarball" | cut -d' ' -f1)
        fi
        [ "$got" = "$sum" ] || die "checksum mismatch for $tarball"

        mkdir -p "$tmp/zig"
        tar -xJf "$tmp/$tarball" -C "$tmp/zig" --strip-components=1
        [ -x "$tmp/zig/zig" ] || die "$tarball did not contain a zig binary"
        mkdir -p "$dst"
        mv "$tmp/zig" "$dst/zig"
        say "installed zig $ver"
    fi

    [ -x "$dst/zls/zig-out/bin/zls" ] || build_zls "$ver" fetch
    say "zig $ver is ready with zls $(zls_of "$ver") — run: zvm use $ver"
}

pick() {
    if ! command -v fzf >/dev/null 2>&1 || [ ! -t 0 ] || [ ! -t 1 ]; then
        list
        return
    fi
    choice=$(list | fzf --tac --no-multi --height='~40%' --layout=reverse \
        --border=rounded --border-label=' zvm ' --prompt='zig > ' \
        --header="enter: $2 (zls follows)   esc: cancel") || return 0
    "$1" "$(printf '%s\n' "$choice" | awk '{ print ($1 == "*") ? $2 : $1 }')"
}

case "${1:-pick}" in
    pick)      pick use 'set as default' ;;
    ls|list)   list ;;
    current)   current ;;
    use)       if [ $# -ge 2 ]; then use "$2"; else pick use 'set as default'; fi ;;
    pin)       if [ $# -ge 2 ]; then pin_here "$2"; else pick pin_here "pin for $PWD"; fi ;;
    install)   [ $# -eq 2 ] || { usage >&2; exit 2; }; install "$2" ;;
    -h|--help) usage ;;
    *)         usage >&2; exit 2 ;;
esac
```

</details>
