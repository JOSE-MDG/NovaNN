#!/usr/bin/env bash
# Format C/C++ and Python sources with clang-format and/or ruff.
# Mirrors the conventions of scripts/build-presets.sh and scripts/compile-presets.sh.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"
common::init
common::install_err_trap

# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
FORMATTER_MODE="auto"          # auto | clang-format | ruff
TYPES=()
ALL_C_CXX_H=0
ALL_PYTHON=0
CHECK=0
CLANG_FORMAT_BIN="clang-format"
RUFF_BIN="ruff"
EXCLUDE_DIRS=(build thirdParty .git .venv)
VERBOSE=0
DIRECTORY=""
NEEDS_FORMAT=0

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

have_binary() {
    local bin="$1"
    command -v "$bin" >/dev/null 2>&1
}

# Print one file per line matching $1 (type) under $2 (directory),
# skipping the default and user-supplied excluded directories.
collect_files() {
    local type="$1" dir="$2"
    local find_args=(-type f)
    local excl=()
    for e in "${EXCLUDE_DIRS[@]}"; do
        excl+=(-not -path "*/$e/*")
    done

    case "$type" in
        c)
            find "$dir" "${find_args[@]}" "${excl[@]}" -name '*.c' -print
            ;;
        cxx)
            find "$dir" "${find_args[@]}" "${excl[@]}" \
                \( -name '*.cpp' -o -name '*.cc' -o -name '*.cxx' -o -name '*.cu' -o -name '*.hip' \) -print
            ;;
        h)
            find "$dir" "${find_args[@]}" "${excl[@]}" \
                \( -name '*.h' -o -name '*.hh' -o -name '*.hpp' -o -name '*.hxx' \
                   -o -name '*.cuh' -o -name '*.hiph' \) -print
            ;;
        py)
            find "$dir" "${find_args[@]}" "${excl[@]}" -name '*.py' -print
            ;;
        *)
            die "unknown file type: $type"
            ;;
    esac
}

# Split a comma-separated or repeated --type value into the TYPES array.
parse_types() {
    local raw="$1"
    local IFS=$' ,\t\n'
    local t
    for t in $raw; do
        [[ -n "$t" ]] || continue
        case "$t" in
            c|cxx|h|py) TYPES+=("$t") ;;
            *) usage_error "invalid --type '$t' (expected c, cxx, h or py)" ;;
        esac
    done
}

usage() {
    cat <<EOF
${C_BOLD}Usage:${C_RESET} $0 [OPTIONS] [DIRECTORY]

Format C/C++ and/or Python source files with clang-format and/or ruff.

${C_BOLD}Arguments:${C_RESET}
  DIRECTORY         Directory to scan recursively (default: .)

${C_BOLD}Options:${C_RESET}
  -t, --type TYPE           File types to format: c, cxx, h, py.
                            Repeatable or comma-separated (e.g. -t c,cxx,h).
  --all-c-cxx-h-sources     Shortcut for --type c --type cxx --type h.
  --all-python-sources      Shortcut for --type py.
  -f, --formatter FMT       Single formatter: clang-format, ruff or auto.
                            Default: auto (detect by extension).
  --check                   Only verify; do not modify files.
  --clang-format-bin PATH   Path to the clang-format binary.
  --ruff-bin PATH           Path to the ruff binary.
  --exclude DIR             Directory to exclude (repeatable).
                            Default: build thirdParty .git .venv.
  -v, --verbose             Print per-file details.
  -h, --help                Show this help and exit.

${C_BOLD}Examples:${C_RESET}
  $0                                        Format everything under . (auto-detect).
  $0 --type c,cxx,h ./ncore                 Format C/C++ sources under ./ncore.
  $0 --all-c-cxx-h-sources ./ncore/include  Same as above.
  $0 --formatter ruff --type py ./nova      Format Python with ruff.
  $0 --all-c-cxx-h-sources --check          CI: fail if any file needs formatting.

${C_BOLD}Exit status:${C_RESET}
  0  all formatted (or nothing to do)
  1  execution failure
  2  usage error
  3  (--check) at least one file needs re-formatting
EOF
}

# -----------------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        -t|--type)
            [[ $# -ge 2 ]] || usage_error "option '$1' requires a value"
            shift
            parse_types "$1"
            ;;
        --all-c-cxx-h-sources) ALL_C_CXX_H=1 ;;
        --all-python-sources) ALL_PYTHON=1 ;;
        -f|--formatter)
            [[ $# -ge 2 ]] || usage_error "option '$1' requires a value"
            shift
            case "$1" in
                clang-format|ruff|auto) FORMATTER_MODE="$1" ;;
                *) usage_error "invalid --formatter '$1' (expected clang-format, ruff or auto)" ;;
            esac
            ;;
        --check) CHECK=1 ;;
        --clang-format-bin)
            [[ $# -ge 2 ]] || usage_error "option '$1' requires a value"
            shift
            CLANG_FORMAT_BIN="$1"
            ;;
        --ruff-bin)
            [[ $# -ge 2 ]] || usage_error "option '$1' requires a value"
            shift
            RUFF_BIN="$1"
            ;;
        --exclude)
            [[ $# -ge 2 ]] || usage_error "option '$1' requires a value"
            shift
            EXCLUDE_DIRS+=("$1")
            ;;
        -v|--verbose) VERBOSE=1 ;;
        -*) usage_error "unknown option: $1" ;;
        *)
            if [[ -n "$DIRECTORY" ]]; then
                usage_error "only one DIRECTORY is allowed (already set to '$DIRECTORY', got '$1')"
            fi
            DIRECTORY="$1"
            ;;
    esac
    shift
done

# -----------------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------------

# Resolve types.
if (( ALL_C_CXX_H )); then
    TYPES+=(c cxx h)
fi
if (( ALL_PYTHON )); then
    TYPES+=(py)
fi

# Deduplicate while preserving order.
if (( ${#TYPES[@]} > 0 )); then
    mapfile -t TYPES < <(printf '%s\n' "${TYPES[@]}" | awk '!seen[$0]++')
fi

if (( ${#TYPES[@]} == 0 )); then
    TYPES=(c cxx h py)
fi

DIRECTORY="${DIRECTORY:-.}"
if [[ ! -d "$DIRECTORY" ]]; then
    die "directory not found: $DIRECTORY"
fi

# -----------------------------------------------------------------------------
# Collect files per type
# -----------------------------------------------------------------------------

declare -A CFILES=()   # clang-format files
declare -A RFILES=()   # ruff files

for t in "${TYPES[@]}"; do
    while IFS= read -r f; do
        [[ -n "$f" ]] || continue
        case "$t" in
            c|cxx|h) CFILES["$f"]=1 ;;
            py)      RFILES["$f"]=1 ;;
        esac
    done < <(collect_files "$t" "$DIRECTORY")
done

CFILE_LIST=("${!CFILES[@]}")
RFILE_LIST=("${!RFILES[@]}")

# Sort for deterministic output. Guard against empty arrays: printf on an
# empty array prints a single blank line which mapfile would capture as an
# empty element.
if (( ${#CFILE_LIST[@]} > 0 )); then
    mapfile -t CFILE_LIST < <(printf '%s\n' "${CFILE_LIST[@]}" | sort)
else
    CFILE_LIST=()
fi
if (( ${#RFILE_LIST[@]} > 0 )); then
    mapfile -t RFILE_LIST < <(printf '%s\n' "${RFILE_LIST[@]}" | sort)
else
    RFILE_LIST=()
fi

TOTAL_FILES=$(( ${#CFILE_LIST[@]} + ${#RFILE_LIST[@]} ))

if (( TOTAL_FILES == 0 )); then
    printf '%sNo files to format under %s%s\n' "$C_YELLOW" "$DIRECTORY" "$C_RESET"
    exit 0
fi

# -----------------------------------------------------------------------------
# Verify binaries
# -----------------------------------------------------------------------------

case "$FORMATTER_MODE" in
    clang-format)
        have_binary "$CLANG_FORMAT_BIN" || die "clang-format not found: $CLANG_FORMAT_BIN (install it or pass --clang-format-bin)"
        ;;
    ruff)
        have_binary "$RUFF_BIN" || die "ruff not found: $RUFF_BIN (install it or pass --ruff-bin)"
        ;;
    auto)
        if (( ${#CFILE_LIST[@]} > 0 )); then
            have_binary "$CLANG_FORMAT_BIN" || die "clang-format not found: $CLANG_FORMAT_BIN (install it or pass --clang-format-bin)"
        fi
        if (( ${#RFILE_LIST[@]} > 0 )); then
            have_binary "$RUFF_BIN" || die "ruff not found: $RUFF_BIN (install it or pass --ruff-bin)"
        fi
        ;;
esac

# -----------------------------------------------------------------------------
# Format / check. Helpers return 0 for success, 1 for "needs formatting" in
# check mode, and 2 for an execution failure. Exit 2 is reserved for usage
# errors by scripts/lib/common.sh.
# -----------------------------------------------------------------------------

run_clang_format_write() {
    if (( ${#CFILE_LIST[@]} == 0 )); then return 0; fi
    if (( VERBOSE )); then
        printf '%s  clang-format -i (%d files)%s\n' "$C_DIM" "${#CFILE_LIST[@]}" "$C_RESET"
    fi
    local list rc=0
    list=$(mktemp) || return 1
    printf '%s\n' "${CFILE_LIST[@]}" >"$list"
    "$CLANG_FORMAT_BIN" -i --files="$list" >/dev/null 2>&1 || rc=$?
    rm -f "$list"
    (( rc == 0 )) || return 1
}

run_clang_format_check() {
    if (( ${#CFILE_LIST[@]} == 0 )); then return 0; fi
    local list rc=0 out
    list=$(mktemp) || return 2
    printf '%s\n' "${CFILE_LIST[@]}" >"$list"
    # --dry-run --Werror exits 1 when a file needs formatting and 0 when all
    # are clean. Replacement XML cannot be used: a pure insertion has
    # length='0' and would be missed.
    out=$("$CLANG_FORMAT_BIN" --dry-run --Werror --files="$list" 2>&1) || rc=$?
    rm -f "$list"
    if (( rc == 0 )); then return 0; fi
    if (( rc == 1 )); then
        # A broken formatter can also exit 1. Only clang-format's own
        # violation diagnostic proves the exit means "needs formatting".
        if ! printf '%s' "$out" | grep -q 'clang-format-violations'; then
            printf '%sERROR:%s clang-format failed with exit code %d\n' "$C_RED" "$C_RESET" "$rc" >&2
            return 2
        fi
        NEEDS_FORMAT=1
        if (( VERBOSE )); then
            local f
            while IFS= read -r f; do
                [[ -n "$f" ]] || continue
                printf '  %s⚠ needs formatting:%s %s\n' "$C_YELLOW" "$C_RESET" "$f"
            done < <(printf '%s\n' "$out" |
                awk -F: '/error: code should be clang-formatted/ { if (!seen[$1]++) print $1 }')
        fi
        return 1
    fi
    printf '%sERROR:%s clang-format failed with exit code %d\n' "$C_RED" "$C_RESET" "$rc" >&2
    return 2
}

run_ruff_write() {
    if (( ${#RFILE_LIST[@]} == 0 )); then return 0; fi
    if (( VERBOSE )); then
        printf '%s  ruff format (%d files)%s\n' "$C_DIM" "${#RFILE_LIST[@]}" "$C_RESET"
    fi
    "$RUFF_BIN" format "${RFILE_LIST[@]}" || return 1
}

run_ruff_check() {
    if (( ${#RFILE_LIST[@]} == 0 )); then return 0; fi
    local out rc=0
    out=$("$RUFF_BIN" format --check "${RFILE_LIST[@]}" 2>/dev/null) || rc=$?
    if (( rc == 0 )); then return 0; fi
    # "would be reformatted" marks a formatting issue; any other failure is
    # an execution error and must not be reported as a clean check.
    if printf '%s' "$out" | grep -Eiq 'would be reformatted'; then
        NEEDS_FORMAT=1
        if (( VERBOSE )); then
            printf '%s\n' "$out" | grep -Ei 'unformatted|would be reformatted' | while IFS= read -r line; do
                printf '  %s%s%s\n' "$C_DIM" "$line" "$C_RESET"
            done || true
        fi
        return 1
    fi
    printf '%sERROR:%s ruff format --check failed with exit code %d\n' "$C_RED" "$C_RESET" "$rc" >&2
    return 2
}

if (( CHECK )); then
    printf '%sNovaNN — format check%s\n' "$C_BOLD" "$C_RESET"
    printf '%s%d file(s) under %s%s\n' "$C_DIM" "$TOTAL_FILES" "$DIRECTORY" "$C_RESET"

    rc=0
    if (( ${#CFILE_LIST[@]} > 0 )); then
        run_clang_format_check || rc=$?
        if (( rc == 2 )); then exit 1; fi
    fi
    rc=0
    if (( ${#RFILE_LIST[@]} > 0 )); then
        run_ruff_check || rc=$?
        if (( rc == 2 )); then exit 1; fi
    fi

    if (( NEEDS_FORMAT )); then
        printf '%s✘ one or more files need re-formatting%s\n' "$C_RED" "$C_RESET"
        exit 3
    fi
    printf '%s✔ All %d file(s) are properly formatted.%s\n' "$C_GREEN" "$TOTAL_FILES" "$C_RESET"
    exit 0
fi

# Write mode
printf '%sNovaNN — format%s\n' "$C_BOLD" "$C_RESET"
printf '%s%d file(s) under %s%s\n' "$C_DIM" "$TOTAL_FILES" "$DIRECTORY" "$C_RESET"

FAILED=0
if (( ${#CFILE_LIST[@]} > 0 )); then
    run_clang_format_write || FAILED=1
fi
if (( ${#RFILE_LIST[@]} > 0 )); then
    run_ruff_write || FAILED=1
fi

if (( FAILED )); then
    printf '%s✘ formatting failed%s\n' "$C_RED" "$C_RESET"
    exit 1
fi

printf '%s✔ All %d file(s) formatted successfully.%s\n' "$C_GREEN" "$TOTAL_FILES" "$C_RESET"
exit 0
