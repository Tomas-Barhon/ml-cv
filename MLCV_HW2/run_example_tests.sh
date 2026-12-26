#!/usr/bin/env bash

# Run every invocation from example_results.txt and compare its stdout with the
# corresponding expected result block.
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
EVALUATOR="${SCRIPT_DIR}/evaluator.py"
EXAMPLE_RESULTS="${SCRIPT_DIR}/example_results.txt"
TEMP_DIR="$(mktemp -d)"
FAILURES=0

trap 'rm -rf "${TEMP_DIR}"' EXIT

run_case() {
    local case_number="$1"
    shift

    local expected_output="${TEMP_DIR}/expected-${case_number}.txt"
    local actual_output="${TEMP_DIR}/actual-${case_number}.txt"
    local status

    awk -v target="${case_number}" '
        {
            sub(/\r$/, "")
        }
        /^>>> python \.\/evaluator\.py / {
            count++
            in_target = (count == target)
            next
        }
        /^=+$/ {
            if (in_target) {
                exit
            }
        }
        in_target && NF {
            print
        }
    ' "${EXAMPLE_RESULTS}" > "${expected_output}"

    if [[ ! -s "${expected_output}" ]]; then
        printf 'Case %s: no expected output found in %s\n' "${case_number}" "${EXAMPLE_RESULTS}" >&2
        FAILURES=$((FAILURES + 1))
        return
    fi

    printf '\n=== Example case %s ===\n' "${case_number}"
    printf '$ uv run --project %q python %q' "${PROJECT_DIR}" "${EVALUATOR}"
    printf ' %q' "$@"
    printf '\n'

    uv run --project "${PROJECT_DIR}" python "${EVALUATOR}" "$@" > "${actual_output}"
    status=$?

    if (( status != 0 )); then
        printf 'FAIL: evaluator exited with status %s.\n' "${status}" >&2
        FAILURES=$((FAILURES + 1))
    elif diff -u "${expected_output}" "${actual_output}"; then
        printf 'PASS\n'
    else
        printf 'FAIL: output differs from %s.\n' "${EXAMPLE_RESULTS}" >&2
        FAILURES=$((FAILURES + 1))
    fi
}

run_case 1 --test=independent --seed=42 --x_scatter=0.25 --train_size=200 --test_size=150 --k_neighbors=9 --confidence_alpha=0.05
run_case 2 --test=paired --seed=42 --x_scatter=0.25 --train_size=200 --test_size=150 --k_neighbors=9 --confidence_alpha=0.05 --paired_k_splits=3
run_case 3 --test=corrected --seed=42 --x_scatter=0.25 --train_size=200 --test_size=150 --k_neighbors=9 --confidence_alpha=0.05 --corrected_kfold_splits=3
run_case 4 --test=mcnemar --seed=42 --x_scatter=0.25 --train_size=200 --test_size=150 --k_neighbors=9 --confidence_alpha=0.05
run_case 5 --test=independent --seed=1337 --x_scatter=0.5 --train_size=2000 --test_size=1000 --k_neighbors=7 --confidence_alpha=0.05
run_case 6 --test=paired --seed=1337 --x_scatter=0.5 --train_size=2000 --test_size=1000 --k_neighbors=7 --confidence_alpha=0.05 --paired_k_splits=3
run_case 7 --test=corrected --seed=1337 --x_scatter=0.5 --train_size=2000 --test_size=1000 --k_neighbors=7 --confidence_alpha=0.05 --corrected_kfold_splits=3
run_case 8 --test=mcnemar --seed=1337 --x_scatter=0.5 --train_size=2000 --test_size=1000 --k_neighbors=7 --confidence_alpha=0.05

if (( FAILURES > 0 )); then
    printf '\n%s of 8 example cases failed.\n' "${FAILURES}" >&2
    exit 1
fi

printf '\nAll 8 example cases passed.\n'
