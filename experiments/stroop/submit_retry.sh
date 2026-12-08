#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )) || [[ ! "$1" =~ ^(0|[1-9][0-9]*)$ ]]; then
    printf 'Usage: %s <retry count> <sbatch args...>\n' "$0" >&2
    exit 2
fi
retries=$1
shift
initial_args=("$@")

# An initial dependency belongs to the first submission only. Stop at the script,
# since its arguments may use the same names as scheduler options.
retry_args=()
has_script=0
while (( $# > 0 )); do
    case "$1" in
        -d?*|--dependency=*|--kill-on-invalid-dep=*) shift ;;
        --)
            if [[ -n "${2:-}" ]]; then has_script=1; fi
            retry_args+=("$@")
            break
            ;;
        [^-]*)
            has_script=1
            retry_args+=("$@")
            break
            ;;
        --?*=*|-[AaBbCcDeFGiJLmMnNopqStwx]?*|\
        -H|--exclusive|--hold|--no-requeue|--parsable|--requeue)
            retry_args+=("$1")
            shift
            ;;
        *)
            printf 'Invalid scheduler option %s. Attach values as --option=value or -ovalue before the script path.\n' \
                "$1" >&2
            exit 2
            ;;
    esac
done
if (( ! has_script )); then
    printf 'Supply a batch script after the scheduler options.\n' >&2
    exit 2
fi

id=$(sbatch --parsable "${initial_args[@]}")
id=${id%%;*}
printf '%s\n' "$id"
failed_jobs=$id
for (( attempt=0; attempt<retries; attempt++ )); do
    # Include earlier attempts so a cancellation for an invalid dependency
    # cannot trigger a new retry after a successful run.
    id=$(sbatch --parsable --dependency="afternotok:$failed_jobs" \
        --kill-on-invalid-dep=yes "${retry_args[@]}")
    id=${id%%;*}
    printf '%s\n' "$id"
    failed_jobs="$id:$failed_jobs"
done
