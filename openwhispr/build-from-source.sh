#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_DIR="${REPO_ROOT}/patches/openwhispr"

WORK_DIR="${WORK_DIR:-${REPO_ROOT}/.build/openwhispr-src}"
REPO_URL="${REPO_URL:-https://github.com/OpenWhispr/openwhispr.git}"
UPSTREAM_REF="${UPSTREAM_REF:-main}"
BRANCH="${BRANCH:-feat/self-hosted-meetings}"
SKIP_TESTS="${SKIP_TESTS:-0}"
PACKAGE_APP="${PACKAGE_APP:-0}"

usage() {
  cat <<'EOF'
Usage: ./openwhispr/build-from-source.sh [options]

Options:
  --work-dir <path>      Checkout directory (default: .build/openwhispr-src)
  --ref <git-ref>        Upstream branch/tag/SHA to base on (default: main)
  --skip-tests           Skip unit test execution
  --package              Run full npm ci + electron-builder directory pack
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir)
      WORK_DIR="$2"
      shift 2
      ;;
    --ref)
      UPSTREAM_REF="$2"
      shift 2
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --package)
      PACKAGE_APP=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

shopt -s nullglob
PATCHES=("${PATCH_DIR}"/*.patch)
if [[ ${#PATCHES[@]} -eq 0 ]]; then
  echo "ERROR: No patch files found in ${PATCH_DIR}" >&2
  exit 1
fi

echo "==> Preparing OpenWhispr source in ${WORK_DIR}"
if [[ ! -d "${WORK_DIR}/.git" ]]; then
  mkdir -p "$(dirname "${WORK_DIR}")"
  git clone "${REPO_URL}" "${WORK_DIR}"
else
  git -C "${WORK_DIR}" fetch origin "${UPSTREAM_REF}"
fi

git -C "${WORK_DIR}" checkout -B "${BRANCH}" "origin/${UPSTREAM_REF}"
UPSTREAM_SHA="$(git -C "${WORK_DIR}" rev-parse HEAD)"

echo "==> Applying ${#PATCHES[@]} patch(es) onto upstream ${UPSTREAM_REF} (${UPSTREAM_SHA})"
for patch_file in "${PATCHES[@]}"; do
  echo "    Applying $(basename "${patch_file}")"
  if ! git -C "${WORK_DIR}" am --3way "${patch_file}"; then
    git -C "${WORK_DIR}" am --abort >/dev/null 2>&1 || true
    echo "ERROR: Failed to apply ${patch_file}" >&2
    exit 1
  fi
done

cd "${WORK_DIR}"

if [[ "${PACKAGE_APP}" == "1" ]]; then
  echo "==> Installing full dependencies for packaging (npm ci)"
  npm ci --engine-strict=false
else
  echo "==> Installing dependencies (npm ci --ignore-scripts)"
  npm ci --ignore-scripts --engine-strict=false
  npm run apply:patches --engine-strict=false
fi

if [[ "${SKIP_TESTS}" != "1" ]]; then
  echo "==> Running self-hosted & meeting unit tests"
  node --import tsx --test \
    test/helpers/meetingTranscriptionRouting.test.js \
    test/helpers/meetingStreamingProviders.test.js \
    test/helpers/selfHostedSttHeaders.test.js \
    test/helpers/selfHostedMeetingTranscription.test.js \
    test/helpers/productPolicy.test.js
fi

echo "==> Running TypeScript typecheck"
npm run typecheck --engine-strict=false

echo "==> Building renderer bundle"
npm run build:renderer --engine-strict=false

if [[ "${PACKAGE_APP}" == "1" ]]; then
  echo "==> Packaging desktop app (npm run pack)"
  npm run pack --engine-strict=false
fi

echo "==> Done. Patched OpenWhispr workspace: ${WORK_DIR}"
