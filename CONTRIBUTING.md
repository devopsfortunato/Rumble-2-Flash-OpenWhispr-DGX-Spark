# Contributing

Contributions are welcome! This repository uses `pre-commit`, Gitleaks secret scanning,
shell/Python static checks, and Conventional Commits to keep the DGX Spark recipe and
OpenWhispr integration reproducible and safe to run.

## Local Setup

Install [`pre-commit`](https://pre-commit.com/) and activate both the `pre-commit`
and `commit-msg` hooks:

```bash
pip install pre-commit
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

Run the full hook suite across the repository at any time:

```bash
pre-commit run --all-files
```

## Conventional Commits

All commit messages and pull request titles must follow
[Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

```text
<type>[optional scope][optional !]: <description>
```

Allowed types:

| Type | Purpose |
| --- | --- |
| `feat` | New feature, endpoint capability, or OpenWhispr integration improvement |
| `perf` | Performance, chunking, or memory optimization |
| `fix` | Bug fix or reliability/safety correction |
| `docs` | Documentation or workflow guide updates |
| `ci` | GitHub Actions workflows, pre-commit, or release automation |
| `build` | Docker image, dependency pins, or source-build script changes |
| `refactor` | Code restructuring with no behavior change |
| `test` | Verification scripts or test-case updates under `tools/` |
| `chore` | Routine maintenance |
| `style` | Formatting-only changes |
| `ops` | Operational/deployment script ergonomics |
| `revert` | Reverts a previous commit |

Examples:

```text
feat(openwhispr): unlock native self-hosted live meeting transcription
fix(start): pass optional bearer header via bash array
test(verify): add multimodal chat completions audio_url check
docs(workflow): document CLI bridge export to Obsidian
```

## Repository Conventions

- **Line endings:** Strict LF (`\n`) is enforced by `.gitattributes` on all shell scripts,
  patches, Python tools, PowerShell scripts, YAML, TOML, JSON, and Markdown files.
- **Executable bits:** Keep executable mode (`chmod +x`) on `start.sh`, `stop.sh`,
  `scripts/prepare.sh`, and `openwhispr/build-from-source.sh`.
- **OpenWhispr patches (`patches/openwhispr/*.patch`):** Keep numbered sequentially
  (`0001-`..`00NN-`) with LF line endings and untouched diff whitespace. `.pre-commit-config.yaml`
  excludes `patches/**/*.patch` from whitespace and EOF fixers so `git am` / `git apply` never breaks.
- **Secrets:** Never commit API keys, bearer tokens, `.env` files, or private Tailscale/LAN IPs.
  Always use placeholders (`YOUR_LITELLM_KEY`, `<spark-ip>`) or environment variables.

## Running Local Checks Manually

```bash
# Shell syntax
shopt -s nullglob
for f in start.sh stop.sh scripts/*.sh openwhispr/*.sh; do bash -n "$f"; done

# ShellCheck (matches CI)
shellcheck -x start.sh stop.sh scripts/prepare.sh openwhispr/*.sh
shellcheck -s bash -e SC2034 scripts/banner.sh scripts/config.sh

# Python syntax
python3 -m py_compile app/*.py tools/*.py openwhispr/*.py

# Secret scan (requires gitleaks CLI)
gitleaks git --config .gitleaks.toml --redact --verbose
```
