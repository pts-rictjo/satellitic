# 0.3.36

- Added a unified `satellitic` CLI and `python -m satellitic` entry point.
- Added `simulate run`, `analyze preflight`, `analyze run`, `trajectory inspect`,
  `trajectory stats`, `validate list`, and `validate earth-j2` commands.
- The analysis CLI delegates to `RadioStudyRunner`; it does not duplicate
  scenario compilation, preflight or study execution.
- Retained the existing dedicated console scripts for backwards compatibility.
- Kept trajectory energy diagnostics opt-in (`--energy`).
