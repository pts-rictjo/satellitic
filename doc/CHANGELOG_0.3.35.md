# 0.3.35

- Made trajectory energy diagnostics opt-in. The default report omits kinetic,
  potential, total and satellite-parent specific orbital energy calculations.
- Added `--energy` to the trajectory diagnostics module CLI; retained
  `--no-energy` as an explicit disable flag.
- Added documentation for the existing `RadioStudyRunner` Python orchestration
  API, its scenario/study JSON inputs, and the current CLI boundary.
