# Validation records

`reference/` contains run logs, environments and summaries for the supplied
reference data. Each record describes the tasks executed in that run; it is
not a claim that every task in the runner was executed together. See
[validation coverage](../docs/VALIDATION.md).

Paths in the records are repository-relative. `[validation-host]` stands for
machine-specific directories and `[external-manuscript]` for a figure export
outside the repository. Reported scientific values, tolerances, timings, exit
codes and warnings are as recorded.

Fresh runs write to the ignored `results/validation/` directory. The checksum
manifest excludes `results/`, so rerunning a calculation does not invalidate
the reference records.
