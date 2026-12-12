# FITQ test vectors

These files come from the FITQ specification repository,
https://github.com/Morrowmake/fitq (FORMAT.md, `vectors/`):

- `rows.fitq`, `ends.fitq`, `drafter.fitq`: the reference golden files, unchanged.
- `spec_vectors.txt`: the test vectors of FORMAT.md §6.8, unchanged.
- `expected.json`: `vectors/EXPECTED.json`, reformatted. Two changes:
  - The full original-basis values (`orig_f32_b64`) are removed.
  - For the two matrices whose original-basis hash ZINC does not reproduce bit
    for bit, `orig_diffs` lists the few elements that differ: `[index, fp32 bits]`
    of the reference value. FORMAT.md §7.4 allows these near-zero cancellations.

Copyright 2026 Morrowmake. The specification and its test vectors are licensed
under Creative Commons Attribution 4.0 International (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/).
