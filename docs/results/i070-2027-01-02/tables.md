# I-070 · Formal counts

[Interpretation](README.md). Each regime has 32 parents and 3072 queries.
Slot changes count the two original active slots per parent, out of 64.
Losses compare paired queries with the original operator. Parent signs
count systems with more, equal or fewer joint solves. Range gives the
minimum and maximum joint count per parent out of 96.

## Exact

| Policy | Joint | Rescued | Damaged | Path | HALT | Norm | Lost path | Lost HALT | Lost norm | Changed slots | Parents + / = / − | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| operator | 3072 | 0 | 0 | 3072 | 3072 | 3072 | 0 | 0 | 0 | 0 | 0 / 32 / 0 | 96–96 |
| always | 2823 | 0 | 249 | 2852 | 3022 | 0 | 220 | 50 | 3072 | 64 | 0 / 7 / 25 | 49–96 |
| confidence | 3072 | 0 | 0 | 3072 | 3072 | 3072 | 0 | 0 | 0 | 0 | 0 / 32 / 0 | 96–96 |
| conditioned | 2989 | 0 | 83 | 3000 | 3051 | 0 | 72 | 21 | 3072 | 64 | 0 / 23 / 9 | 53–96 |
| invariant | 2823 | 0 | 249 | 2852 | 3022 | 3072 | 220 | 50 | 0 | 64 | 0 / 7 / 25 | 49–96 |
| selective | 3072 | 0 | 0 | 3072 | 3072 | 3072 | 0 | 0 | 0 | 0 | 0 / 32 / 0 | 96–96 |

| Record | Original | Edited | Restored | Unchanged | Bank B | Backup B | Input B | Acquisition ms | Edit + restore ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| matrix | 3072 | 3072 | 3072 | 3072 | 64 | 32 | 96 | 0.1472 | 0.0963 |
| generator | 3072 | 3072 | 3072 | 3072 | 32 | 16 | 96 | 0.4653 | 0.1901 |
| observed | 2396 | 2239 | 2396 | 3072 | 2048 | 1024 | 3072 | 0.6921 | 0.8371 |
| learned | 2390 | 2223 | 2390 | 3072 | 64 | 32 | 3072 | 0.6818 | 0.0963 |

## Imperfect

| Policy | Joint | Rescued | Damaged | Path | HALT | Norm | Lost path | Lost HALT | Lost norm | Changed slots | Parents + / = / − | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| operator | 118 | 0 | 0 | 118 | 2229 | 3072 | 0 | 0 | 0 | 0 | 0 / 32 / 0 | 0–33 |
| always | 2824 | 2706 | 0 | 2851 | 3023 | 0 | 0 | 12 | 3072 | 64 | 32 / 0 / 0 | 58–96 |
| confidence | 2733 | 2615 | 0 | 2758 | 3018 | 128 | 0 | 13 | 2944 | 59 | 31 / 1 / 0 | 33–96 |
| conditioned | 2807 | 2689 | 0 | 2834 | 3023 | 0 | 0 | 12 | 3072 | 64 | 32 / 0 / 0 | 57–96 |
| invariant | 2824 | 2706 | 0 | 2851 | 3023 | 3072 | 0 | 12 | 0 | 64 | 32 / 0 / 0 | 58–96 |
| selective | 2733 | 2615 | 0 | 2758 | 3018 | 3072 | 0 | 13 | 0 | 59 | 31 / 1 / 0 | 33–96 |

| Record | Original | Edited | Restored | Unchanged | Bank B | Backup B | Input B | Acquisition ms | Edit + restore ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| matrix | 3072 | 3072 | 3072 | 3072 | 64 | 32 | 96 | 0.1335 | 0.0959 |
| generator | 3072 | 3072 | 3072 | 3072 | 32 | 16 | 96 | 0.4227 | 0.1907 |
| observed | 2396 | 2239 | 2396 | 3072 | 2048 | 1024 | 3072 | 0.6279 | 0.8276 |
| learned | 2390 | 2223 | 2390 | 3072 | 64 | 32 | 3072 | 0.7012 | 0.0963 |

## Unfamiliar

| Policy | Joint | Rescued | Damaged | Path | HALT | Norm | Lost path | Lost HALT | Lost norm | Changed slots | Parents + / = / − | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| operator | 168 | 0 | 0 | 168 | 2748 | 3072 | 0 | 0 | 0 | 0 | 0 / 32 / 0 | 0–96 |
| always | 3055 | 2888 | 1 | 3066 | 3061 | 0 | 0 | 3 | 3072 | 64 | 31 / 1 / 0 | 91–96 |
| confidence | 3012 | 2844 | 0 | 3025 | 3057 | 28 | 0 | 2 | 3044 | 60 | 31 / 1 / 0 | 55–96 |
| conditioned | 3056 | 2888 | 0 | 3066 | 3062 | 0 | 0 | 2 | 3072 | 64 | 31 / 1 / 0 | 91–96 |
| invariant | 3055 | 2888 | 1 | 3066 | 3061 | 3072 | 0 | 3 | 0 | 64 | 31 / 1 / 0 | 91–96 |
| selective | 3012 | 2844 | 0 | 3025 | 3057 | 3072 | 0 | 2 | 0 | 60 | 31 / 1 / 0 | 55–96 |

| Record | Original | Edited | Restored | Unchanged | Bank B | Backup B | Input B | Acquisition ms | Edit + restore ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| matrix | 3072 | 3072 | 3072 | 3072 | 64 | 32 | 96 | 0.1356 | 0.0957 |
| generator | 3072 | 3072 | 3072 | 3072 | 32 | 16 | 96 | 0.4683 | 0.2663 |
| observed | 1946 | 1929 | 1946 | 3072 | 2048 | 1024 | 3072 | 0.6255 | 0.8247 |
| learned | 1898 | 1928 | 1898 | 3072 | 64 | 32 | 3072 | 0.7166 | 0.0959 |
