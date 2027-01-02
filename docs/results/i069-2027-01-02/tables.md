# I-069 · Formal evidence by support size

[Decision and interpretation](README.md). Counts use .020 observed error.
Train denominator is 32 times pairs per operation. Inside, outside and refit
each use 4096 probes. Changed uses 2026 and untouched 2048. Each word test
uses 512 starts. Family and inverse are privileged throughout. Qualifying
requires all eight nontraining tests to reach 95%.

## 32 pairs per operation

| Arm | Train | Inside | Outside | Refit | Changed | Untouched | Orig64 | Refit64 | Edit64 | ≥95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 13 | 43 | 6 | 34 | 23 | 27 | 0 | 0 | 0 | no |
| degree6 | 1023 | 2500 | 287 | 2448 | 1366 | 1295 | 84 | 74 | 90 | no |
| degree10 | 1024 | 2731 | 256 | 2731 | 1465 | 1395 | 155 | 134 | 162 | no |
| cheb10 | 1024 | 2149 | 128 | 2066 | 1193 | 1065 | 2 | 11 | 19 | no |
| sparse10 | 1015 | 2045 | 158 | 2066 | 1231 | 1020 | 5 | 24 | 28 | no |
| kernel | 872 | 1978 | 129 | 1988 | 1180 | 1007 | 0 | 6 | 20 | no |
| classical | 94 | 333 | 26 | 276 | 56 | 177 | 0 | 0 | 0 | no |
| neural | 734 | 2625 | 299 | 2558 | 1030 | 1288 | 84 | 38 | 57 | no |
| cubic | 975 | 3892 | 3842 | 3905 | 1898 | 1945 | 480 | 480 | 480 | no |
| joint | 987 | 3933 | 3711 | 3913 | 1842 | 1935 | 470 | 448 | 448 | no |
| geometric | 950 | 3792 | 3628 | 3784 | 1778 | 1878 | 448 | 448 | 448 | no |
| family | 1024 | 4096 | 4096 | 4096 | 2026 | 2048 | 512 | 512 | 512 | yes |
| inverse | 1024 | 4096 | 4096 | 4096 | 2026 | 2048 | 512 | 512 | 512 | yes |

### All-prefix survivors

Each triple gives original / independent refit / edited.

| Arm | 1 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 9 / 6 / 10 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| degree6 | 407 / 421 / 445 | 246 / 234 / 262 | 155 / 169 / 201 | 112 / 111 / 149 | 91 / 86 / 105 | 84 / 74 / 90 |
| degree10 | 455 / 453 / 466 | 354 / 329 / 377 | 278 / 262 / 329 | 217 / 207 / 275 | 184 / 166 / 220 | 155 / 134 / 162 |
| cheb10 | 382 / 345 / 395 | 165 / 133 / 189 | 98 / 69 / 118 | 46 / 42 / 51 | 12 / 30 / 20 | 2 / 11 / 19 |
| sparse10 | 364 / 354 / 393 | 151 / 140 / 201 | 93 / 78 / 131 | 46 / 53 / 79 | 24 / 37 / 39 | 5 / 24 / 28 |
| kernel | 328 / 318 / 360 | 105 / 104 / 134 | 54 / 55 / 84 | 14 / 29 / 45 | 1 / 13 / 30 | 0 / 6 / 20 |
| classical | 64 / 47 / 54 | 0 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| neural | 410 / 393 / 369 | 282 / 257 / 216 | 216 / 162 / 163 | 154 / 90 / 129 | 119 / 59 / 87 | 84 / 38 / 57 |
| cubic | 488 / 490 / 488 | 480 / 481 / 480 | 480 / 480 / 480 | 480 / 480 / 480 | 480 / 480 / 480 | 480 / 480 / 480 |
| joint | 488 / 488 / 488 | 479 / 479 / 473 | 478 / 479 / 466 | 478 / 471 / 461 | 476 / 457 / 457 | 470 / 448 / 448 |
| geometric | 479 / 475 / 479 | 453 / 450 / 448 | 449 / 448 / 448 | 448 / 448 / 448 | 448 / 448 / 448 | 448 / 448 / 448 |
| family | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 |
| inverse | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 |

### Paired differences

Outside and original 64-step counts minus degree ten at the same support.
Each entry gives parents ahead / tied / behind, then the worst and best differences.
The final columns are absolute worst-parent counts out of 256 and 32.

| Arm | Outside | Orig64 | Worst-outside | Worst-64 |
| --- | ---: | ---: | ---: | ---: |
| affine | 0 / 0 / 16, -66 to -3 | 0 / 9 / 7, -32 to 0 | 0 | 0 |
| degree6 | 7 / 1 / 8, -7 to 15 | 1 / 10 / 5, -28 to 4 | 1 | 0 |
| degree10 | 0 / 16 / 0, 0 to 0 | 0 / 16 / 0, 0 to 0 | 3 | 0 |
| cheb10 | 3 / 1 / 12, -46 to 3 | 1 / 8 / 7, -32 to 1 | 0 | 0 |
| sparse10 | 3 / 0 / 13, -34 to 8 | 2 / 7 / 7, -32 to 1 | 0 | 0 |
| kernel | 1 / 1 / 14, -45 to 2 | 0 / 9 / 7, -32 to 0 | 0 | 0 |
| classical | 0 / 0 / 16, -63 to -1 | 0 / 9 / 7, -32 to 0 | 0 | 0 |
| neural | 10 / 1 / 5, -23 to 24 | 4 / 8 / 4, -32 to 10 | 2 | 0 |
| cubic | 15 / 0 / 1, -8 to 253 | 13 / 3 / 0, 0 to 32 | 2 | 0 |
| joint | 15 / 0 / 1, -49 to 253 | 14 / 1 / 1, -32 to 32 | 17 | 0 |
| geometric | 14 / 0 / 2, -24 to 253 | 13 / 2 / 1, -32 to 32 | 2 | 0 |
| family | 16 / 0 / 0, 190 to 253 | 14 / 2 / 0, 0 to 32 | 256 | 32 |
| inverse | 16 / 0 / 0, 190 to 253 | 14 / 2 / 0, 0 to 32 | 256 | 32 |

### Cost and fit diagnostics

Bytes per bank, shared chart and replacement slot. CPU milliseconds
summed over all parents. Evaluation includes scoring. Convergence flags
are reported only for blind iterative fits. Evaluations use the solver's
own count. Max condition is for the affine design in chart coordinates.
Round trip gives the maximum absolute inverse error on the inside probes.

| Arm | Bank | Shared | Slot | Fit | Refit | Edit | Evaluate | Conv. | Eval-count | Condition | Round-trip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 96 | 0 | 48 | 0.621 | 0.32 | 0.152 | 25.556 | — | — | — | — |
| degree6 | 896 | 0 | 448 | 4.127 | 3.551 | 1.723 | 137.111 | — | — | — | — |
| degree10 | 2112 | 0 | 1056 | 11.699 | 11.178 | 5.499 | 307.306 | — | — | — | — |
| cheb10 | 3200 | 0 | 1600 | 11.035 | 10.588 | 5.266 | 230.918 | — | — | — | — |
| sparse10 | 1376 | 0 | 688 | 13.599 | 13.184 | 6.548 | 227.514 | — | — | — | — |
| kernel | 2064 | 0 | 1032 | 2.545 | 1.229 | 0.556 | 39.946 | — | — | — | — |
| classical | 192 | 96 | 48 | 215.682 | 1.103 | 0.523 | 102.683 | 45/48 | 2650 | 3.82 | 4.44e-16 |
| neural | 336 | 240 | 48 | 459.123 | 2.101 | 1.038 | 211.395 | 0/48 | 4428 | 14.1 | 1.78e-15 |
| cubic | 192 | 96 | 48 | 225.942 | 1.822 | 0.894 | 178.955 | 39/48 | 2510 | 3.12 | 1.78e-15 |
| joint | 192 | 96 | 48 | 318.317 | 1.876 | 0.896 | 178.614 | 18/48 | 3932 | 2.49 | 1.78e-15 |
| geometric | 192 | 96 | 48 | 339.814 | 2.135 | 1.054 | 178.404 | 40/48 | 3090 | 1.98 | 1.33e-15 |
| family | 120 | 24 | 48 | 158.769 | 0.671 | 0.327 | 61.334 | — | 697 | 1.98 | 5.69e-16 |
| inverse | 120 | 24 | 48 | 0.65 | 0.622 | 0.306 | 58.86 | — | — | 1.98 | 6.66e-16 |

## 64 pairs per operation

| Arm | Train | Inside | Outside | Refit | Changed | Untouched | Orig64 | Refit64 | Edit64 | ≥95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 15 | 34 | 4 | 24 | 18 | 26 | 0 | 0 | 0 | no |
| degree6 | 1891 | 3098 | 577 | 3176 | 1655 | 1559 | 122 | 100 | 139 | no |
| degree10 | 2048 | 3684 | 1097 | 3660 | 1866 | 1845 | 482 | 439 | 475 | no |
| cheb10 | 2048 | 3577 | 842 | 3553 | 1827 | 1785 | 397 | 349 | 442 | no |
| sparse10 | 1820 | 2892 | 391 | 2764 | 1557 | 1467 | 30 | 62 | 103 | no |
| kernel | 1588 | 2505 | 239 | 2469 | 1389 | 1281 | 0 | 6 | 30 | no |
| classical | 223 | 377 | 37 | 377 | 70 | 210 | 0 | 0 | 0 | no |
| neural | 1533 | 2935 | 510 | 2958 | 1307 | 1475 | 252 | 225 | 245 | no |
| cubic | 1979 | 3969 | 3875 | 3968 | 1899 | 1965 | 480 | 480 | 480 | no |
| joint | 1944 | 3886 | 3655 | 3905 | 1818 | 1897 | 448 | 448 | 448 | no |
| geometric | 1974 | 3945 | 3790 | 3945 | 1832 | 1938 | 471 | 448 | 448 | no |
| family | 2048 | 4096 | 4096 | 4096 | 2026 | 2048 | 512 | 512 | 512 | yes |
| inverse | 2048 | 4096 | 4096 | 4096 | 2026 | 2048 | 512 | 512 | 512 | yes |

### All-prefix survivors

Each triple gives original / independent refit / edited.

| Arm | 1 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 9 / 3 / 10 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| degree6 | 456 / 468 / 467 | 338 / 325 / 353 | 276 / 211 / 262 | 193 / 155 / 206 | 145 / 124 / 160 | 122 / 100 / 139 |
| degree10 | 510 / 506 / 510 | 504 / 493 / 498 | 495 / 478 / 490 | 489 / 463 / 482 | 482 / 450 / 477 | 482 / 439 / 475 |
| cheb10 | 505 / 501 / 509 | 487 / 474 / 480 | 471 / 452 / 465 | 444 / 412 / 453 | 429 / 383 / 445 | 397 / 349 / 442 |
| sparse10 | 428 / 408 / 438 | 268 / 203 / 297 | 183 / 131 / 204 | 123 / 94 / 153 | 48 / 78 / 116 | 30 / 62 / 103 |
| kernel | 398 / 379 / 408 | 193 / 164 / 216 | 101 / 77 / 135 | 35 / 38 / 78 | 11 / 14 / 54 | 0 / 6 / 30 |
| classical | 66 / 66 / 61 | 2 / 1 / 2 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| neural | 438 / 429 / 420 | 353 / 358 / 335 | 330 / 333 / 306 | 304 / 288 / 282 | 268 / 266 / 265 | 252 / 225 / 245 |
| cubic | 490 / 495 / 490 | 482 / 483 / 480 | 480 / 480 / 480 | 480 / 480 / 480 | 480 / 480 / 480 | 480 / 480 / 480 |
| joint | 488 / 492 / 488 | 466 / 474 / 454 | 461 / 472 / 451 | 456 / 464 / 450 | 454 / 448 / 448 | 448 / 448 / 448 |
| geometric | 487 / 486 / 487 | 481 / 480 / 461 | 480 / 467 / 451 | 480 / 467 / 448 | 480 / 456 / 448 | 471 / 448 / 448 |
| family | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 |
| inverse | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 |

### Paired differences

Outside and original 64-step counts minus degree ten at the same support.
Each entry gives parents ahead / tied / behind, then the worst and best differences.
The final columns are absolute worst-parent counts out of 256 and 32.

| Arm | Outside | Orig64 | Worst-outside | Worst-64 |
| --- | ---: | ---: | ---: | ---: |
| affine | 0 / 0 / 16, -191 to -6 | 0 / 0 / 16, -32 to -20 | 0 | 0 |
| degree6 | 0 / 0 / 16, -70 to -6 | 0 / 1 / 15, -32 to 0 | 0 | 0 |
| degree10 | 0 / 16 / 0, 0 to 0 | 0 / 16 / 0, 0 to 0 | 6 | 20 |
| cheb10 | 4 / 1 / 11, -75 to 11 | 1 / 7 / 8, -27 to 1 | 5 | 4 |
| sparse10 | 0 / 0 / 16, -109 to -5 | 0 / 0 / 16, -32 to -16 | 1 | 0 |
| kernel | 0 / 0 / 16, -157 to -5 | 0 / 0 / 16, -32 to -20 | 0 | 0 |
| classical | 0 / 0 / 16, -176 to -6 | 0 / 0 / 16, -32 to -20 | 0 | 0 |
| neural | 2 / 0 / 14, -112 to 43 | 1 / 4 / 11, -32 to 2 | 3 | 0 |
| cubic | 15 / 0 / 1, -43 to 250 | 7 / 8 / 1, -32 to 12 | 35 | 0 |
| joint | 14 / 0 / 2, -183 to 250 | 7 / 7 / 2, -32 to 12 | 9 | 0 |
| geometric | 14 / 0 / 2, -42 to 250 | 7 / 7 / 2, -32 to 12 | 36 | 0 |
| family | 16 / 0 / 0, 64 to 250 | 7 / 9 / 0, 0 to 12 | 256 | 32 |
| inverse | 16 / 0 / 0, 64 to 250 | 7 / 9 / 0, 0 to 12 | 256 | 32 |

### Cost and fit diagnostics

Bytes per bank, shared chart and replacement slot. CPU milliseconds
summed over all parents. Evaluation includes scoring. Convergence flags
are reported only for blind iterative fits. Evaluations use the solver's
own count. Max condition is for the affine design in chart coordinates.
Round trip gives the maximum absolute inverse error on the inside probes.

| Arm | Bank | Shared | Slot | Fit | Refit | Edit | Evaluate | Conv. | Eval-count | Condition | Round-trip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 96 | 0 | 48 | 0.349 | 0.322 | 0.157 | 25.175 | — | — | — | — |
| degree6 | 896 | 0 | 448 | 4.434 | 4.003 | 1.94 | 138.268 | — | — | — | — |
| degree10 | 2112 | 0 | 1056 | 13.154 | 12.667 | 6.262 | 320.926 | — | — | — | — |
| cheb10 | 3200 | 0 | 1600 | 12.514 | 12.055 | 5.992 | 231.532 | — | — | — | — |
| sparse10 | 1376 | 0 | 688 | 15.174 | 14.761 | 7.346 | 227.777 | — | — | — | — |
| kernel | 4112 | 0 | 2056 | 3.19 | 2.264 | 1.073 | 52.134 | — | — | — | — |
| classical | 192 | 96 | 48 | 235.603 | 1.166 | 0.556 | 102.97 | 44/48 | 2639 | 3.26 | 6.66e-16 |
| neural | 336 | 240 | 48 | 560.277 | 2.447 | 1.201 | 212.915 | 1/48 | 4414 | 12.7 | 2.22e-15 |
| cubic | 192 | 96 | 48 | 249.66 | 1.889 | 0.939 | 178.993 | 38/48 | 2473 | 2.78 | 1.33e-15 |
| joint | 192 | 96 | 48 | 342.198 | 1.969 | 0.937 | 178.543 | 24/48 | 3770 | 1.9 | 1.33e-15 |
| geometric | 192 | 96 | 48 | 367.69 | 2.224 | 1.104 | 178.506 | 38/48 | 3020 | 1.68 | 1.33e-15 |
| family | 120 | 24 | 48 | 160.914 | 0.721 | 0.347 | 61.448 | — | 663 | 1.68 | 8.88e-16 |
| inverse | 120 | 24 | 48 | 0.696 | 0.672 | 0.329 | 58.988 | — | — | 1.68 | 6.66e-16 |

## 128 pairs per operation

| Arm | Train | Inside | Outside | Refit | Changed | Untouched | Orig64 | Refit64 | Edit64 | ≥95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 38 | 27 | 6 | 31 | 24 | 21 | 0 | 0 | 0 | no |
| degree6 | 3572 | 3321 | 715 | 3299 | 1733 | 1666 | 134 | 149 | 126 | no |
| degree10 | 4092 | 3962 | 1788 | 3949 | 1973 | 1970 | 476 | 471 | 478 | no |
| cheb10 | 4091 | 3971 | 1754 | 3955 | 1974 | 1986 | 479 | 479 | 475 | no |
| sparse10 | 3427 | 3125 | 564 | 3026 | 1661 | 1569 | 21 | 35 | 89 | no |
| kernel | 3055 | 2768 | 313 | 2729 | 1468 | 1390 | 2 | 9 | 48 | no |
| classical | 536 | 474 | 41 | 480 | 106 | 257 | 0 | 0 | 0 | no |
| neural | 2980 | 2926 | 382 | 2925 | 1245 | 1440 | 195 | 202 | 207 | no |
| cubic | 3975 | 3972 | 3866 | 3967 | 1899 | 1965 | 480 | 480 | 480 | no |
| joint | 3893 | 3885 | 3638 | 3880 | 1787 | 1902 | 450 | 448 | 448 | no |
| geometric | 3756 | 3748 | 3595 | 3749 | 1775 | 1849 | 448 | 448 | 448 | no |
| family | 4096 | 4096 | 4096 | 4096 | 2026 | 2048 | 512 | 512 | 512 | yes |
| inverse | 4096 | 4096 | 4096 | 4096 | 2026 | 2048 | 512 | 512 | 512 | yes |

### All-prefix survivors

Each triple gives original / independent refit / edited.

| Arm | 1 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 8 / 6 / 11 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| degree6 | 467 / 460 / 470 | 342 / 346 / 359 | 273 / 269 / 294 | 198 / 206 / 213 | 155 / 167 / 163 | 134 / 149 / 126 |
| degree10 | 511 / 511 / 510 | 503 / 505 / 508 | 495 / 500 / 505 | 491 / 491 / 501 | 478 / 483 / 490 | 476 / 471 / 478 |
| cheb10 | 512 / 512 / 512 | 511 / 509 / 508 | 508 / 508 / 503 | 489 / 495 / 488 | 481 / 488 / 482 | 479 / 479 / 475 |
| sparse10 | 446 / 424 / 450 | 262 / 259 / 280 | 160 / 180 / 188 | 100 / 137 / 125 | 46 / 75 / 91 | 21 / 35 / 89 |
| kernel | 402 / 397 / 416 | 221 / 198 / 243 | 124 / 108 / 141 | 39 / 51 / 79 | 3 / 16 / 51 | 2 / 9 / 48 |
| classical | 90 / 85 / 82 | 18 / 12 / 7 | 5 / 2 / 3 | 0 / 0 / 2 | 0 / 0 / 1 | 0 / 0 / 0 |
| neural | 435 / 425 / 414 | 333 / 341 / 312 | 290 / 316 / 270 | 250 / 268 / 234 | 208 / 236 / 223 | 195 / 202 / 207 |
| cubic | 494 / 490 / 494 | 482 / 481 / 480 | 480 / 480 / 480 | 480 / 480 / 480 | 480 / 480 / 480 | 480 / 480 / 480 |
| joint | 487 / 486 / 487 | 469 / 467 / 451 | 468 / 464 / 449 | 464 / 448 / 448 | 458 / 448 / 448 | 450 / 448 / 448 |
| geometric | 467 / 471 / 467 | 448 / 450 / 448 | 448 / 448 / 448 | 448 / 448 / 448 | 448 / 448 / 448 | 448 / 448 / 448 |
| family | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 |
| inverse | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 | 512 / 512 / 512 |

### Paired differences

Outside and original 64-step counts minus degree ten at the same support.
Each entry gives parents ahead / tied / behind, then the worst and best differences.
The final columns are absolute worst-parent counts out of 256 and 32.

| Arm | Outside | Orig64 | Worst-outside | Worst-64 |
| --- | ---: | ---: | ---: | ---: |
| affine | 0 / 0 / 16, -243 to -14 | 0 / 1 / 15, -32 to 0 | 0 | 0 |
| degree6 | 0 / 0 / 16, -117 to -14 | 0 / 2 / 14, -32 to 0 | 0 | 0 |
| degree10 | 0 / 16 / 0, 0 to 0 | 0 / 16 / 0, 0 to 0 | 14 | 0 |
| cheb10 | 7 / 2 / 7, -37 to 11 | 2 / 14 / 0, 0 to 2 | 14 | 0 |
| sparse10 | 0 / 0 / 16, -126 to -13 | 0 / 1 / 15, -32 to 0 | 1 | 0 |
| kernel | 0 / 0 / 16, -194 to -14 | 0 / 1 / 15, -32 to 0 | 0 | 0 |
| classical | 0 / 0 / 16, -221 to -14 | 0 / 1 / 15, -32 to 0 | 0 | 0 |
| neural | 1 / 0 / 15, -154 to 14 | 1 / 2 / 13, -32 to 2 | 2 | 0 |
| cubic | 15 / 0 / 1, -97 to 242 | 3 / 12 / 1, -32 to 32 | 26 | 0 |
| joint | 14 / 0 / 2, -234 to 242 | 3 / 11 / 2, -32 to 32 | 9 | 0 |
| geometric | 14 / 0 / 2, -234 to 242 | 3 / 11 / 2, -32 to 32 | 2 | 0 |
| family | 16 / 0 / 0, 13 to 242 | 3 / 13 / 0, 0 to 32 | 256 | 32 |
| inverse | 16 / 0 / 0, 13 to 242 | 3 / 13 / 0, 0 to 32 | 256 | 32 |

### Cost and fit diagnostics

Bytes per bank, shared chart and replacement slot. CPU milliseconds
summed over all parents. Evaluation includes scoring. Convergence flags
are reported only for blind iterative fits. Evaluations use the solver's
own count. Max condition is for the affine design in chart coordinates.
Round trip gives the maximum absolute inverse error on the inside probes.

| Arm | Bank | Shared | Slot | Fit | Refit | Edit | Evaluate | Conv. | Eval-count | Condition | Round-trip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 96 | 0 | 48 | 0.388 | 0.364 | 0.176 | 25.231 | — | — | — | — |
| degree6 | 896 | 0 | 448 | 5.208 | 4.685 | 2.283 | 138.779 | — | — | — | — |
| degree10 | 2112 | 0 | 1056 | 15.862 | 15.364 | 7.6 | 322.43 | — | — | — | — |
| cheb10 | 3200 | 0 | 1600 | 14.233 | 13.804 | 6.839 | 231.177 | — | — | — | — |
| sparse10 | 1376 | 0 | 688 | 17.246 | 16.893 | 8.371 | 227.749 | — | — | — | — |
| kernel | 8208 | 0 | 4104 | 7.495 | 6.593 | 3.178 | 77.024 | — | — | — | — |
| classical | 192 | 96 | 48 | 273.256 | 1.296 | 0.621 | 102.849 | 47/48 | 2604 | 2.98 | 6.66e-16 |
| neural | 336 | 240 | 48 | 732.405 | 2.964 | 1.446 | 213.411 | 0/48 | 4428 | 16.9 | 2.22e-15 |
| cubic | 192 | 96 | 48 | 291.29 | 2.077 | 1.02 | 178.85 | 37/48 | 2435 | 2.82 | 1.55e-15 |
| joint | 192 | 96 | 48 | 395.636 | 2.154 | 1.025 | 178.664 | 27/48 | 3700 | 1.85 | 1.33e-15 |
| geometric | 192 | 96 | 48 | 419.414 | 2.422 | 1.2 | 178.7 | 39/48 | 2955 | 1.6 | 1.11e-15 |
| family | 120 | 24 | 48 | 187.736 | 0.814 | 0.395 | 61.674 | — | 688 | 1.6 | 6.66e-16 |
| inverse | 120 | 24 | 48 | 0.783 | 0.761 | 0.376 | 59.117 | — | — | 1.6 | 6.66e-16 |
