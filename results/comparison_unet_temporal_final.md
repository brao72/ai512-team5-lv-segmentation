Paired test images: 200 (same patients/views/phases in every run)

### ALL test images, ED (n=100)
| Metric | U-Net | A2 | Final | p (A2 vs U-Net) | p (Final vs U-Net) |
|---|---|---|---|---|---|
| Dice | 0.9444 ± 0.0278 | 0.9461 ± 0.0273 | 0.9439 ± 0.0278 | 0.855 (better) | 0.348 (worse) |
| IoU | 0.8959 ± 0.0482 | 0.8988 ± 0.0467 | 0.8951 ± 0.0479 | 0.853 (better) | 0.351 (worse) |
| HD95 (mm) | 4.20 ± 2.92 | 4.11 ± 3.21 | 4.07 ± 2.67 | 0.396 (better) | 0.586 (better) |
| ASD (mm) | 1.47 ± 0.82 | 1.41 ± 0.77 | 1.46 ± 0.75 | 0.802 (better) | 0.494 (better) |
| HD (mm) | 4.97 ± 3.09 | 4.79 ± 3.32 | 4.78 ± 2.78 | 0.303 (better) | 0.526 (better) |
| Precision | 0.9379 ± 0.0500 | 0.9428 ± 0.0487 | 0.9425 ± 0.0501 | 0.030 * (better) | 0.018 * (better) |
| Recall | 0.9538 ± 0.0368 | 0.9520 ± 0.0369 | 0.9482 ± 0.0377 | 0.093 (worse) | 0.002 * (worse) |
| F1 | 0.9444 ± 0.0278 | 0.9461 ± 0.0273 | 0.9439 ± 0.0278 | 0.855 (better) | 0.348 (worse) |
| Accuracy | 0.9877 ± 0.0087 | 0.9882 ± 0.0074 | 0.9877 ± 0.0085 | 0.736 (better) | 0.538 (better) |
| Sensitivity | 0.9538 ± 0.0368 | 0.9520 ± 0.0369 | 0.9482 ± 0.0377 | 0.093 (worse) | 0.002 * (worse) |
| Specificity | 0.9919 ± 0.0090 | 0.9926 ± 0.0078 | 0.9927 ± 0.0083 | 0.031 * (better) | 0.009 * (better) |

### ALL test images, ES (n=100)
| Metric | U-Net | A2 | Final | p (A2 vs U-Net) | p (Final vs U-Net) |
|---|---|---|---|---|---|
| Dice | 0.9243 ± 0.0403 | 0.9278 ± 0.0327 | 0.9226 ± 0.0358 | 0.682 (better) | 0.503 (worse) |
| IoU | 0.8618 ± 0.0669 | 0.8670 ± 0.0548 | 0.8583 ± 0.0589 | 0.723 (better) | 0.460 (worse) |
| HD95 (mm) | 4.00 ± 2.46 | 3.72 ± 1.86 | 4.12 ± 1.90 | 0.359 (better) | 0.232 (worse) |
| ASD (mm) | 1.48 ± 0.80 | 1.41 ± 0.62 | 1.51 ± 0.63 | 0.635 (better) | 0.529 (worse) |
| HD (mm) | 4.68 ± 2.67 | 4.37 ± 2.04 | 4.85 ± 2.10 | 0.385 (better) | 0.143 (worse) |
| Precision | 0.9135 ± 0.0727 | 0.9235 ± 0.0582 | 0.9185 ± 0.0639 | 0.065 (better) | 0.433 (better) |
| Recall | 0.9408 ± 0.0446 | 0.9356 ± 0.0391 | 0.9309 ± 0.0418 | 0.040 * (worse) | 0.008 * (worse) |
| F1 | 0.9243 ± 0.0403 | 0.9278 ± 0.0327 | 0.9226 ± 0.0358 | 0.682 (better) | 0.503 (worse) |
| Accuracy | 0.9895 ± 0.0081 | 0.9901 ± 0.0063 | 0.9893 ± 0.0073 | 0.601 (better) | 0.477 (worse) |
| Sensitivity | 0.9408 ± 0.0446 | 0.9356 ± 0.0391 | 0.9309 ± 0.0418 | 0.040 * (worse) | 0.008 * (worse) |
| Specificity | 0.9932 ± 0.0072 | 0.9944 ± 0.0047 | 0.9940 ± 0.0056 | 0.059 (better) | 0.236 (better) |

### GOOD+MEDIUM quality, ED (n=85)
| Metric | U-Net | A2 | Final | p (A2 vs U-Net) | p (Final vs U-Net) |
|---|---|---|---|---|---|
| Dice | 0.9502 ± 0.0221 | 0.9512 ± 0.0204 | 0.9503 ± 0.0200 | 0.821 (better) | 0.538 (better) |
| IoU | 0.9060 ± 0.0388 | 0.9077 ± 0.0360 | 0.9060 ± 0.0355 | 0.828 (better) | 0.544 (better) |
| HD95 (mm) | 3.50 ± 1.69 | 3.55 ± 2.64 | 3.41 ± 1.57 | 0.564 (worse) | 0.506 (better) |
| ASD (mm) | 1.27 ± 0.53 | 1.25 ± 0.50 | 1.26 ± 0.46 | 0.897 (better) | 0.641 (better) |
| HD (mm) | 4.24 ± 1.84 | 4.22 ± 2.78 | 4.10 ± 1.69 | 0.493 (better) | 0.447 (better) |
| Precision | 0.9469 ± 0.0377 | 0.9495 ± 0.0413 | 0.9502 ± 0.0415 | 0.089 (better) | 0.033 * (better) |
| Recall | 0.9553 ± 0.0339 | 0.9551 ± 0.0321 | 0.9526 ± 0.0318 | 0.165 (worse) | 0.016 * (worse) |
| F1 | 0.9502 ± 0.0221 | 0.9512 ± 0.0204 | 0.9503 ± 0.0200 | 0.821 (better) | 0.538 (better) |
| Accuracy | 0.9895 ± 0.0051 | 0.9895 ± 0.0055 | 0.9894 ± 0.0052 | 0.925 (better) | 0.688 (worse) |
| Sensitivity | 0.9553 ± 0.0339 | 0.9551 ± 0.0321 | 0.9526 ± 0.0318 | 0.165 (worse) | 0.016 * (worse) |
| Specificity | 0.9935 ± 0.0049 | 0.9937 ± 0.0056 | 0.9941 ± 0.0052 | 0.112 (better) | 0.029 * (better) |

### GOOD+MEDIUM quality, ES (n=85)
| Metric | U-Net | A2 | Final | p (A2 vs U-Net) | p (Final vs U-Net) |
|---|---|---|---|---|---|
| Dice | 0.9297 ± 0.0379 | 0.9332 ± 0.0301 | 0.9274 ± 0.0336 | 0.821 (better) | 0.392 (worse) |
| IoU | 0.8708 ± 0.0631 | 0.8762 ± 0.0504 | 0.8663 ± 0.0554 | 0.835 (better) | 0.368 (worse) |
| HD95 (mm) | 3.55 ± 1.87 | 3.29 ± 1.35 | 3.74 ± 1.63 | 0.425 (better) | 0.220 (worse) |
| ASD (mm) | 1.32 ± 0.64 | 1.26 ± 0.47 | 1.37 ± 0.52 | 0.869 (better) | 0.317 (worse) |
| HD (mm) | 4.17 ± 1.97 | 3.89 ± 1.43 | 4.44 ± 1.79 | 0.405 (better) | 0.113 (worse) |
| Precision | 0.9237 ± 0.0682 | 0.9297 ± 0.0559 | 0.9237 ± 0.0633 | 0.345 (better) | 0.880 (better) |
| Recall | 0.9406 ± 0.0433 | 0.9401 ± 0.0363 | 0.9353 ± 0.0379 | 0.236 (worse) | 0.118 (worse) |
| F1 | 0.9297 ± 0.0379 | 0.9332 ± 0.0301 | 0.9274 ± 0.0336 | 0.821 (better) | 0.392 (worse) |
| Accuracy | 0.9909 ± 0.0048 | 0.9913 ± 0.0040 | 0.9904 ± 0.0049 | 0.925 (better) | 0.222 (worse) |
| Sensitivity | 0.9406 ± 0.0433 | 0.9401 ± 0.0363 | 0.9353 ± 0.0379 | 0.236 (worse) | 0.118 (worse) |
| Specificity | 0.9945 ± 0.0052 | 0.9951 ± 0.0036 | 0.9947 ± 0.0048 | 0.354 (better) | 0.956 (better) |

### Efficiency (same GPU only if the runs were trained on the same machine)
| | U-Net | A2 | Final |
|---|---|---|---|
| Params (M) | 1.94 | 3.05 | 3.05 |
| Training time (min) | 4.5 | 97.7 | 50.0 |
| Inference (ms per image/frame) | 6.0 | 2.7 | 2.9 |
| Peak GPU memory (GB) | 2.36 | 4.44 | 4.49 |
| Best val LV Dice | 0.9402 | 0.9425 | 0.9388 |

* = significant at p < 0.05 (paired Wilcoxon signed-rank, per image). Lower is better for HD95/ASD/HD; higher for the rest.
