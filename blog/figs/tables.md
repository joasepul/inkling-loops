## fig1 released hops
| hops | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.28 | 0.97 | 1.00 | 0.35 | 0.77 | 1.00 | 0.99 | 1.00 | 1.00 |
| 2 | 0.11 | 0.70 | 0.97 | 0.34 | 0.40 | 0.87 | 0.81 | 0.93 | 0.88 |
| 3 | 0.03 | 0.34 | 0.82 | 0.08 | 0.19 | 0.35 | 0.47 | 0.58 | 0.59 |
| 4 | 0.04 | 0.28 | 0.61 | 0.04 | 0.19 | 0.24 | 0.28 | 0.31 | 0.34 |
| 5 | 0.02 | 0.25 | 0.38 | 0.01 | 0.20 | 0.23 | 0.22 | 0.23 | 0.28 |
| 6 | 0.03 | 0.23 | 0.36 | 0.03 | 0.14 | 0.25 | 0.23 | 0.17 | 0.25 |
| 8 | 0.01 | 0.19 | 0.28 | 0.00 | 0.12 | 0.16 | 0.27 | 0.14 | 0.23 |

## fig2 CoT GSM8K
| model | by K |
|---|---|
| Inkling-2-Mini (original) | K=3: 0.953 (201 tok) | K=4: 0.047 (1410 tok) | K=5: 0.281 (677 tok) | K=6: 0.938 (230 tok) |
| Fixed model, no CoT traces | K=3: 0.961 (153 tok) | K=4: 0.938 (118 tok) | K=6: 0.922 (100 tok) | K=8: 0.930 (110 tok) |
| Fixed model (released) | K=3: 0.961 (206 tok) | K=4: 0.961 (185 tok) | K=6: 0.961 (195 tok) | K=8: 0.945 (207 tok) |
| First attempt (sibling base) | K=3: 0.820 (72 tok) | K=4: 0.781 (69 tok) | K=6: 0.773 (67 tok) | K=8: 0.773 (64 tok) |
| Inkblot-2-mini | K=3: 0.953 (169 tok) | K=4: 0.969 (159 tok) | K=5: 0.930 (149 tok) | K=6: 0.938 (165 tok) | K=8: 0.930 (182 tok) |
| Variable-loop sibling | K=3: 0.945 (223 tok) | K=4: 0.953 (228 tok) | K=6: 0.953 (216 tok) | K=8: 0.969 (213 tok) |

## fig3 hop curves (K=1..)
| model | n | acc by K |
|---|---|---|
| Inkling-2-Mini (original) | 3 | 0.03 0.34 0.82 0.08 0.19 0.35 0.47 0.58 0.59 |
| Inkling-2-Mini (original) | 8 | 0.01 0.19 0.28 0.00 0.12 0.16 0.27 0.14 0.23 |
| Inkblot-2-mini | 3 | 0.23 0.35 0.93 0.89 0.74 0.47 0.46 0.45 0.43 0.40 0.37 0.44 0.43 0.37 0.37 0.39 |
| Inkblot-2-mini | 8 | 0.17 0.18 0.25 0.18 0.16 0.11 0.19 0.23 0.22 0.23 0.27 0.27 0.27 0.25 0.24 0.23 |
| Inkblot-2-mini | 16 | 0.06 0.13 0.20 0.21 0.07 0.11 0.14 0.23 0.22 0.24 0.26 0.27 0.26 0.23 0.24 0.22 |
| Inkblot-2-mini | 24 | 0.06 0.24 0.25 0.20 0.11 0.07 0.08 0.10 0.21 0.17 0.13 0.13 0.12 0.11 0.13 0.11 |
| First attempt (sibling base) | 3 | 0.97 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 |
| First attempt (sibling base) | 8 | 0.36 0.82 0.98 0.99 0.99 0.99 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 0.99 0.99 0.99 |
| First attempt (sibling base) | 16 | 0.21 0.20 0.58 0.84 0.93 0.93 0.92 0.93 0.92 0.91 0.90 0.90 0.89 0.89 0.89 0.89 0.89 0.89 0.89 0.89 |
| First attempt (sibling base) | 24 | 0.14 0.22 0.21 0.54 0.88 0.91 0.93 0.92 0.93 0.91 0.88 0.84 0.82 0.83 0.83 0.80 0.79 0.79 0.78 0.74 |
| Fixed model, no CoT traces | 3 | 0.61 0.99 0.99 0.99 0.99 0.99 0.99 0.99 0.98 0.98 0.99 0.99 0.99 0.99 0.99 0.99 |
| Fixed model, no CoT traces | 8 | 0.26 0.42 0.96 0.99 1.00 0.99 0.99 0.99 0.99 0.99 0.98 0.98 0.96 0.96 0.96 0.97 |
| Fixed model, no CoT traces | 16 | 0.23 0.15 0.29 0.66 0.86 0.95 0.97 0.95 0.95 0.95 0.92 0.92 0.91 0.89 0.85 0.85 |
| Fixed model, no CoT traces | 24 | 0.21 0.15 0.27 0.36 0.60 0.78 0.87 0.90 0.88 0.88 0.83 0.81 0.80 0.72 0.70 0.70 |
| Fixed model (released) | 3 | 0.70 1.00 1.00 1.00 1.00 0.99 0.99 0.99 0.99 0.99 0.99 0.99 0.99 0.99 0.99 0.99 |
| Fixed model (released) | 8 | 0.23 0.61 1.00 1.00 0.99 0.99 0.98 0.98 0.97 0.97 0.97 0.97 0.97 0.97 0.97 0.97 |
| Fixed model (released) | 16 | 0.27 0.19 0.61 0.91 0.96 0.96 0.96 0.90 0.89 0.87 0.82 0.84 0.82 0.82 0.82 0.80 |
| Fixed model (released) | 24 | 0.30 0.26 0.28 0.51 0.78 0.87 0.87 0.86 0.77 0.72 0.70 0.66 0.71 0.67 0.64 0.61 |

## fig4 natural tasks (K=1..)
| model | task | acc by K |
|---|---|---|
| Inkling-2-Mini (original) | MMLU (general knowledge) | 0.272 0.363 0.800 0.688 0.612 0.742 0.556 0.553 0.693 0.551 0.509 0.635 |
| Inkling-2-Mini (original) | ARC (science questions) | 0.250 0.347 0.935 0.895 0.830 0.917 0.815 0.830 0.890 0.792 0.767 0.830 |
| Inkling-2-Mini (original) | HellaSwag (commonsense) | 0.235 0.307 0.720 0.590 0.412 0.605 0.420 0.443 0.565 0.458 0.400 0.492 |
| Inkling-2-Mini (original) | CLUTRR (family relations) | 0.093 0.098 0.270 0.112 0.131 0.205 0.093 0.131 0.178 0.093 0.110 0.187 |
| Inkblot-2-mini | MMLU (general knowledge) | 0.268 0.409 0.791 0.788 0.740 0.698 0.649 0.647 0.654 0.646 0.642 0.642 |
| Inkblot-2-mini | ARC (science questions) | 0.282 0.435 0.938 0.930 0.897 0.863 0.845 0.840 0.838 0.825 0.828 0.835 |
| Inkblot-2-mini | HellaSwag (commonsense) | 0.225 0.268 0.645 0.627 0.545 0.497 0.465 0.470 0.460 0.470 0.465 0.463 |
| Inkblot-2-mini | CLUTRR (family relations) | 0.108 0.079 0.226 0.224 0.226 0.181 0.106 0.108 0.100 0.100 0.098 0.095 |
| Fixed model, no CoT traces | MMLU (general knowledge) | 0.488 0.735 0.789 0.798 0.796 0.791 0.804 0.800 0.789 0.789 0.782 0.784 |
| Fixed model, no CoT traces | ARC (science questions) | 0.588 0.897 0.945 0.950 0.945 0.935 0.930 0.925 0.920 0.927 0.927 0.922 |
| Fixed model, no CoT traces | HellaSwag (commonsense) | 0.380 0.625 0.703 0.710 0.695 0.705 0.730 0.713 0.718 0.718 0.710 0.715 |
| Fixed model, no CoT traces | CLUTRR (family relations) | 0.071 0.127 0.315 0.328 0.293 0.280 0.276 0.264 0.255 0.247 0.245 0.249 |
| Fixed model (released) | MMLU (general knowledge) | 0.367 0.721 0.788 0.798 0.796 0.795 0.789 0.782 0.779 0.775 0.777 0.774 |
| Fixed model (released) | ARC (science questions) | 0.432 0.885 0.955 0.955 0.943 0.932 0.925 0.930 0.920 0.917 0.922 0.922 |
| Fixed model (released) | HellaSwag (commonsense) | 0.273 0.595 0.690 0.698 0.685 0.688 0.705 0.698 0.703 0.700 0.698 0.700 |
| Fixed model (released) | CLUTRR (family relations) | 0.079 0.108 0.278 0.270 0.259 0.261 0.257 0.255 0.247 0.237 0.245 0.241 |

## fig5 published multi-hop (K=1..12)
| model | task | acc by K |
|---|---|---|
| Inkling-2-Mini (original) | Boolean expressions | 0.584 0.612 0.744 0.668 0.576 0.516 0.532 0.540 0.548 0.508 0.508 0.548 |
| Inkling-2-Mini (original) | Logical deduction | 0.219 0.415 0.757 0.563 0.316 0.620 0.344 0.339 0.593 0.393 0.400 0.584 |
| Inkling-2-Mini (original) | Object tracking | 0.211 0.233 0.248 0.247 0.235 0.216 0.233 0.232 0.223 0.221 0.220 0.227 |
| Inkling-2-Mini (original) | MuSiQue (2-4 linked facts) | 0.000 0.000 0.418 0.000 0.009 0.238 0.013 0.042 0.289 0.029 0.024 0.233 |
| Inkblot-2-mini | Boolean expressions | 0.580 0.636 0.716 0.716 0.704 0.592 0.588 0.612 0.632 0.616 0.620 0.604 |
| Inkblot-2-mini | Logical deduction | 0.232 0.377 0.743 0.745 0.656 0.547 0.461 0.429 0.441 0.435 0.429 0.427 |
| Inkblot-2-mini | Object tracking | 0.244 0.237 0.209 0.231 0.216 0.192 0.207 0.204 0.215 0.217 0.207 0.219 |
| Inkblot-2-mini | MuSiQue (2-4 linked facts) | 0.000 0.029 0.433 0.422 0.353 0.242 0.231 0.242 0.244 0.222 0.224 0.229 |
| Variable-loop sibling | Boolean expressions | 0.612 0.616 0.676 0.660 0.632 0.620 0.648 0.640 0.648 0.648 0.656 0.644 |
| Variable-loop sibling | Logical deduction | 0.475 0.624 0.637 0.693 0.697 0.696 0.693 0.699 0.696 0.701 0.691 0.708 |
| Variable-loop sibling | Object tracking | 0.209 0.212 0.204 0.216 0.213 0.215 0.215 0.213 0.213 0.215 0.217 0.216 |
| Variable-loop sibling | MuSiQue (2-4 linked facts) | 0.376 0.440 0.516 0.507 0.509 0.502 0.498 0.487 0.491 0.489 0.493 0.482 |
| Fixed model, no CoT traces | Boolean expressions | 0.664 0.780 0.780 0.796 0.796 0.800 0.788 0.788 0.784 0.776 0.776 0.788 |
| Fixed model, no CoT traces | Logical deduction | 0.367 0.632 0.789 0.796 0.809 0.796 0.787 0.788 0.775 0.776 0.783 0.776 |
| Fixed model, no CoT traces | Object tracking | 0.203 0.227 0.303 0.304 0.299 0.269 0.267 0.265 0.256 0.257 0.263 0.260 |
| Fixed model, no CoT traces | MuSiQue (2-4 linked facts) | 0.087 0.313 0.531 0.498 0.484 0.482 0.469 0.467 0.451 0.440 0.444 0.449 |
| Fixed model (released) | Boolean expressions | 0.672 0.732 0.736 0.764 0.768 0.780 0.784 0.792 0.796 0.792 0.800 0.808 |
| Fixed model (released) | Logical deduction | 0.339 0.640 0.807 0.815 0.807 0.792 0.796 0.789 0.789 0.781 0.785 0.777 |
| Fixed model (released) | Object tracking | 0.212 0.265 0.363 0.379 0.349 0.325 0.329 0.313 0.304 0.309 0.284 0.292 |
| Fixed model (released) | MuSiQue (2-4 linked facts) | 0.044 0.227 0.522 0.513 0.507 0.491 0.478 0.473 0.469 0.471 0.467 0.473 |

## fig6 LoopRes off-depth (left)
| rule | steps | reply NLL | WikiText ppl |
|---|---|---|---|
| clamp | 1 | 3.943 | 70.31 |
| clamp | 2 | 1.016 | 15.37 |
| clamp | 3 | 0.294 | 14.31 |
| clamp | 4 | 0.333 | 14.97 |
| clamp | 5 | 0.545 | 18.98 |
| clamp | 6 | 0.901 | 26.27 |
| clamp | 8 | 1.469 | 45.74 |
| cycle | 1 | 3.943 | 70.31 |
| cycle | 2 | 1.016 | 15.37 |
| cycle | 3 | 0.294 | 14.31 |
| cycle | 4 | 0.310 | 14.64 |
| cycle | 5 | 0.702 | 21.68 |
| cycle | 6 | 0.591 | 17.51 |
| cycle | 8 | 0.893 | 25.74 |

## fig6 LoopRes GSM8K (right; n=50, greedy, max 4096 new tokens)
| steps | acc strict | acc lenient | thinking finished |
|---|---|---|---|
| 3 | 0.72 | 0.76 | 0.72 |
| 4 | 0.64 | 0.68 | 0.66 |
| 5 | 0.08 | 0.14 | 0.08 |
| 6 | 0.00 | 0.00 | 0.00 |

## fig7 relative change per pass, p = 2, 3, ...
| model | values |
|---|---|
| Inkling-2-Mini (original) | 0.397 1.352 1.326 0.492 1.203 1.202 0.469 1.168 1.190 |
| Variable-loop sibling | 0.485 0.341 0.160 0.105 0.083 0.070 0.063 0.059 0.056 |
| Inkblot-2-mini | 0.400 1.325 0.395 0.282 0.205 0.162 0.136 0.140 0.126 0.112 0.125 |
| Fixed model, no CoT traces | 0.392 1.104 0.322 0.188 0.115 0.086 0.071 0.063 0.058 0.056 0.053 |
| Fixed model (released) | 0.397 1.160 0.413 0.213 0.123 0.090 0.072 0.063 0.057 0.056 0.054 |

## fig8 cosine between consecutive loops (from cos_end)
| model | cos(p, p+1), p = 1.. |
|---|---|
| Inkling-2-Mini (original) | 0.930 0.138 0.355 0.874 0.302 0.403 0.887 0.333 0.411 |
| Variable-loop sibling | 0.936 0.945 0.988 0.994 0.996 0.997 0.997 0.997 0.998 |
| Inkblot-2-mini | 0.929 0.180 0.934 0.961 0.976 0.985 0.989 0.987 0.990 0.992 0.989 |
| Fixed model (released) | 0.934 0.421 0.919 0.977 0.991 0.995 0.997 0.997 0.998 0.998 0.998 |
