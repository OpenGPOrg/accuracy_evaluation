# ornith-overnight-v1 (replicate 0)

Cache policy: `cold`.

## Coverage

- llama-cpp  633 ok
- opengp-single  633 ok
- dist-A-fp32-raw  633 ok
- dist-B-fp32-zstd  633 ok
- dist-C-fp16-fp32  633 ok
- dist-D-fp16-fp16  633 ok
- dist-E-fp16-zstd  633 ok

## parity

| Reference → candidate | Paired | Perplexity | Δ PPL | Logit KL / JS | Top-1 / 5 / 10 | 90% CI | First divergence | Verdict |
|---|---:|---|---|---|---|---|---|---|
| llama-cpp → opengp-single | 5/5 | 12.403 → 12.475 | +0.586% | 0.001742 / 0.0004511 | 96.0% / 96.0% / 97.2% | -1.435% to 2.613% | final_norm | INCONCLUSIVE |
| opengp-single → dist-A-fp32-raw | 5/5 | 12.475 → 12.475 | +0.000% | 0 / 0 | 100.0% / 100.0% / 100.0% | 0.000% to 0.000% | none | INCONCLUSIVE |
| dist-A-fp32-raw → dist-B-fp32-zstd | 5/5 | 12.475 → 12.475 | +0.000% | 0 / 0 | 100.0% / 100.0% / 100.0% | 0.000% to 0.000% | none | INCONCLUSIVE |
| dist-A-fp32-raw → dist-C-fp16-fp32 | 5/5 | 12.475 → 12.414 | -0.491% | 0.0006942 / 0.000168 | 100.0% / 97.6% / 100.0% | -1.139% to 0.124% | final_norm | INCONCLUSIVE |
| dist-C-fp16-fp32 → dist-D-fp16-fp16 | 5/5 | 12.414 → 12.428 | +0.116% | 2.219e-06 / 5.547e-07 | 100.0% / 100.0% / 100.0% | 0.045% to 0.180% | none | INCONCLUSIVE |
| dist-D-fp16-fp16 → dist-E-fp16-zstd | 5/5 | 12.428 → 12.428 | +0.000% | 0 / 0 | 100.0% / 100.0% / 100.0% | 0.000% to 0.000% | none | INCONCLUSIVE |
| llama-cpp → dist-A-fp32-raw | 5/5 | 12.403 → 12.475 | +0.586% | 0.001742 / 0.0004511 | 96.0% / 96.0% / 97.2% | -1.435% to 2.613% | final_norm | INCONCLUSIVE |
| llama-cpp → dist-B-fp32-zstd | 5/5 | 12.403 → 12.475 | +0.586% | 0.001742 / 0.0004511 | 96.0% / 96.0% / 97.2% | -1.435% to 2.613% | final_norm | INCONCLUSIVE |
| llama-cpp → dist-C-fp16-fp32 | 5/5 | 12.403 → 12.414 | +0.092% | 0.00173 / 0.0004224 | 96.0% / 94.4% / 97.2% | -2.068% to 2.191% | final_norm | INCONCLUSIVE |
| llama-cpp → dist-D-fp16-fp16 | 5/5 | 12.403 → 12.428 | +0.207% | 0.001732 / 0.0004226 | 96.0% / 94.4% / 97.2% | -1.981% to 2.381% | final_norm | INCONCLUSIVE |
| llama-cpp → dist-E-fp16-zstd | 5/5 | 12.403 → 12.428 | +0.207% | 0.001732 / 0.0004226 | 96.0% / 94.4% / 97.2% | -1.981% to 2.381% | final_norm | INCONCLUSIVE |

## ppl

| Reference → candidate | Paired | Perplexity | Δ PPL | Logit KL / JS | Top-1 / 5 / 10 | 90% CI | First divergence | Verdict |
|---|---:|---|---|---|---|---|---|---|
| llama-cpp → opengp-single | 128/128 | 8.750 → 8.750 | +0.008% | — | — | -0.036% to 0.088% | none | PASS |
| opengp-single → dist-A-fp32-raw | 128/128 | 8.750 → 8.750 | +0.000% | — | — | 0.000% to 0.000% | none | PASS |
| dist-A-fp32-raw → dist-B-fp32-zstd | 128/128 | 8.750 → 8.750 | +0.000% | — | — | 0.000% to 0.000% | none | PASS |
| dist-A-fp32-raw → dist-C-fp16-fp32 | 128/128 | 8.750 → 8.750 | -0.008% | — | — | -0.027% to 0.007% | none | PASS |
| dist-C-fp16-fp32 → dist-D-fp16-fp16 | 128/128 | 8.750 → 8.750 | +0.000% | — | — | -0.002% to 0.003% | none | PASS |
| dist-D-fp16-fp16 → dist-E-fp16-zstd | 128/128 | 8.750 → 8.750 | +0.000% | — | — | 0.000% to 0.000% | none | PASS |
| llama-cpp → dist-A-fp32-raw | 128/128 | 8.750 → 8.750 | +0.008% | — | — | -0.036% to 0.088% | none | PASS |
| llama-cpp → dist-B-fp32-zstd | 128/128 | 8.750 → 8.750 | +0.008% | — | — | -0.036% to 0.088% | none | PASS |
| llama-cpp → dist-C-fp16-fp32 | 128/128 | 8.750 → 8.750 | +0.001% | — | — | -0.042% to 0.068% | none | PASS |
| llama-cpp → dist-D-fp16-fp16 | 128/128 | 8.750 → 8.750 | +0.001% | — | — | -0.040% to 0.067% | none | PASS |
| llama-cpp → dist-E-fp16-zstd | 128/128 | 8.750 → 8.750 | +0.001% | — | — | -0.040% to 0.067% | none | PASS |

## arc_easy

| Reference → candidate | Paired | Scores | Change | Gains / losses | McNemar p | 90% CI (one-sided 95%) | Verdict |
|---|---:|---|---|---|---|---|---|
| llama-cpp → opengp-single | 100/100 | 66.00% → 67.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| opengp-single → dist-A-fp32-raw | 100/100 | 67.00% → 67.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-B-fp32-zstd | 100/100 | 67.00% → 67.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-C-fp16-fp32 | 100/100 | 67.00% → 67.00% | +0.00 pp | 1 / 1 | 1 | -3.47 to 3.47 pp | INCONCLUSIVE |
| dist-C-fp16-fp32 → dist-D-fp16-fp16 | 100/100 | 67.00% → 67.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-D-fp16-fp16 → dist-E-fp16-zstd | 100/100 | 67.00% → 67.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| llama-cpp → dist-A-fp32-raw | 100/100 | 66.00% → 67.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| llama-cpp → dist-B-fp32-zstd | 100/100 | 66.00% → 67.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| llama-cpp → dist-C-fp16-fp32 | 100/100 | 66.00% → 67.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| llama-cpp → dist-D-fp16-fp16 | 100/100 | 66.00% → 67.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| llama-cpp → dist-E-fp16-zstd | 100/100 | 66.00% → 67.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |

## arc_challenge

| Reference → candidate | Paired | Scores | Change | Gains / losses | McNemar p | 90% CI (one-sided 95%) | Verdict |
|---|---:|---|---|---|---|---|---|
| llama-cpp → opengp-single | 100/100 | 48.00% → 47.00% | -1.00 pp | 0 / 1 | 1 | -4.36 to 1.66 pp | INCONCLUSIVE |
| opengp-single → dist-A-fp32-raw | 100/100 | 47.00% → 47.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-B-fp32-zstd | 100/100 | 47.00% → 47.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-C-fp16-fp32 | 100/100 | 47.00% → 48.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| dist-C-fp16-fp32 → dist-D-fp16-fp16 | 100/100 | 48.00% → 48.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-D-fp16-fp16 → dist-E-fp16-zstd | 100/100 | 48.00% → 48.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| llama-cpp → dist-A-fp32-raw | 100/100 | 48.00% → 47.00% | -1.00 pp | 0 / 1 | 1 | -4.36 to 1.66 pp | INCONCLUSIVE |
| llama-cpp → dist-B-fp32-zstd | 100/100 | 48.00% → 47.00% | -1.00 pp | 0 / 1 | 1 | -4.36 to 1.66 pp | INCONCLUSIVE |
| llama-cpp → dist-C-fp16-fp32 | 100/100 | 48.00% → 48.00% | +0.00 pp | 1 / 1 | 1 | -3.47 to 3.47 pp | INCONCLUSIVE |
| llama-cpp → dist-D-fp16-fp16 | 100/100 | 48.00% → 48.00% | +0.00 pp | 1 / 1 | 1 | -3.47 to 3.47 pp | INCONCLUSIVE |
| llama-cpp → dist-E-fp16-zstd | 100/100 | 48.00% → 48.00% | +0.00 pp | 1 / 1 | 1 | -3.47 to 3.47 pp | INCONCLUSIVE |

## hellaswag

| Reference → candidate | Paired | Scores | Change | Gains / losses | McNemar p | 90% CI (one-sided 95%) | Verdict |
|---|---:|---|---|---|---|---|---|
| llama-cpp → opengp-single | 100/100 | 74.00% → 75.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| opengp-single → dist-A-fp32-raw | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-B-fp32-zstd | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-C-fp16-fp32 | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-C-fp16-fp32 → dist-D-fp16-fp16 | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-D-fp16-fp16 → dist-E-fp16-zstd | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| llama-cpp → dist-A-fp32-raw | 100/100 | 74.00% → 75.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| llama-cpp → dist-B-fp32-zstd | 100/100 | 74.00% → 75.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| llama-cpp → dist-C-fp16-fp32 | 100/100 | 74.00% → 75.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| llama-cpp → dist-D-fp16-fp16 | 100/100 | 74.00% → 75.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| llama-cpp → dist-E-fp16-zstd | 100/100 | 74.00% → 75.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |

## piqa

| Reference → candidate | Paired | Scores | Change | Gains / losses | McNemar p | 90% CI (one-sided 95%) | Verdict |
|---|---:|---|---|---|---|---|---|
| llama-cpp → opengp-single | 100/100 | 77.00% → 75.00% | -2.00 pp | 0 / 2 | 0.5 | -5.86 to 0.69 pp | INCONCLUSIVE |
| opengp-single → dist-A-fp32-raw | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-B-fp32-zstd | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-C-fp16-fp32 | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-C-fp16-fp32 → dist-D-fp16-fp16 | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-D-fp16-fp16 → dist-E-fp16-zstd | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| llama-cpp → dist-A-fp32-raw | 100/100 | 77.00% → 75.00% | -2.00 pp | 0 / 2 | 0.5 | -5.86 to 0.69 pp | INCONCLUSIVE |
| llama-cpp → dist-B-fp32-zstd | 100/100 | 77.00% → 75.00% | -2.00 pp | 0 / 2 | 0.5 | -5.86 to 0.69 pp | INCONCLUSIVE |
| llama-cpp → dist-C-fp16-fp32 | 100/100 | 77.00% → 75.00% | -2.00 pp | 0 / 2 | 0.5 | -5.86 to 0.69 pp | INCONCLUSIVE |
| llama-cpp → dist-D-fp16-fp16 | 100/100 | 77.00% → 75.00% | -2.00 pp | 0 / 2 | 0.5 | -5.86 to 0.69 pp | INCONCLUSIVE |
| llama-cpp → dist-E-fp16-zstd | 100/100 | 77.00% → 75.00% | -2.00 pp | 0 / 2 | 0.5 | -5.86 to 0.69 pp | INCONCLUSIVE |

## winogrande

| Reference → candidate | Paired | Scores | Change | Gains / losses | McNemar p | 90% CI (one-sided 95%) | Verdict |
|---|---:|---|---|---|---|---|---|
| llama-cpp → opengp-single | 100/100 | 76.00% → 75.00% | -1.00 pp | 0 / 1 | 1 | -4.36 to 1.66 pp | INCONCLUSIVE |
| opengp-single → dist-A-fp32-raw | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-B-fp32-zstd | 100/100 | 75.00% → 75.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-A-fp32-raw → dist-C-fp16-fp32 | 100/100 | 75.00% → 76.00% | +1.00 pp | 1 / 0 | 1 | -1.66 to 4.36 pp | INCONCLUSIVE |
| dist-C-fp16-fp32 → dist-D-fp16-fp16 | 100/100 | 76.00% → 76.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| dist-D-fp16-fp16 → dist-E-fp16-zstd | 100/100 | 76.00% → 76.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| llama-cpp → dist-A-fp32-raw | 100/100 | 76.00% → 75.00% | -1.00 pp | 0 / 1 | 1 | -4.36 to 1.66 pp | INCONCLUSIVE |
| llama-cpp → dist-B-fp32-zstd | 100/100 | 76.00% → 75.00% | -1.00 pp | 0 / 1 | 1 | -4.36 to 1.66 pp | INCONCLUSIVE |
| llama-cpp → dist-C-fp16-fp32 | 100/100 | 76.00% → 76.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| llama-cpp → dist-D-fp16-fp16 | 100/100 | 76.00% → 76.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |
| llama-cpp → dist-E-fp16-zstd | 100/100 | 76.00% → 76.00% | +0.00 pp | 0 / 0 | 1 | -2.63 to 2.63 pp | INCONCLUSIVE |

## Unified Evaluation Matrix (vs llama-cpp)

| Metric | llama-cpp | opengp-single | dist-A-fp32-raw | dist-B-fp32-zstd | dist-C-fp16-fp32 | dist-D-fp16-fp16 | dist-E-fp16-zstd |
|---|---:|---:|---:|---:|---:|---:|---:|
| Embedding cosine | Reference | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Final hidden RMSE | Reference | 0.10774 | 0.10774 | 0.10774 | 0.10239 | 0.10239 | 0.10239 |
| Logit KL (nats) | Reference | 0.0017417 | 0.0017417 | 0.0017417 | 0.0017301 | 0.001732 | 0.001732 |
| Logit JS (nats) | Reference | 0.00045107 | 0.00045107 | 0.00045107 | 0.00042237 | 0.00042258 | 0.00042258 |
| Top-1 agreement | Reference | 96.00% | 96.00% | 96.00% | 96.00% | 96.00% | 96.00% |
| Top-5 overlap | Reference | 96.00% | 96.00% | 96.00% | 94.40% | 94.40% | 94.40% |
| Top-10 overlap | Reference | 97.20% | 97.20% | 97.20% | 97.20% | 97.20% | 97.20% |
| Perplexity | 8.750 | 8.750 | 8.750 | 8.750 | 8.750 | 8.750 | 8.750 |
| Relative PPL increase | Reference | +0.008% | +0.008% | +0.008% | +0.001% | +0.001% | +0.001% |
| Task accuracy (pooled) | 68.20% (n=500) | 67.80% | 67.80% | 67.80% | 68.20% | 68.20% | 68.20% |
| Accuracy delta (pp) | Reference | -0.40 pp | -0.40 pp | -0.40 pp | +0.00 pp | +0.00 pp | +0.00 pp |
| First divergence | Reference | final_norm | final_norm | final_norm | final_norm | final_norm | final_norm |
