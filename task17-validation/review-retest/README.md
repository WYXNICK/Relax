# Task 17 review retest

This is the December 3 retest for [Relax PR #582](https://github.com/redai-studio/Relax/pull/582). All four timed runs used the source tree of [`5fb2290`](https://github.com/WYXNICK/Relax/commit/5fb22906a1a218473417354c8c274b47108603a1). The follow-up [`45c5022`](https://github.com/WYXNICK/Relax/commit/45c5022f3f71b8e33379a4d6edbd86f9ce5a0d55) changes only the launch documentation.

One cache-off/on pair per model ran on the same two H100 SXM 80 GB GPUs. Each run used the original high-reuse workload: eight repeated rows, global batch size 4, and 32 steps with a final checkpoint. The separate cache-corruption run is outside these timing comparisons. Model and dataset revisions are listed in the [original reproduction notes](../REPRODUCE.md).

| Model | Off samples/s | On samples/s | Steady throughput gain | Off job time (s) | On job time (s) | Whole-job throughput gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SenseNova | 1.3301 | 1.5329 | +15.25% | 250.476 | 229.085 | +9.34% |
| Qwen-Image-Edit | 0.9341 | 1.0431 | +11.67% | 275.707 | 258.192 | +6.78% |

Steady throughput counts 80 global samples over steps 13–32, including the final checkpoint. For each rank, the interval is the difference between its step 32 and step 12 completion times. Use the larger of the two intervals as the denominator. Whole-job throughput counts all 128 samples from submission to job completion. Both gains use the ratio of cache-on to cache-off throughput.

[Timing records](timings.json) contains all 64 per-rank measurements for each run, extracted from the training logs, and the recorded submission-to-completion time (`job_seconds`). The timing values are preserved at their recorded precision.
