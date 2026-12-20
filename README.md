# TPU Inference Recipes

Serving configs and measured benchmarks for open-weight models on Google Cloud TPUs. Each model folder has the numbers first, then the launch scripts that produced them.

| Model | Hardware | Engine | Measured | Recipe |
| --- | --- | --- | --- | --- |
| [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) | TPU v7x, 4 to 16 chips | sglang-torchtpu | 867 to 1,027 decode tok/s per chip on one 4-chip host | [models/inkling-2-small](models/inkling-2-small/) |

Layout of a model folder:

```text
models/<model>/
  README.md    benchmarks, then configs
  sglang/      launch scripts
  gke-llmd/    GKE and router manifests
  assets/      charts
```

Apache 2.0, see [LICENSE](LICENSE).
