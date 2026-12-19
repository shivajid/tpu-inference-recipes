# TPU Inference Recipes

Tested, production-oriented serving recipes, GKE/router manifests, and silicon benchmarks for running open-weight models on Google Cloud TPUs.

Every recipe here is backed by live TPU measurements—launch flags, memory budgets, routing settings, and the exact trade-offs between single-host serving, host-DRAM KV offloading, and prefill/decode disaggregation.

## Models

| Model | Params (Active) | TPU Hardware | Engine | Precision | Highlights | Recipe |
| --- | --- | --- | --- | --- | --- | --- |
| [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) | 594B (17B) | TPU v7x (4 / 8 / 16 chips) | [sglang-torchtpu](https://github.com/sgl-project/sglang-torchtpu) + [llm-d](https://github.com/llm-d/llm-d) | Packed NVFP4 W4A16 & Native FP8 W8A8 | 867–1,027 tok/s/chip decode; 16,238 tok/s/chip AgentX 256k w/ Raiden HiCache; 99–100% GSM8K | [models/inkling-2-small](models/inkling-2-small/) |

## Repository Structure

```text
tpu-inference-recipes/
└── models/
    └── <model-name>/
        ├── README.md        # Sizing, tuning notes, benchmarks, and charts
        ├── assets/          # Benchmark SVG charts
        ├── sglang/          # Server launch scripts (single-host, long-context, multi-host, P/D)
        └── gke-llmd/        # GKE TPU manifests and prefix-cache-aware llm-d router configs
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
