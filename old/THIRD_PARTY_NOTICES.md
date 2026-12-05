# Third-party materials

This repository is a private research evidence package. No blanket license is assigned to all bundled material. Original project work, third-party code, benchmark source texts, model metadata, and runtime binaries retain their respective terms.

| Material | Source and retained terms |
|---|---|
| KVCache-Factory | [Upstream](https://github.com/Zefan-Cai/KVCache-Factory), pinned commit `94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0`; [MIT license](main/workspace/vendor/KVCache-Factory/LICENSE) retained with each source snapshot |
| Factory CUDA extension | Included `csrc` source and its license; the exact built wheel also includes a license |
| LongBench code | [Upstream](https://github.com/THUDM/LongBench), pinned commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e`; [MIT license](main/workspace/vendor/LongBench/LICENSE) retained |
| Benchmark subset | [zai-org/LongBench](https://huggingface.co/datasets/zai-org/LongBench), pinned revision recorded in the protocol and dataset audit; only the exact `multifieldqa_en` subset is included. Do not infer that all underlying articles/passages are MIT-licensed solely from the evaluation code's license |
| Llama 3 tokenizer/configuration | [Meta Llama 3](https://github.com/meta-llama/llama3); [Community License](third_party/META_LLAMA3_LICENSE.txt) and [Acceptable Use Policy](third_party/META_LLAMA3_USE_POLICY.md) retained. Model weight files are not included |
| FlashAttention 2.6.3 | [Upstream](https://github.com/Dao-AILab/flash-attention); the exact wheel includes its BSD license and is stored in a private Release |

Built with Meta Llama 3.

Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.

Model-weight reproduction requires the reader's own authorized access and compliance with the model's terms. Credentials and personal authentication caches are never part of the package. Attribution in this repository is not a grant of additional rights over source documents.

Downloaded license provenance and hashes are recorded in [`third_party/sources.json`](third_party/sources.json). Runtime-wheel hashes are in [`third_party/RUNTIME_WHEELS.md`](third_party/RUNTIME_WHEELS.md) and the original manifests.
