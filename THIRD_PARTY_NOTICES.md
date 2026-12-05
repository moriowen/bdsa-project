# Third-party materials

This private research package has no blanket license covering all included material. Source code, benchmark texts, tokenizer metadata and runtime binaries retain their respective terms.

| Material | Source and retained license |
|---|---|
| KVCache-Factory and CUDA extension | Commit `94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0`; [Factory license](workspace/vendor/KVCache-Factory/LICENSE) and [extension license](workspace/vendor/KVCache-Factory/csrc/LICENSE) |
| LongBench evaluation code | Commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e`; [license](workspace/vendor/LongBench/LICENSE) |
| Benchmark source material | [zai-org/LongBench](https://huggingface.co/datasets/zai-org/LongBench), revision `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`; this publication includes only the 50 selected original contexts/references. The evaluation code's license does not establish the rights of every underlying article or code sample. |
| Llama 3 tokenizer and configuration | [Community License](old/third_party/META_LLAMA3_LICENSE.txt) and [Acceptable Use Policy](old/third_party/META_LLAMA3_USE_POLICY.md); model weights are not included. |
| FlashAttention and tiny_pkg wheels | Existing private `runtime-wheels-v1` assets; original licenses remain inside the wheels. Exact hashes are in the [reproduction instructions](experiment_a/REPRODUCE.md). |

Built with Meta Llama 3. Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved. Model-weight access requires each reader's own authorization. No credentials or authentication caches are included.

Historical license provenance remains in [old/third_party/sources.json](old/third_party/sources.json).
