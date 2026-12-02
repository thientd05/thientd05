# Ta Dinh Thien

Computer Science student at Hanoi University of Science and Technology (graduating Aug 2027).
I work on **LLM inference optimization**: profiling where GPU time goes and removing the bottleneck, from engine
configuration down to custom kernels.

## Featured

### [serving-rag](https://github.com/thientd05/serving-rag): LLM inference optimization on one NVIDIA L4

Qwen3-30B-A3B (INT4 MoE) on vLLM, optimized for the highest request rate that meets a latency SLO on a production
RAG workload.

- **+54 % throughput under SLO** over a tuned vLLM baseline (0.354 → 0.545 req/s, same machine)
- **GQA-grouped Triton decode-attention kernel**: up to 3.9× faster per layer (22 → 85 GB/s); vLLM's kernel
  dequantized every KV head 8× under GQA. Plugged in through vLLM's attention backend registry, no fork.
- **KV cache 3.1× smaller** (4-bit TurboQuant) with no measurable accuracy drop on 5,000 multi-hop QA questions
- **Root-caused a silent vLLM bug** that corrupted ~10 % of answers under chunked prefill

### [tinyML](https://github.com/thientd05/tinyML): ECG anomaly detection on an ESP32

Six model families compared under hard device limits (latency ≤ 100 ms per beat, flash ≤ 2 MB, RAM ≤ 64 KB,
recall ≥ 0.95), exported to plain C and benchmarked on the microcontroller.

### In progress: [llm-kernels-from-scratch](https://github.com/thientd05/llm-kernels-from-scratch)

GPU kernels for LLM inference written from scratch (reduction, softmax, GEMM, FlashAttention, paged decode
attention), each version measured against PyTorch / cuBLAS.

## Tools

C++ · CUDA · Triton · Python · vLLM · PyTorch · Nsight Systems · Nsight Compute

## Contact

[thien.td235839@gmail.com](mailto:thien.td235839@gmail.com) · [LinkedIn](https://www.linkedin.com/in/dinh-thien-ta-6b291638b/)
