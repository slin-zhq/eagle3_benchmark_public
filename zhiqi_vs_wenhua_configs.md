# 對比配置

## `eagle3`

**聞華**

```bash
# llama3_1_8b
python -m eagle.evaluation.gen_ea_answer_llama3chat --ea-model-path jamesliu1/sglang-EAGLE3-Llama-3.1-Instruct-8B --base-model-path meta-llama/Llama-3.1-8B-Instruct --use_eagle3
```

**智奇**

```bash
# llama3_1_8b
   /root/zhiqi/eagle3_benchmark/venvs/eagle3/bin/python3 -m eagle.evaluation.gen_ea_answer_llama3chat --ea-model-path /root/zhiqi/eagle3_benchmark/models/sglang-EAGLE3-Llama-3.1-Instruct-8B --base-model-path /root/zhiqi/eagle3_benchmark/models/Meta-Llama-3.1-8B-Instruct --use_eagle3 --bench-name custom_mt_bench --answer-file /root/zhiqi/eagle3_benchmark/results/llama3_1_8b_eagle3-20251115_130915/eval_answers_run_1.jsonl --max-new-token 512 --question-end 1 --temperature 0.7 --num-choices 1

# qwen3_8b
   /root/zhiqi/eagle3_benchmark/venvs/eagle3/bin/python3 -m eagle.evaluation.gen_ea_answer_qwen3 --ea-model-path /root/zhiqi/eagle3_benchmark/models/qwen3_8b_eagle3 --base-model-path /root/zhiqi/eagle3_benchmark/models/Qwen3-8B --use-eagle3 --bench-name custom_mt_bench --answer-file /root/zhiqi/eagle3_benchmark/results/qwen3_8b_eagle3-20251115_130915/eval_answers_run_1.jsonl --max-new-token 512 --question-end 1 --temperature 0.7 --num-choices 1
```

## `vllm`

**聞華**

```bash
# llama3_1_8b
python -m vllm.entrypoints.openai.api_server --host 0.0.0.0 --port 30000 --model meta-llama/Llama-3.1-8B-Instruct --seed 42 --tensor_parallel_size 1 --gpu_memory_utilization 0.8 --max-model-len 16384
```

**智奇**

```yaml
vllm:
  gpu_memory_utilization: 0.8
  seed: 42
  max_model_len: 16384
  port: 30001
  vllm_mode: offline
```

```python
# Model loading (executed once)
llm = LLM(
    model=model_path,
    tensor_parallel_size=1,
    trust_remote_code=True,
    dtype='float16',
    gpu_memory_utilization=gpu_memory_utilization,
    max_model_len=max_model_len
)

# Inference (executed for each prompt/run combination)
outputs = llm.generate(
    [{"role": "user", "content": prompt}],
    sampling_params=SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        seed=seed
    )
)
```

## `eagle3_vllm`

**聞華**

```bash
# llama3_1_8b
python -m vllm.entrypoints.openai.api_server --host 0.0.0.0 --port 30000 --model meta-llama/Llama-3.1-8B-Instruct --seed 42 --speculative_config '{"model": "jamesliu1/sglang-EAGLE3-Llama-3.1-Instruct-8B", "num_speculative_tokens": 5, "method": "eagle3"}' --tensor_parallel_size 1 --gpu_memory_utilization 0.8 --max-model-len 16384

```

**智奇**

```yaml
vllm:
  gpu_memory_utilization: 0.8
  seed: 42
  max_model_len: 16384
  port: 30001
  vllm_mode: offline

eagle3_vllm:
  num_speculative_tokens: 5
  draft_tensor_parallel_size: 1
```

```python
# Speculative config setup
speculative_config = {
    "model": draft_model_path,
    "draft_tensor_parallel_size": draft_tensor_parallel_size,
    "num_speculative_tokens": num_speculative_tokens,
    "method": "eagle3",
}

# Model loading (executed once)
llm = LLM(
    model=model_path,
    tensor_parallel_size=1,
    trust_remote_code=True,
    dtype='float16',
    gpu_memory_utilization=gpu_memory_utilization,
    max_model_len=max_model_len,
    speculative_config=speculative_config
)

# Inference (executed for each prompt/run combination)
outputs = llm.generate(
    [{"role": "user", "content": prompt}],
    sampling_params=SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        seed=seed
    )
)
```

## `sglang`

**聞華**

```bash
# llama3_1_8b
python3 -m sglang.launch_server --model meta-llama/Llama-3.1-8B-Instruct
```

**智奇**

```bash
# llama3_1_8b
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server     --model-path "/root/zhiqi/eagle3_benchmark/models/Meta-Llama-3.1-8B-Instruct"     --tokenizer-path "/root/zhiqi/eagle3_benchmark/models/Meta-Llama-3.1-8B-Instruct"     --port 30000     --dtype float16     --mem-fraction-static 0.6     --max-prefill-tokens 16384     --cuda-graph-max-bs 2     --sampling-defaults openai     --served-model-name "llama3_1_8b"     --log-level warning     --log-requests --log-requests-level 2 --enable-request-time-stats-logging --collect-tokens-histogram

# qwen3_8b
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server     --model-path "/root/zhiqi/eagle3_benchmark/models/Qwen3-8B"     --tokenizer-path "/root/zhiqi/eagle3_benchmark/models/Qwen3-8B"     --port 30000     --dtype float16     --mem-fraction-static 0.6     --max-prefill-tokens 16384     --cuda-graph-max-bs 2     --sampling-defaults openai     --served-model-name "qwen3_8b"     --log-level warning     --log-requests --log-requests-level 2 --enable-request-time-stats-logging --collect-tokens-histogram
```

## `eagle3_sglang`

**聞華**

```bash
# llama3_1_8b
python3 -m sglang.launch_server --model meta-llama/Llama-3.1-8B-Instruct --speculative-algorithm EAGLE3 --speculative-draft-model-path jamesliu1/sglang-EAGLE3-Llama-3.1-Instruct-8B --speculative-num-steps 5 --speculative-eagle-topk 8 --speculative-num-draft-tokens 32 --mem-fraction 0.6 --cuda-graph-max-bs 2 --dtype float16 --log-level warning
```

**智奇**

```bash
# llama3_1_8b
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server     --model-path "/root/zhiqi/eagle3_benchmark/models/Meta-Llama-3.1-8B-Instruct"     --tokenizer-path "/root/zhiqi/eagle3_benchmark/models/Meta-Llama-3.1-8B-Instruct"     --port 30000     --dtype float16     --mem-fraction-static 0.6     --max-prefill-tokens 8192     --cuda-graph-max-bs 2     --sampling-defaults openai     --served-model-name "llama3_1_8b"     --log-level warning     --log-requests --log-requests-level 2 --enable-request-time-stats-logging --collect-tokens-histogram --disable-cuda-graph --speculative-algorithm EAGLE3 --speculative-num-steps 5 --speculative-eagle-topk 8 --speculative-draft-model-path "/root/zhiqi/eagle3_benchmark/models/sglang-EAGLE3-Llama-3.1-Instruct-8B" --speculative-num-draft-tokens 32

# qwen3_8b
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server     --model-path "/root/zhiqi/eagle3_benchmark/models/Qwen3-8B"     --tokenizer-path "/root/zhiqi/eagle3_benchmark/models/Qwen3-8B"     --port 30000     --dtype float16     --mem-fraction-static 0.6     --max-prefill-tokens 8192     --cuda-graph-max-bs 2     --sampling-defaults openai     --served-model-name "qwen3_8b"     --log-level warning     --log-requests --log-requests-level 2 --enable-request-time-stats-logging --collect-tokens-histogram --disable-cuda-graph --speculative-algorithm EAGLE3 --speculative-num-steps 5 --speculative-eagle-topk 8 --speculative-draft-model-path "/root/zhiqi/eagle3_benchmark/models/qwen3_8b_eagle3" --speculative-num-draft-tokens 32
```
