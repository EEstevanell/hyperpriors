# Transformers Manifest Coverage

Rows: 125

## Family Mapping

| Task | Primary Family Surface |
| --- | --- |
| embedding | encoder-embedding |
| text-classification | compatibility-only text-classification |
| token-classification | token-classifier |
| text-generation | decoder-generation |
| text-generation-conditional | encoder-decoder-generation |

## Status by Task

| Task | Status | Count |
| --- | --- | ---: |
| embedding | config-unavailable | 3 |
| embedding | ok | 32 |
| text-classification | config-unavailable | 2 |
| text-classification | ok | 5 |
| token-classification | config-unavailable | 2 |
| token-classification | missing-task-head | 1 |
| token-classification | ok | 2 |
| text-generation | ok | 64 |
| text-generation-conditional | ok | 14 |

## Notes

- `ok` rows are eligible for wrapper generation.
- `gated` / `private` rows are retained in manifest but skipped by builder.
- `heavy` tagging is kept in manifest for downstream filtering.
- Bucket policy: `active` means status=`ok` and not heavy, `heavy` means status=`ok` plus heavy tag, and `inactive` means any non-`ok` status.

## Integrable Models (status=ok)

### embedding
- `Alibaba-NLP/gte-modernbert-base`
- `PlanTL-GOB-ES/roberta-base-bne`
- `albert-base-v1`
- `albert-large-v1`
- `albert-xlarge-v1`
- `albert-xxlarge-v1`
- `bert-base-cased`
- `bert-base-multilingual-cased`
- `bert-base-multilingual-uncased`
- `bert-base-uncased`
- `bert-large-cased`
- `bert-large-uncased`
- `distilbert-base-cased`
- `distilbert-base-multilingual-cased`
- `distilbert-base-uncased`
- `google/electra-base-discriminator`
- `google/electra-large-discriminator`
- `google/electra-small-discriminator`
- `intfloat/e5-base-v2`
- `intfloat/multilingual-e5-base`
- `intfloat/multilingual-e5-large-instruct`
- `jinaai/jina-embeddings-v3`
- `microsoft/deberta-base`
- `microsoft/deberta-v3-base`
- `microsoft/mdeberta-v3-base`
- `nomic-ai/nomic-embed-text-v1.5`
- `pysentimiento/robertuito-base-uncased`
- `roberta-base`
- `roberta-large`
- `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
- `xlm-roberta-base`
- `xlm-roberta-large`

### text-classification
- `bhadresh-savani/bert-base-uncased-emotion`
- `finiteautomata/bertweet-base-sentiment-analysis`
- `siebert/sentiment-roberta-large-english`
- `sshleifer/tiny-distilbert-base-uncased-finetuned-sst-2-english`
- `textattack/bert-base-uncased-imdb`

### token-classification
- `Davlan/bert-base-multilingual-cased-ner-hrl`
- `elastic/distilbert-base-cased-finetuned-conll03-english`

### text-generation
- `Qwen/Qwen2.5-1.5B-Instruct`
- `Qwen/Qwen2.5-14B-Instruct`
- `Qwen/Qwen2.5-32B-Instruct`
- `Qwen/Qwen2.5-3B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`
- `deepseek-ai/DeepSeek-V2-Lite`
- `google/gemma-2-27b-it`
- `google/gemma-2-2b-it`
- `google/gemma-2-9b-it`
- `google/gemma-scope-2-12b-it`
- `google/gemma-scope-2-12b-pt`
- `google/gemma-scope-2-1b-it`
- `google/gemma-scope-2-1b-pt`
- `google/gemma-scope-2-270m-it`
- `google/gemma-scope-2-270m-pt`
- `google/gemma-scope-2-27b-it`
- `google/gemma-scope-2-27b-pt`
- `google/gemma-scope-2-4b-it`
- `google/gemma-scope-2-4b-pt`
- `google/gemma-scope-27b-pt-res`
- `google/gemma-scope-2b-pt-att`
- `google/gemma-scope-2b-pt-mlp`
- `google/gemma-scope-2b-pt-res`
- `google/gemma-scope-2b-pt-transcoders`
- `google/gemma-scope-9b-it-res`
- `google/gemma-scope-9b-pt-att`
- `google/gemma-scope-9b-pt-mlp`
- `google/gemma-scope-9b-pt-res`
- `gpt2`
- `gpt2-large`
- `gpt2-medium`
- `gpt2-xl`
- `meta-llama/Llama-3.1-70B`
- `meta-llama/Llama-3.1-70B-Instruct`
- `meta-llama/Llama-3.1-8B`
- `meta-llama/Llama-3.1-8B-Instruct`
- `meta-llama/Llama-3.2-1B`
- `meta-llama/Llama-3.2-1B-Instruct`
- `meta-llama/Llama-3.2-3B`
- `meta-llama/Llama-3.2-3B-Instruct`
- `meta-llama/Llama-4-Maverick-17B-128E-Instruct`
- `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8`
- `meta-llama/Llama-4-Maverick-17B-128E-Instruct-Original`
- `meta-llama/Llama-4-Scout-17B-16E-Instruct`
- `meta-llama/Llama-4-Scout-17B-16E-Instruct-Original`
- `microsoft/Phi-3-medium-4k-instruct`
- `microsoft/Phi-3.5-mini-instruct`
- `microsoft/Phi-4`
- `microsoft/Phi-4-mini-instruct`
- `microsoft/Phi-4-reasoning`
- `mistralai/Mistral-7B-Instruct-v0.1`
- `mistralai/Mistral-7B-Instruct-v0.2`
- `mistralai/Mistral-7B-v0.1`
- `mistralai/Mistral-Nemo-Base-2407`
- `mistralai/Mistral-Nemo-Instruct-2407`
- `mistralai/Mistral-Nemo-Instruct-FP8-2407`
- `mistralai/Mixtral-8x7B-Instruct-v0.1`
- `sshleifer/tiny-gpt2`

### text-generation-conditional
- `facebook/bart-base`
- `facebook/bart-large`
- `facebook/bart-large-cnn`
- `google-t5/t5-11b`
- `google-t5/t5-3b`
- `google-t5/t5-base`
- `google-t5/t5-large`
- `google-t5/t5-small`
- `google/flan-t5-base`
- `google/flan-t5-large`
- `google/flan-t5-small`
- `google/flan-t5-xl`
- `google/flan-t5-xxl`
- `hf-internal-testing/tiny-random-T5ForConditionalGeneration`

## Resource Profile

| Model | Task | Family | Params | Context Window | Resource Modes |
| --- | --- | --- | ---: | ---: | --- |
| `Alibaba-NLP/gte-modernbert-base` | embedding | encoder-embedding | 149M | 8192 | `['fp32', 'bf16', 'fp16']` |
| `Davlan/bert-base-multilingual-cased-ner-hrl` | token-classification | token-classifier | 177M | 512 | `['fp32', 'bf16', 'fp16']` |
| `PlanTL-GOB-ES/roberta-base-bne` | embedding | encoder-embedding |  | 512 | `['fp32', 'bf16', 'fp16']` |
| `Qwen/Qwen2.5-1.5B-Instruct` | text-generation | decoder-generation | 1.5B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `Qwen/Qwen2.5-14B-Instruct` | text-generation | decoder-generation | 15B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `Qwen/Qwen2.5-32B-Instruct` | text-generation | decoder-generation | 32B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `Qwen/Qwen2.5-3B-Instruct` | text-generation | decoder-generation | 3.1B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `Qwen/Qwen2.5-7B-Instruct` | text-generation | decoder-generation | 7.6B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | text-generation | decoder-generation | 1.1B | 2048 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `albert-base-v1` | embedding | encoder-embedding | 12M | 512 | `['fp32', 'bf16', 'fp16']` |
| `albert-large-v1` | embedding | encoder-embedding | 18M | 512 | `['fp32', 'bf16', 'fp16']` |
| `albert-xlarge-v1` | embedding | encoder-embedding | 59M | 512 | `['fp32', 'bf16', 'fp16']` |
| `albert-xxlarge-v1` | embedding | encoder-embedding | 223M | 512 | `['fp32', 'bf16', 'fp16']` |
| `bert-base-cased` | embedding | encoder-embedding | 109M | 512 | `['fp32', 'bf16', 'fp16']` |
| `bert-base-multilingual-cased` | embedding | encoder-embedding | 179M | 512 | `['fp32', 'bf16', 'fp16']` |
| `bert-base-multilingual-uncased` | embedding | encoder-embedding | 167M | 512 | `['fp32', 'bf16', 'fp16']` |
| `bert-base-uncased` | embedding | encoder-embedding | 110M | 512 | `['fp32', 'bf16', 'fp16']` |
| `bert-large-cased` | embedding | encoder-embedding | 335M | 512 | `['fp32', 'bf16', 'fp16']` |
| `bert-large-uncased` | embedding | encoder-embedding | 336M | 512 | `['fp32', 'bf16', 'fp16']` |
| `bhadresh-savani/bert-base-uncased-emotion` | text-classification | compatibility-only text-classification | 109M | 512 | `['fp32', 'bf16', 'fp16']` |
| `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | text-generation | decoder-generation | 8.0B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | text-generation | decoder-generation | 1.8B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` | text-generation | decoder-generation | 15B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | text-generation | decoder-generation | 33B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | text-generation | decoder-generation | 7.6B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `deepseek-ai/DeepSeek-V2-Lite` | text-generation | decoder-generation | 16B | 163840 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `distilbert-base-cased` | embedding | encoder-embedding | 66M | 512 | `['fp32', 'bf16', 'fp16']` |
| `distilbert-base-multilingual-cased` | embedding | encoder-embedding | 135M | 512 | `['fp32', 'bf16', 'fp16']` |
| `distilbert-base-uncased` | embedding | encoder-embedding | 67M | 512 | `['fp32', 'bf16', 'fp16']` |
| `elastic/distilbert-base-cased-finetuned-conll03-english` | token-classification | token-classifier | 65M | 512 | `['fp32', 'bf16', 'fp16']` |
| `facebook/bart-base` | text-generation-conditional | encoder-decoder-generation | 139M | 1024 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `facebook/bart-large` | text-generation-conditional | encoder-decoder-generation | 406M | 1024 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `facebook/bart-large-cnn` | text-generation-conditional | encoder-decoder-generation | 406M | 1024 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `finiteautomata/bertweet-base-sentiment-analysis` | text-classification | compatibility-only text-classification | 135M | 130 | `['fp32', 'bf16', 'fp16']` |
| `google-t5/t5-11b` | text-generation-conditional | encoder-decoder-generation | 11B | 512 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google-t5/t5-3b` | text-generation-conditional | encoder-decoder-generation | 2.9B | 512 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google-t5/t5-base` | text-generation-conditional | encoder-decoder-generation | 223M | 512 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google-t5/t5-large` | text-generation-conditional | encoder-decoder-generation | 738M | 512 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google-t5/t5-small` | text-generation-conditional | encoder-decoder-generation | 61M | 512 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/electra-base-discriminator` | embedding | encoder-embedding | 109M | 512 | `['fp32', 'bf16', 'fp16']` |
| `google/electra-large-discriminator` | embedding | encoder-embedding | 334M | 512 | `['fp32', 'bf16', 'fp16']` |
| `google/electra-small-discriminator` | embedding | encoder-embedding | 13M | 512 | `['fp32', 'bf16', 'fp16']` |
| `google/flan-t5-base` | text-generation-conditional | encoder-decoder-generation | 248M | 512 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/flan-t5-large` | text-generation-conditional | encoder-decoder-generation | 783M | 512 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/flan-t5-small` | text-generation-conditional | encoder-decoder-generation | 77M | 512 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/flan-t5-xl` | text-generation-conditional | encoder-decoder-generation | 2.8B | 512 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/flan-t5-xxl` | text-generation-conditional | encoder-decoder-generation | 11B |  | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-2-27b-it` | text-generation | decoder-generation | 27B | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-2-2b-it` | text-generation | decoder-generation | 2.6B | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-2-9b-it` | text-generation | decoder-generation | 9.2B | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-12b-it` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-12b-pt` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-1b-it` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-1b-pt` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-270m-it` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-270m-pt` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-27b-it` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-27b-pt` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-4b-it` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2-4b-pt` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-27b-pt-res` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2b-pt-att` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2b-pt-mlp` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2b-pt-res` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-2b-pt-transcoders` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-9b-it-res` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-9b-pt-att` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-9b-pt-mlp` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `google/gemma-scope-9b-pt-res` | text-generation | decoder-generation |  | 8192 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `gpt2` | text-generation | decoder-generation | 137M | 1024 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `gpt2-large` | text-generation | decoder-generation | 812M | 1024 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `gpt2-medium` | text-generation | decoder-generation | 380M | 1024 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `gpt2-xl` | text-generation | decoder-generation | 1.6B | 1024 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `hf-internal-testing/tiny-random-T5ForConditionalGeneration` | text-generation-conditional | encoder-decoder-generation | 1M |  | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `intfloat/e5-base-v2` | embedding | encoder-embedding | 109M | 512 | `['fp32', 'bf16', 'fp16']` |
| `intfloat/multilingual-e5-base` | embedding | encoder-embedding | 278M | 514 | `['fp32', 'bf16', 'fp16']` |
| `intfloat/multilingual-e5-large-instruct` | embedding | encoder-embedding | 560M | 514 | `['fp32', 'bf16', 'fp16']` |
| `jinaai/jina-embeddings-v3` | embedding | encoder-embedding | 572M | 8194 | `['fp32', 'bf16', 'fp16']` |
| `meta-llama/Llama-3.1-70B` | text-generation | decoder-generation | 71B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-3.1-70B-Instruct` | text-generation | decoder-generation | 71B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-3.1-8B` | text-generation | decoder-generation | 8.0B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-3.1-8B-Instruct` | text-generation | decoder-generation | 8.0B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-3.2-1B` | text-generation | decoder-generation | 1.2B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-3.2-1B-Instruct` | text-generation | decoder-generation | 1.2B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-3.2-3B` | text-generation | decoder-generation | 3.2B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-3.2-3B-Instruct` | text-generation | decoder-generation | 3.2B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | text-generation | decoder-generation | 402B |  | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` | text-generation | decoder-generation | 402B |  | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-4-Maverick-17B-128E-Instruct-Original` | text-generation | decoder-generation |  | 2048 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` | text-generation | decoder-generation | 17B |  | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `meta-llama/Llama-4-Scout-17B-16E-Instruct-Original` | text-generation | decoder-generation |  | 2048 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `microsoft/Phi-3-medium-4k-instruct` | text-generation | decoder-generation | 14B | 4096 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `microsoft/Phi-3.5-mini-instruct` | text-generation | decoder-generation | 3.8B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `microsoft/Phi-4` | text-generation | decoder-generation | 14B | 16384 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `microsoft/Phi-4-mini-instruct` | text-generation | decoder-generation | 3.8B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `microsoft/Phi-4-reasoning` | text-generation | decoder-generation | 14B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `microsoft/deberta-base` | embedding | encoder-embedding | 139M | 512 | `['fp32', 'bf16', 'fp16']` |
| `microsoft/deberta-v3-base` | embedding | encoder-embedding | 184M | 512 | `['fp32', 'bf16', 'fp16']` |
| `microsoft/mdeberta-v3-base` | embedding | encoder-embedding | 278M | 512 | `['fp32', 'bf16', 'fp16']` |
| `mistralai/Mistral-7B-Instruct-v0.1` | text-generation | decoder-generation | 7.0B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `mistralai/Mistral-7B-Instruct-v0.2` | text-generation | decoder-generation | 7.2B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `mistralai/Mistral-7B-v0.1` | text-generation | decoder-generation | 7.2B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `mistralai/Mistral-Nemo-Base-2407` | text-generation | decoder-generation | 12B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `mistralai/Mistral-Nemo-Instruct-2407` | text-generation | decoder-generation | 12B | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `mistralai/Mistral-Nemo-Instruct-FP8-2407` | text-generation | decoder-generation |  | 131072 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` | text-generation | decoder-generation | 47B | 32768 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `nomic-ai/nomic-embed-text-v1.5` | embedding | encoder-embedding | 137M | 2048 | `['fp32', 'bf16', 'fp16']` |
| `pysentimiento/robertuito-base-uncased` | embedding | encoder-embedding | 109M | 130 | `['fp32', 'bf16', 'fp16']` |
| `roberta-base` | embedding | encoder-embedding | 125M | 514 | `['fp32', 'bf16', 'fp16']` |
| `roberta-large` | embedding | encoder-embedding | 355M | 514 | `['fp32', 'bf16', 'fp16']` |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | embedding | encoder-embedding | 278M | 514 | `['fp32', 'bf16', 'fp16']` |
| `siebert/sentiment-roberta-large-english` | text-classification | compatibility-only text-classification | 355M | 514 | `['fp32', 'bf16', 'fp16']` |
| `sshleifer/tiny-distilbert-base-uncased-finetuned-sst-2-english` | text-classification | compatibility-only text-classification | 0M | 512 | `['fp32', 'bf16', 'fp16']` |
| `sshleifer/tiny-gpt2` | text-generation | decoder-generation | 0M | 1024 | `['fp32', 'bf16', 'fp16', 'int8', 'int4']` |
| `textattack/bert-base-uncased-imdb` | text-classification | compatibility-only text-classification | 109M | 512 | `['fp32', 'bf16', 'fp16']` |
| `xlm-roberta-base` | embedding | encoder-embedding | 279M | 514 | `['fp32', 'bf16', 'fp16']` |
| `xlm-roberta-large` | embedding | encoder-embedding | 561M | 514 | `['fp32', 'bf16', 'fp16']` |

## Activation Buckets By Task

### embedding
- `Alibaba-NLP/gte-modernbert-base`: `active` (validated)
- `BAAI/bge-m3`: `inactive` (config-error:ImportError)
- `PlanTL-GOB-ES/roberta-base-bne`: `active` (validated)
- `albert-base-v1`: `active` (validated)
- `albert-large-v1`: `active` (validated)
- `albert-xlarge-v1`: `active` (validated)
- `albert-xxlarge-v1`: `heavy` (validated)
- `bert-base-cased`: `active` (validated)
- `bert-base-multilingual-cased`: `active` (validated)
- `bert-base-multilingual-uncased`: `active` (validated)
- `bert-base-uncased`: `active` (validated)
- `bert-large-cased`: `active` (validated)
- `bert-large-uncased`: `active` (validated)
- `distilbert-base-cased`: `active` (validated)
- `distilbert-base-multilingual-cased`: `active` (validated)
- `distilbert-base-uncased`: `active` (validated)
- `google/electra-base-discriminator`: `active` (validated)
- `google/electra-large-discriminator`: `active` (validated)
- `google/electra-small-discriminator`: `active` (validated)
- `intfloat/e5-base-v2`: `active` (validated)
- `intfloat/multilingual-e5-base`: `active` (validated)
- `intfloat/multilingual-e5-large-instruct`: `active` (validated)
- `jinaai/jina-embeddings-v3`: `active` (validated)
- `microsoft/deberta-base`: `active` (validated)
- `microsoft/deberta-v3-base`: `active` (validated)
- `microsoft/mdeberta-v3-base`: `active` (validated)
- `nomic-ai/nomic-embed-text-v1.5`: `active` (validated)
- `pysentimiento/robertuito-base-uncased`: `active` (validated)
- `roberta-base`: `active` (validated)
- `roberta-large`: `active` (validated)
- `sentence-transformers/all-MiniLM-L6-v2`: `inactive` (config-error:ImportError)
- `sentence-transformers/all-mpnet-base-v2`: `inactive` (config-error:ImportError)
- `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`: `active` (validated)
- `xlm-roberta-base`: `active` (validated)
- `xlm-roberta-large`: `active` (validated)

### text-classification
- `bhadresh-savani/bert-base-uncased-emotion`: `active` (validated)
- `cardiffnlp/twitter-roberta-base-sentiment-latest`: `inactive` (config-error:ImportError)
- `distilbert-base-uncased-finetuned-sst-2-english`: `inactive` (config-error:ImportError)
- `finiteautomata/bertweet-base-sentiment-analysis`: `active` (validated)
- `siebert/sentiment-roberta-large-english`: `active` (validated)
- `sshleifer/tiny-distilbert-base-uncased-finetuned-sst-2-english`: `active` (validated)
- `textattack/bert-base-uncased-imdb`: `active` (validated)

### token-classification
- `Davlan/bert-base-multilingual-cased-ner-hrl`: `active` (validated)
- `Jean-Baptiste/roberta-large-ner-english`: `inactive` (metadata-not-compatible)
- `dbmdz/bert-large-cased-finetuned-conll03-english`: `inactive` (config-error:ImportError)
- `dslim/bert-base-NER`: `inactive` (config-error:ImportError)
- `elastic/distilbert-base-cased-finetuned-conll03-english`: `active` (validated)

### text-generation
- `Qwen/Qwen2.5-1.5B-Instruct`: `active` (validated)
- `Qwen/Qwen2.5-14B-Instruct`: `heavy` (validated)
- `Qwen/Qwen2.5-32B-Instruct`: `heavy` (validated)
- `Qwen/Qwen2.5-3B-Instruct`: `active` (validated)
- `Qwen/Qwen2.5-7B-Instruct`: `heavy` (validated)
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`: `active` (validated)
- `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`: `heavy` (validated)
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`: `active` (validated)
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`: `heavy` (validated)
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`: `heavy` (validated)
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`: `heavy` (validated)
- `deepseek-ai/DeepSeek-V2-Lite`: `active` (validated)
- `google/gemma-2-27b-it`: `heavy` (validated)
- `google/gemma-2-2b-it`: `active` (validated)
- `google/gemma-2-9b-it`: `heavy` (validated)
- `google/gemma-scope-2-12b-it`: `heavy` (validated)
- `google/gemma-scope-2-12b-pt`: `heavy` (validated)
- `google/gemma-scope-2-1b-it`: `active` (validated)
- `google/gemma-scope-2-1b-pt`: `active` (validated)
- `google/gemma-scope-2-270m-it`: `active` (validated)
- `google/gemma-scope-2-270m-pt`: `active` (validated)
- `google/gemma-scope-2-27b-it`: `heavy` (validated)
- `google/gemma-scope-2-27b-pt`: `heavy` (validated)
- `google/gemma-scope-2-4b-it`: `active` (validated)
- `google/gemma-scope-2-4b-pt`: `active` (validated)
- `google/gemma-scope-27b-pt-res`: `heavy` (validated)
- `google/gemma-scope-2b-pt-att`: `active` (validated)
- `google/gemma-scope-2b-pt-mlp`: `active` (validated)
- `google/gemma-scope-2b-pt-res`: `active` (validated)
- `google/gemma-scope-2b-pt-transcoders`: `active` (validated)
- `google/gemma-scope-9b-it-res`: `heavy` (validated)
- `google/gemma-scope-9b-pt-att`: `heavy` (validated)
- `google/gemma-scope-9b-pt-mlp`: `heavy` (validated)
- `google/gemma-scope-9b-pt-res`: `heavy` (validated)
- `gpt2-large`: `active` (validated)
- `gpt2-medium`: `active` (validated)
- `gpt2-xl`: `heavy` (validated)
- `gpt2`: `active` (validated)
- `meta-llama/Llama-3.1-70B-Instruct`: `heavy` (validated)
- `meta-llama/Llama-3.1-70B`: `heavy` (validated)
- `meta-llama/Llama-3.1-8B-Instruct`: `heavy` (validated)
- `meta-llama/Llama-3.1-8B`: `heavy` (validated)
- `meta-llama/Llama-3.2-1B-Instruct`: `heavy` (validated)
- `meta-llama/Llama-3.2-1B`: `active` (validated)
- `meta-llama/Llama-3.2-3B-Instruct`: `active` (validated)
- `meta-llama/Llama-3.2-3B`: `active` (validated)
- `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8`: `heavy` (validated)
- `meta-llama/Llama-4-Maverick-17B-128E-Instruct-Original`: `heavy` (validated)
- `meta-llama/Llama-4-Maverick-17B-128E-Instruct`: `heavy` (validated)
- `meta-llama/Llama-4-Scout-17B-16E-Instruct-Original`: `heavy` (validated)
- `meta-llama/Llama-4-Scout-17B-16E-Instruct`: `heavy` (validated)
- `microsoft/Phi-3-medium-4k-instruct`: `active` (validated)
- `microsoft/Phi-3.5-mini-instruct`: `active` (validated)
- `microsoft/Phi-4-mini-instruct`: `active` (validated)
- `microsoft/Phi-4-reasoning`: `active` (validated)
- `microsoft/Phi-4`: `active` (validated)
- `mistralai/Mistral-7B-Instruct-v0.1`: `heavy` (validated)
- `mistralai/Mistral-7B-Instruct-v0.2`: `heavy` (validated)
- `mistralai/Mistral-7B-v0.1`: `heavy` (validated)
- `mistralai/Mistral-Nemo-Base-2407`: `active` (validated)
- `mistralai/Mistral-Nemo-Instruct-2407`: `active` (validated)
- `mistralai/Mistral-Nemo-Instruct-FP8-2407`: `active` (validated)
- `mistralai/Mixtral-8x7B-Instruct-v0.1`: `heavy` (validated)
- `sshleifer/tiny-gpt2`: `active` (validated)

### text-generation-conditional
- `facebook/bart-base`: `active` (validated)
- `facebook/bart-large-cnn`: `active` (validated)
- `facebook/bart-large`: `active` (validated)
- `google-t5/t5-11b`: `heavy` (validated)
- `google-t5/t5-3b`: `active` (validated)
- `google-t5/t5-base`: `active` (validated)
- `google-t5/t5-large`: `active` (validated)
- `google-t5/t5-small`: `active` (validated)
- `google/flan-t5-base`: `active` (validated)
- `google/flan-t5-large`: `heavy` (validated)
- `google/flan-t5-small`: `active` (validated)
- `google/flan-t5-xl`: `active` (validated)
- `google/flan-t5-xxl`: `heavy` (validated)
- `hf-internal-testing/tiny-random-T5ForConditionalGeneration`: `active` (validated)

## Non-Integrable Candidates

### embedding
- `BAAI/bge-m3`: `config-unavailable` (config-error:ImportError)
- `sentence-transformers/all-MiniLM-L6-v2`: `config-unavailable` (config-error:ImportError)
- `sentence-transformers/all-mpnet-base-v2`: `config-unavailable` (config-error:ImportError)

### text-classification
- `cardiffnlp/twitter-roberta-base-sentiment-latest`: `config-unavailable` (config-error:ImportError)
- `distilbert-base-uncased-finetuned-sst-2-english`: `config-unavailable` (config-error:ImportError)

### token-classification
- `Jean-Baptiste/roberta-large-ner-english`: `missing-task-head` (metadata-not-compatible)
- `dbmdz/bert-large-cased-finetuned-conll03-english`: `config-unavailable` (config-error:ImportError)
- `dslim/bert-base-NER`: `config-unavailable` (config-error:ImportError)

### text-generation
- (none)

### text-generation-conditional
- (none)
