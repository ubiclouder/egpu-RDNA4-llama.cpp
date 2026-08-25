# Understanding llama.cpp and GGUF: A Beginner's Guide

## What is llama.cpp?

llama.cpp is a C/C++ library that runs large language models (LLMs) locally on your machine. Unlike most AI frameworks that require Python and heavy dependencies, llama.cpp is designed to be lightweight and run almost anywhere.

### Key features

- **No dependencies** - plain C/C++ with no external libraries required for basic operation
- **Cross-platform** - runs on Windows, macOS, Linux, Android, and more
- **GPU acceleration** - supports NVIDIA CUDA, AMD HIP, Apple Metal, Vulkan, and many other backends
- **CPU+GPU hybrid** - run models larger than your GPU memory by splitting work between CPU and GPU
- **Quantization** - reduce model size from gigabytes to megabytes while keeping quality

The project is built on top of the [ggml](https://github.com/ggml-org/ggml) tensor library, which handles the low-level math operations.

## Basic concepts you need to know

Before diving into GGUF, here are some fundamental terms you will encounter.

### Model architecture

A large language model is essentially a neural network with a specific structure. Its architecture is defined by several key parameters:

- **Number of layers** - the model is built from repeating blocks stacked on top of each other, called layers. A 7B model might have 32 layers, while a smaller model might have as few as 16. More layers generally means a more capable model.
- **Hidden size (embedding dimension)** - the width of each layer, measured in numbers. For example, a hidden size of 4096 means each layer processes vectors of 4096 numbers. Larger hidden size means the model can carry more information through each layer.
- **Attention heads** - the mechanism the model uses to decide which parts of the input to focus on. If a model has 32 attention heads and a hidden size of 4096, each head works on a slice of 128 numbers (4096 / 32 = 128). Think of it as the model having 32 "pods" examining the input from different perspectives.
- **Feed-forward network (FFN) dimension** - the internal width of the processing step within each layer. This is usually larger than the hidden size, often 4 times larger (e.g., 14336 for a model with 3584 hidden size).
- **Vocabulary size** - the number of unique tokens (words, parts of words) the model recognizes. A typical vocabulary has 32,000 to 150,000 tokens.

### Tokens and tokenization

LLMs do not process text as raw characters. Instead, text is first converted into numbers called tokens. This process is called tokenization.

- **Token** - a piece of text that the model understands. A token can be a full word ("hello"), part of a word ("ing"), or even a single character ("x"). On average, 1 token is about 4 characters or 3/4 of a word.
- **Vocabulary** - the complete list of all tokens the model knows. When you see "vocab size: 32000", it means the model can recognize 32,000 different tokens. Each token has a unique number ID.
- **Tokenizer** - the component that converts text into token IDs (and back). The tokenizer has a mapping like `hello -> 15043` and `world -> 4623`. Without the correct tokenizer, the model receives garbage input.

Example of tokenization:
```
Text:      "Hello, world!"
Tokens:    ["Hello", ",", " world", "!"]
IDs:       [15043, 13, 2787, 30]
```

### Special tokens

These are reserved tokens with specific meanings, not regular words:

- **`<|begin_of_text|>` / `BOS`** - marks the very start of a conversation
- **`<|end_of_text|>` / `EOS`** - marks the end of a response or conversation
- **`<|start_header_id|>`, `<|end_header_id|>`** - delimit role labels like "user" or "assistant"
- **`<|eot_id|>`** - marks the end of one turn in a chat (end-of-turn)

These tokens help the model understand the structure of a conversation and know when to stop generating. Different model families use different special tokens.

### Chat template

A chat template is a string pattern that formats a conversation into the exact text the model expects. It wraps each message with role labels and special tokens.

For example, a simplified chat template might format a conversation like this:

```
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

What is 2+2?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

4<|eot_id|>
```

The template ensures the model sees conversations in the same format it was trained on. Without a correct chat template, the model may produce poor or incoherent responses. The chat template is stored inside the GGUF file, so llama.cpp can apply it automatically.

### What is a model file?

When you download an AI model, you are downloading a collection of numbers (weights) that the model learned during training. These numbers are organized into tensors (multi-dimensional arrays). The model file is essentially a big package of these tensors plus instructions on how to interpret them.

Think of it like this: the architecture is the blueprint of a building, and the weights are the actual materials filling it. Same architecture + different weights = completely different model.

## What is GGUF?

GGUF stands for **GGML Universal File**. It is the binary file format used by llama.cpp to store AI models. When you download a model for llama.cpp, it comes as a `.gguf` file.

### Why GGUF exists

AI models are usually trained and stored in formats like PyTorch `safetensors` or `bin` files. These formats are not ideal for running models locally:

- They store weights in full precision (16-bit or 32-bit floats), making files very large
- They lack metadata about how the model should be tokenized, what temperature to use, etc.
- They are not optimized for fast loading on consumer hardware

GGUF solves these problems by packaging everything into one self-contained binary file:

- Model weights (optionally quantized to smaller sizes)
- Metadata (tokenizer, model architecture, generation settings)
- All the information needed to run the model, in one file

### GGUF file structure

A GGUF file is a binary file with this layout:

```
+------------------+
| Magic: "GGUF"    |  (4 bytes - identifies the file format)
+------------------+
| Version          |  (uint32_t - currently version 3)
+------------------+
| Num tensors      |  (uint64_t - how many weight tensors are stored)
+------------------+
| Num KV pairs     |  (uint64_t - how many metadata entries)
+------------------+
| KV pairs         |  (key-value metadata: tokenizer, architecture, etc.)
+------------------+
| Tensor info      |  (name, shape, type, offset for each tensor)
+------------------+
| Tensor data      |  (the actual weight values, aligned)
+------------------+
```

#### Key-Value pairs

The metadata section stores information about the model in a key-value format. This is what lets llama.cpp know how to run the model without any external configuration. Examples of keys stored:

| Key example | What it stores |
|---|---|
| `general.architecture` | Model family name (e.g., `llama`, `gemma`, `mistral`) |
| `llama.attention.head_count` | Number of attention heads |
| `llama.embedding.length` | Hidden size / embedding dimension |
| `llama.block_count` | Number of layers |
| `tokenizer.vocab_size` | Number of tokens in the vocabulary |
| `tokenizer.ggml.tokens` | The actual token strings (the vocabulary list) |
| `tokenizer.chat_template` | The Jinja2 chat template string |
| `general.quantization_version` | Which quantization version was used |

Each value can be a number, boolean, string, or array. Supported data types include `uint8`, `int8`, `uint16`, `int16`, `uint32`, `int32`, `float32`, `uint64`, `int64`, `float64`, `bool`, and `string`.

#### Tensors

Tensors are multi-dimensional arrays of numbers - the actual model weights learned during training. Each layer of the model has several tensors for its different components (attention projections, feed-forward weights, normalization layers, etc.). A typical 7B model has around 100-200 tensors.

Each tensor entry stores:

- **Name** - identifies which part of the model it belongs to (e.g., `model.layers.0.self_attn.q_proj.weight` is the query projection weights for the attention mechanism in layer 0)
- **Shape** - the dimensions of the tensor (e.g., `[4096, 4096]` means a 2D array with 4096 rows and 4096 columns)
- **Data type** - the precision of the stored values (e.g., `F32` = full 32-bit float, `Q4_0` = 4-bit quantized)
- **Offset** - where in the file the tensor data begins

### Getting models in GGUF format

Most popular models are available in GGUF format on [Hugging Face](https://huggingface.co/models?library=gguf). You can find them by filtering by `gguf` library tag. Repositories from the `ggml-org` organization are official conversions maintained by the llama.cpp team.

To use a model directly from Hugging Face without downloading manually:

```bash
llama cli -hf ggml-org/gemma-3-1b-it-GGUF
```

The `-hf` flag downloads the model automatically and runs it.

## Understanding Quantization

Quantization is the process of reducing the precision of model weights to save space. A full-precision model stores each weight as a 16-bit or 32-bit floating-point number. Quantized models use fewer bits per weight, dramatically reducing file size.

### Common quantization types

| Quant type | Bits per weight | Approx. size ratio | Quality |
|---|---|---|---|
| `F16` / `BF16` | 16 | 100% (baseline) | Best |
| `Q8_0` | 8 | ~50% | Near-identical to F16 |
| `Q6_K` | 6 | ~37% | Very good |
| `Q5_K_M` | 5 | ~31% | Good |
| `Q4_K_M` | 4 | ~25% | Good (recommended default) |
| `Q4_0` | 4 | ~25% | Decent |
| `Q3_K_M` | 3 | ~19% | Acceptable |
| `IQ2_XS` | ~2 | ~12% | Usable for small models |

The `K` in names like `Q4_K_M` refers to K-quants, a mixed-precision scheme that uses higher precision for important tensors and lower precision for less critical ones. The suffix letter (`M`, `S`, `L`) indicates different mixtures of precision levels within the same quant type.

### Recommendation for beginners

Start with `Q4_K_M` - it offers the best balance of quality and size for most models. If a model still fits in your RAM and you want better quality, try `Q8_0`. If you need to save space, try `Q5_K_M` or `Q3_K_M`.

## Converting and quantizing a model

To convert a model from a Hugging Face repository to GGUF:

```bash
# Convert to GGUF in BF16 precision
python convert_hf_to_gguf.py --outfile model-bf16.gguf --outtype bf16 --remote user/model_name

# Quantize to Q4_K_M
./build/bin/llama-quantize model-bf16.gguf model-Q4_K_M.gguf Q4_K_M
```

You can also use the online [GGUF-my-repo space](https://huggingface.co/spaces/ggml-org/gguf-my-repo) on Hugging Face to convert and quantize models without installing anything locally.

## Running your first model

After building llama.cpp, run a model with:

```bash
# Interactive chat mode
llama cli -m model-Q4_K_M.gguf

# OpenAI-compatible API server
llama serve -m model-Q4_K_M.gguf -ngl 99

# Download and run directly from Hugging Face
llama cli -hf ggml-org/gemma-3-1b-it-GGUF
```

Common command-line flags:

| Flag | Description |
|---|---|
| `-m, --model` | Path to the GGUF model file |
| `-hf` | Hugging Face repository to download and run |
| `-ngl` | Number of layers to offload to GPU (99 = all layers) |
| `-c` | Context size (default: 2048 tokens) |
| `-p` | Prompt to start with |
| `-n` | Number of tokens to generate |

## Useful tools

- **`llama-quantize`** - quantize a GGUF file to a smaller format
- **`llama-cli`** - interactive command-line chat interface
- **`llama-serve`** - OpenAI-compatible HTTP API server with built-in web UI
- **`llama-bench`** - benchmark tool to measure performance
- **`llama-imatrix`** - importance matrix tool for smarter quantization
- **`llama-gguf-split`** - split or merge GGUF files for multi-file distribution
- **`gguf_dump.py`** - Python script to inspect a GGUF file's metadata

## Summary

- **llama.cpp** is a C/C++ library for running LLMs locally with minimal setup
- A model's architecture (layers, hidden size, attention heads) defines its structure
- Text is converted to tokens by a tokenizer before the model processes it
- Special tokens and chat templates structure conversations for the model
- **GGUF** is the self-contained binary format that stores model weights and metadata
- A GGUF file contains a header, key-value metadata, tensor definitions, and tensor data
- **Quantization** reduces model size by lowering weight precision, with `Q4_K_M` as the recommended starting point
- Models are available on Hugging Face under the `gguf` library tag, with official conversions from `ggml-org`
- Use `llama cli` for interactive chat or `llama serve` for an API server

For more information, see the [llama.cpp documentation](https://github.com/ggml-org/llama.cpp/tree/master/docs) and the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md).
