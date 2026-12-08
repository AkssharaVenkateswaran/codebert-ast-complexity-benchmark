# CodeBERT LoRA Benchmark for AST Loop-Nesting Complexity

This project tests whether a small AI model can automatically sort Python functions into three complexity tiers—no loops, a single loop, or nested loops—to help flag slow code early. After lightweight training, the model correctly classifies **83% of unseen functions** (up from 32% before training), showing that a compact, inexpensive model can reliably spot structural patterns in code. However, it was tested on a small sample of 41 functions and still occasionally misses deeply nested loops, so its predictions work best as a fast initial filter rather than a complete replacement for full code analysis.

---

A companion benchmark to my hybrid Python code analysis platform (AST + Gemini 2.5 Flash), evaluating whether a parameter-efficiently fine-tuned `microsoft/codebert-base` model (via PyTorch, Hugging Face `transformers`/`datasets`/`peft`) can classify structural loop-nesting complexity on Python functions.

## Task & Ground Truth
- **Dataset:** Deduplicated Python functions extracted via Python's `ast` module from `google-research-datasets/mbpp`, balanced to 90 snippets per class (270 total) and split **70% train (189) / 15% validation (40) / 15% test (41)** using stratification.
- **Labels (Deterministic AST Loop Nesting Depth):**
  - `0`: No loops (`max_loop_depth == 0`)
  - `1`: Single loop (`max_loop_depth == 1`)
  - `2`: Nested loops (`max_loop_depth >= 2`)

## Model & Training Setup
- **Base model:** `microsoft/codebert-base` (`RobertaForSequenceClassification`, 3 classes)
- **Fine-tuning:** LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.1`, targeting `query` and `value` projections) trained for 8 epochs on an NVIDIA T4 GPU (`fp16=True`), updating **887,811 / 125,535,750 (0.71%)** of parameters and selecting the best checkpoint by validation Macro F1.

## Test Set Results (n = 41)
| Stage | Accuracy | Macro F1 | Log Loss |
| :--- | :---: | :---: | :---: |
| Untrained head baseline | 0.317 | 0.160 | 1.146 |
| **LoRA fine-tuned `CodeBERT`** | **0.829** | **0.829** | **0.395** |

### Per-Class Performance (Fine-Tuned)
- **Class 0 (No loops):** Precision `0.867`, Recall `1.000`, F1 `0.929` (13/13)
- **Class 1 (Single loop):** Precision `0.733`, Recall `0.786`, F1 `0.759` (11/14)
- **Class 2 (2+ loops):** Precision `0.909`, Recall `0.714`, F1 `0.800` (10/14)

## Error Analysis & Limitations
- **7 / 41 test snippets misclassified**, mostly nested-loop functions (`Class 2`) predicted as `Class 1` (e.g., `unique_Characters` and `count_bidirectional`). Token-level sequence encoding can blur nested loop structure compared to explicit AST traversal.
- **Small evaluation slice** (41 test examples) and **loop depth is a structural proxy**, not full asymptotic Big-O complexity (it does not capture recursion or algorithmic complexity of standard library / NumPy calls).
- **Future work:** Add a Gemini 2.5 Flash evaluation on the exact same test split to compare accuracy, latency, and cost trade-offs side by side.
