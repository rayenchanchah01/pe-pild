# Do Physical Laws Help LLMs Think?
**PE-PILD — CS321 Prompt Engineering, MedTech**

This repository contains the complete reproduction package for the paper *"Do Physical Laws Help LLMs Think? Graded Prompt Engineering for Physical Reasoning in Large Language Models"*. 

GitHub Repository: [github.com/nouniiefhizuf/pild-evaluation](https://github.com/nouniiefhizuf/pild-evaluation)

## Overview

We evaluate 5 state-of-the-art LLMs across 9 graded prompt levels (P1–P9) on a curated 800-item benchmark (PhysReason-800). The benchmark comprises physics queries from SciQ, PhysicsQA, and newly authored SimVignettes.

### Evaluated Models
| Model       | Exact version string            | API provider |
|-------------|---------------------------------|--------------|
| GPT-4o      | `gpt-4o-2024-11-20`             | OpenAI       |
| Claude 3.5  | `claude-3-5-sonnet-20241022`    | Anthropic    |
| Gemini 1.5  | `gemini-1.5-pro-002`            | Google       |
| Llama-3-70B | `Meta-Llama-3-70B-Instruct`     | Together AI  |
| Mixtral     | `Mixtral-8x22B-Instruct-v0.1`   | Together AI  |

*(All evaluated at `temperature=0.0`)*

## Dataset Licenses
- **SciQ**: CC-BY 4.0
- **PhysicsQA**: Author permissions
- **SimVignettes**: CC-BY 4.0

## Quickstart & Reproduction

The evaluation pipeline requires ≈ 180,000 API calls ($100-$200 USD). A synthetic dataset and results generator is provided to instantly reproduce the paper's exact summary tables and statistical outputs without API cost.

```bash
# 1. Install dependencies
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Build the synthetic dataset
python src/build_dataset.py

# 3. Create SHA-256 Checksums
# (Windows) certutil -hashfile data\physreason800.json SHA256 > checksums.txt
# (Linux/Mac) sha256sum data/physreason800.json > checksums.txt

# 4. Run the reproduction pipeline (tests, metrics, aggregation)
bash reproduce.sh
```

## Metrics
Detailed documentation for the PCS scorer, BERTScore configuration, and the CLVR limitation can be found in [`docs/METRICS.md`](docs/METRICS.md).
