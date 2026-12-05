<div align="center">

<h1>🌱 AgriAgent</h1>

<h3>An evidence-grounded differential reasoning agent for open-world fine-grained visual recognition in agriculture</h3>

<p>
  <strong>Lei Liu</strong><sup>1,3,*</sup> · <strong>Wentao Jiang</strong><sup>2,*</sup> · <strong>Jing Zhang</strong><sup>2,*,†</sup> · Yuefeng Du<sup>1,†</sup><br>
  Tao Huang<sup>2</sup> · Guorun Li<sup>1</sup> · Xiaoyu Li<sup>1</sup> · Yufei Xu<sup>2</sup><br>
  Bo Du<sup>2</sup> · Zhenghe Song<sup>1</sup> · Hongwen Li<sup>1</sup> · Dacheng Tao<sup>3,†</sup>
</p>

<p>
  <sup>1</sup> China Agricultural University · <sup>2</sup> Wuhan University · <sup>3</sup> Nanyang Technological University<br>
  <sub>* Equal contribution · † Corresponding authors</sub>
</p>

<p>
  <img alt="arXiv: Coming Soon" src="https://img.shields.io/badge/arXiv-Coming%20Soon-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white">
  <img alt="Hugging Face: Coming Soon" src="https://img.shields.io/badge/Hugging%20Face-Coming%20Soon-F9CB43?style=flat-square&amp;logo=huggingface&amp;logoColor=231F20">
</p>

<p><a href="#highlights">✨ Highlights</a> · <a href="#method">🔬 Method</a> · <a href="#main-results">📊 Main Results</a> · <a href="#quick-start">🚀 Quick Start</a> · <a href="#evaluation">🎯 Evaluation</a></p>

</div>

<p align="center">
  <a href="figures/agriagent-overview.png"><img src="figures/agriagent-overview.png" alt="AgriAgent workflow with a specialist classifier, AgriKB retrieval, and two-order review" width="900"></a><br>
  <em>AgriAgent combines a specialist classifier with multimodal search over AgriKB and checks candidate diagnoses against visible traits.</em>
</p>

AgriAgent identifies crop diseases and pests from images, including classes absent from task training. It uses **evidence-grounded differential reasoning (EGDR)** to compare visually similar candidates using reference images, descriptions, and traits visible in the query image. On OpenAgri, AgriAgent achieved **69.77% overall accuracy** across 211 classes and **50.63% on classes absent from task training**.

## Highlights

- **Open-world recognition.** A specialist classifier proposes candidates from 107 known classes, while AgriKB offers reference images and descriptions for all 211 OpenAgri classes, including 104 absent from task training.
- **Evidence-grounded comparisons.** The agent checks distinguishing traits such as lesion patterns and insect markings against the query image. When a distinction remains unresolved, it searches AgriKB by image, class name, or description to find evidence for that specific comparison.
- **Extendable knowledge coverage.** In the paper's field evaluation, adding references for 27 classes to AgriKB with the agent model fixed yielded **75.00% accuracy on 100 images** from those classes.

## Method

1. **Observe and retrieve candidates.** A fine-tuned Qwen3-VL-4B model describes visible traits. A ViT-L/16 classifier proposes three classes, and visual retrieval uses SigLIP 2 and a Qwen reranker to bring similar examples from AgriKB into the comparison.
2. **Distinguish candidates.** The agent compares the query image with retrieved references and descriptions. Follow-up searches target traits that distinguish the closest candidates.
3. **Review conflicting top candidates.** Counterbalanced differential adjudication (CDA) compares the classifier's top candidate and the first reranked visual search's top candidate in both presentation orders. It adopts the agreed class when both reviews select the same candidate and the initial prediction belongs to the pair.

## Main Results

Recognition accuracy on the OpenAgri test set (%). **Bold** marks the best accuracy in each column. The final row gives AgriAgent's gain over the untuned Qwen3-VL-4B backbone in percentage points.

| Model | Setting | Overall | Known | Unseen | Disease | Disease known | Disease unseen | Pest | Pest known | Pest unseen | Class macro |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LeafVision | DINO + ResNet-50 | 47.11 | 88.07 | 0.00 | 47.53 | **88.44** | 0.00 | 46.61 | 0.00 | 0.00 | 45.00 |
| Insect-Foundation | ViT-B/16 | 48.09 | **89.91** | 0.00 | 46.80 | 87.07 | 0.00 | 49.58 | **93.23** | 0.00 | 45.51 |
| CLIP | ViT-H/14 | 19.82 | 18.17 | 21.73 | 20.11 | 20.41 | 19.76 | 19.49 | 15.54 | 23.98 | 19.90 |
| SigLIP 2 | Giant-opt/16 | 42.89 | 44.04 | 41.56 | 37.66 | 38.44 | 36.76 | 48.94 | 50.60 | 47.06 | 41.08 |
| Qwen3-VL-4B | KFRA | 6.77 | 5.69 | 8.02 | 2.38 | 0.34 | 4.74 | 11.86 | 11.95 | 11.76 | 5.47 |
| Qwen2.5-VL-7B | DiVE-k | 1.57 | 0.92 | 2.32 | 0.91 | 1.36 | 0.40 | 2.33 | 0.40 | 4.52 | 1.43 |
| DeepSeek V4.1 Flash | Direct | 22.96 | 26.91 | 18.43 | 25.23 | 33.33 | 15.81 | 20.34 | 19.39 | 21.41 | 25.40 |
| DeepSeek V4.1 Flash | With AgriKB | 28.85 | 30.46 | 27.00 | 27.79 | 26.87 | 28.85 | 30.08 | 34.66 | 24.89 | 27.62 |
| GPT-6.0 Astra | Direct | 23.32 | 27.95 | 18.01 | 13.41 | 15.88 | 10.54 | 34.81 | 42.10 | 26.55 | 19.20 |
| GPT-6.0 Astra | With AgriKB | 34.35 | 39.82 | 28.06 | 34.19 | 38.78 | 28.85 | 34.53 | 41.04 | 27.15 | 32.88 |
| Claude Opus 5.5 | Direct | 13.44 | 14.68 | 12.03 | 13.77 | 15.76 | 11.46 | 13.06 | 13.41 | 12.67 | 13.43 |
| Claude Opus 5.5 | With AgriKB | 47.89 | 51.19 | 44.09 | 45.70 | 49.32 | 41.50 | 50.42 | 53.39 | 47.06 | 46.71 |
| Qwen3-VL-4B | Untuned backbone | 2.36 | 2.20 | 2.53 | 2.19 | 2.04 | 2.37 | 2.54 | 2.39 | 2.71 | 2.14 |
| Qwen3-VL-4B | EGDR training | 23.16 | 27.52 | 18.14 | 21.21 | 24.15 | 17.79 | 25.42 | 31.47 | 18.55 | 22.74 |
| Qwen3-VL-4B | Classifier | 46.52 | 86.97 | 0.00 | 46.98 | 87.41 | 0.00 | 45.97 | 86.45 | 0.00 | 44.69 |
| Qwen3-VL-4B | Retrieval | 60.84 | 66.79 | **54.01** | 59.78 | 64.97 | **53.75** | 62.08 | 68.92 | 54.30 | 60.14 |
| **AgriAgent** | **Classifier and retrieval** | **69.77** | 86.42 | 50.63 | **68.56** | 87.07 | 47.04 | **71.19** | 85.66 | **54.75** | **68.84** |
| AgriAgent gain | vs. untuned Qwen3-VL-4B (pp) | +67.41 | +84.22 | +48.10 | +66.37 | +85.03 | +44.67 | +68.65 | +83.27 | +52.04 | +66.70 |

AgriAgent achieved **68.84% class-macro accuracy**. With the specialist classifier fixed, expanding AgriKB from zero to 211 classes raised overall accuracy from **47.60% to 69.77%**. The paper's separate CDA ablation measured a **2.15 percentage-point gain** over the initial prediction (67.62% to 69.77%).

## Quick Start

Run the commands from the AgriAgent checkout. The agent environment uses Python 3.12 and serves the classifier and knowledge bank on CPU in this example. The model-server environment uses Python 3.10 and runs vLLM and visual reranking on CUDA. Use NVIDIA GPUs with BF16 support and a driver compatible with PyTorch and vLLM.

~~~bash
python3.12 -m venv .venv-agent
.venv-agent/bin/python -m pip install -r requirements/agent.txt
python3.10 -m venv .venv-model
.venv-model/bin/python -m pip install -r requirements/model-server.txt
~~~

### External assets

Place the original assets at the paths below, or adjust the command arguments. Keep each complete model directory, including its configuration and tokenizer or image processor files.

| Example path | Required asset |
| :--- | :--- |
| `assets/agriagent/` | AgriAgent checkpoint fine-tuned from Qwen3-VL-4B |
| `assets/classifier/model_best.pth.tar` | ViT-L/16 checkpoint matching the 107-class label order in `config/classifier_labels.json` |
| `assets/siglip2/` | Original SigLIP 2 So400m patch16 NaFlex encoder |
| `assets/reranker/` | Qwen3-VL-Reranker-2B, snapshot `4bd860ac4f15ad1897a214615cccc700f8f71818` |
| `assets/agrikb/` | AgriKB snapshot with `index.db`, `manifest.json`, `catalog.json`, `neighbors.jsonl`, `canonical_label_registry.jsonl`, and the `images/` directory |
| `assets/queries/` | An image directory. A single image path also works. |

The AgriKB snapshot used by the inference commands covers 211 classes, with 244 source entries and 525 reference images.

### Start the services

Run each command in its own terminal. Use a fresh run directory for each run. The two-GPU example places the agent model on GPU 0 and the visual reranker on GPU 1. Wait for all three services to finish loading before running inference.

~~~bash
# Terminal 1 · SigLIP 2 and the AgriKB knowledge bank
.venv-agent/bin/python -m agent.serve_kb \
  --kb assets/agrikb --siglip assets/siglip2 \
  --cache outputs/agriagent-quickstart/kb-cache
~~~

~~~bash
# Terminal 2 · visual reranking
CUDA_VISIBLE_DEVICES=1 .venv-model/bin/python -m agent.serve_reranker \
  --model assets/reranker --cache outputs/agriagent-quickstart/rerank-cache
~~~

~~~bash
# Terminal 3 · the vision-language model used for both stages
CUDA_VISIBLE_DEVICES=0 .venv-model/bin/python -m agent.serve_vlm \
  --model-path assets/agriagent --served-model-name agriagent --port 18082 \
  --run-dir outputs/agriagent-quickstart/vlm
~~~

The model launcher defaults to vLLM. Use `--backend vllm` to select it explicitly. To use an existing compatible server, pass its base URL (including `/v1`) through `agent.run --api-base` and set `--model` to its served model name. The endpoint must support image inputs and AgriAgent's generation options.

### Run inference

In a fourth terminal, generate a query manifest and classifier cards, then run AgriAgent. If you already have matching cards and a manifest, start with the second command. Relative image paths in the manifest resolve from its directory.

~~~bash
.venv-agent/bin/python -m agent.classifier \
  --images assets/queries --checkpoint assets/classifier/model_best.pth.tar \
  --device cpu --out outputs/agriagent-quickstart/input

.venv-agent/bin/python -m agent.run \
  --manifest outputs/agriagent-quickstart/input/public.jsonl \
  --cards outputs/agriagent-quickstart/input/classifier_cards.jsonl \
  --siglip assets/siglip2 --image-root assets/agrikb/images \
  --model agriagent --out outputs/agriagent-quickstart/prediction
~~~

| Output file | Contents |
| :--- | :--- |
| `step1.jsonl` | Initial answer, tool calls, and error details if present |
| `reviews.jsonl` | Conflict candidates, presentation orders, votes, and review errors if present |
| `predictions.jsonl` | Canonical `step1_code` and `final_code` per image. Unmapped codes are JSON `null`. |

## Code layout

| Path | Role |
| :--- | :--- |
| `agent/run.py` | Batch inference and JSONL outputs |
| `agent/dialogue.py`, `agent/review.py` | Initial recognition and two-order review |
| `agent/retrieval/` | AgriKB search, rank fusion, and visual reranking |
| `agent/serving/` | Model server backend interface, vLLM adapter, and process supervision |
| `agent/score.py`, `agent/replay.py` | Scoring and benchmark replay |
| `config/` | Class names, aliases, and reference-bank scope |

## Evaluation

### Score predictions

To evaluate predictions on OpenAgri, provide a truth JSONL file with `image_sha256` and `true_code` on every row.

~~~bash
.venv-agent/bin/python -m agent.score \
  --predictions outputs/agriagent-quickstart/prediction/predictions.jsonl \
  --truth assets/openagri-test-truth.jsonl
~~~

### Replay the historical benchmark

Replay archived OpenAgri review answers on CPU to check both predictions for each image against `evaluation/paired.csv`. Pass `--image-root` to include the reference images in the replay.

~~~bash
.venv-agent/bin/python -m agent.replay \
  --archive-run /path/to/openagri-run \
  --image-root assets/agrikb/images
~~~

The benchmark used two A800 GPUs, each serving an identical AgriAgent replica with a 65,536-token context, up to eight concurrent sequences, and up to seven images per request. GPU 1 also hosted the reranker. For this layout, give the second replica its own run directory and use `--port 18083 --memory-fraction 0.5`. Pass `--api-base http://127.0.0.1:18082/v1 --api-base http://127.0.0.1:18083/v1` to `agent.run`. Both orders for a given image go to the same replica.

See the source and license for the bundled Qwen reranker. [Third-party notices](THIRD_PARTY.md)
