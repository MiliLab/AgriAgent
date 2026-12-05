<div align="center">

<h1>AgriAgent</h1>

<strong>Visual recognition of crop diseases and pests with classifier-guided retrieval and two-order review</strong>

<p><a href="#method">Method</a> · <a href="#benchmark">Benchmark</a> · <a href="#quick-start">Quick Start</a> · <a href="#evaluation">Evaluation</a></p>

</div>

AgriAgent identifies crop diseases and pests from images, including classes outside its image classifier's label set. It uses a fine-tuned Qwen3-VL-4B model to compare visible traits with reference images and descriptions. On **OpenAgri v3 Test1019**, the review step raised accuracy from **67.62% to 69.77%**.

## Method

1. **Initial recognition.** AgriAgent records visible traits and obtains the top three predictions from a 107-class ViT-L/16 classifier. It performs one to three searches using the query image, a class name, or a description. For visual search, SigLIP 2 retrieves up to 20 distinct classes from the reference bank using weighted reciprocal rank fusion of image and text rankings. Qwen3-VL-Reranker-2B returns the top three for comparison. The agent answers with an English class name or `INSUFFICIENT_EVIDENCE`. A frozen alias table maps the answer to a canonical class code.
2. **Two-order review.** When the classifier's top class and the first reranked visual search's top class differ, the agent compares the candidates with one reference image each. The query image and both references must have distinct SHA-256 hashes. The agent reviews the pair twice, swapping the candidates and their images together. It adopts the agreed class when both reviews finish normally and select the same class, the initial prediction is one of the two candidates, and the initial trace is error-free. Otherwise it keeps the initial prediction.

## Benchmark

| OpenAgri v3 Test1019 | Correct / Images | Accuracy |
| :--- | ---: | ---: |
| Initial recognition | 689 / 1,019 | 67.62% |
| **After two-order review** | **711 / 1,019** | **69.77%** |
| Known classes after review (107 classifier classes) | 471 / 545 | 86.42% |
| Unknown classes after review (104 other classes) | 240 / 474 | 50.63% |

Accuracy uses exact canonical-code matching. Unmapped answers count as incorrect. Final macro accuracy across 211 classes was 68.84%. The top candidates disagreed for 682 images. Review changed 83 predictions, correcting 42 and introducing 20 errors.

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
| `assets/agent-epoch6/` | Fine-tuned OpenAgri Qwen3-VL-4B Epoch 6 checkpoint |
| `assets/classifier/model_best.pth.tar` | ViT-L/16 checkpoint matching the 107-class label order in `config/classifier_labels.json` |
| `assets/siglip2/` | Original SigLIP 2 So400m patch16 NaFlex encoder |
| `assets/reranker/` | Qwen3-VL-Reranker-2B, snapshot `4bd860ac4f15ad1897a214615cccc700f8f71818` |
| `assets/wiki-v16/` | Original v16 snapshot with `index.db`, `manifest.json`, `catalog.json`, `neighbors.jsonl`, `canonical_label_registry.jsonl`, and the `images/` directory |
| `assets/queries/` | An image directory. A single image path also works. |

The release configuration restricts the v16 bank to 211 canonical classes, 244 source entries, and 525 reference images. With the layout above, check the main weights and index against the frozen checksums.

~~~bash
sha256sum -c config/external_assets.sha256
~~~

### Start the services

Run each command in its own terminal. Use a fresh run directory for each run. The two-GPU example places the agent model on GPU 0 and the visual reranker on GPU 1. Wait for all three services to finish loading before running inference.

~~~bash
# Terminal 1 · SigLIP 2 and the v16 knowledge bank
.venv-agent/bin/python -m new_agent.serve_kb \
  --kb assets/wiki-v16 --siglip assets/siglip2 \
  --cache outputs/agriagent-quickstart/kb-cache
~~~

~~~bash
# Terminal 2 · visual reranking
CUDA_VISIBLE_DEVICES=1 .venv-model/bin/python -m new_agent.serve_reranker \
  --model assets/reranker --cache outputs/agriagent-quickstart/rerank-cache
~~~

~~~bash
# Terminal 3 · the vision-language model used for both stages
CUDA_VISIBLE_DEVICES=0 .venv-model/bin/python -m new_agent.serve_vlm \
  --model-path assets/agent-epoch6 --port 18082 \
  --run-dir outputs/agriagent-quickstart/vlm
~~~

### Run inference

In a fourth terminal, generate a query manifest and classifier cards, then run AgriAgent. If you already have matching cards and a manifest, start with the second command. Relative image paths in the manifest resolve from its directory.

~~~bash
.venv-agent/bin/python -m new_agent.classifier \
  --images assets/queries --checkpoint assets/classifier/model_best.pth.tar \
  --device cpu --out outputs/agriagent-quickstart/input

.venv-agent/bin/python -m new_agent.run \
  --manifest outputs/agriagent-quickstart/input/public.jsonl \
  --cards outputs/agriagent-quickstart/input/classifier_cards.jsonl \
  --siglip assets/siglip2 --image-root assets/wiki-v16/images \
  --out outputs/agriagent-quickstart/prediction
~~~

| Output file | Contents |
| :--- | :--- |
| `step1.jsonl` | Initial answer, tool calls, and error details if present |
| `reviews.jsonl` | Conflict candidates, presentation orders, votes, and review errors if present |
| `predictions.jsonl` | Canonical `step1_code` and `final_code` per image. Unmapped codes are JSON `null`. |

## Evaluation

### Score predictions

For Test1019, use the original query images and a truth JSONL file with `image_sha256` and `true_code` on every row. The scorer pairs predictions and truth one-to-one by image SHA-256.

~~~bash
.venv-agent/bin/python -m new_agent.score \
  --predictions outputs/agriagent-quickstart/prediction/predictions.jsonl \
  --truth assets/test1019-truth.jsonl
~~~

### Replay the historical benchmark

If you have the archived Test1019 run, replay its raw review answers on CPU and check both predictions for each image against `evaluation/paired.csv`. Pass `--image-root` to also verify reference selection, image hashes, and presentation order.

~~~bash
.venv-agent/bin/python -m new_agent.replay \
  --archive-run /path/to/run_20261118_174647_gNlZXt \
  --image-root assets/wiki-v16/images
~~~

The benchmark used two A800 GPUs, each serving an identical Epoch 6 replica with a 65,536-token context, up to eight concurrent sequences, and up to seven images per request. GPU 1 also hosted the reranker. For this layout, give the second replica its own run directory and use `--port 18083 --memory-fraction 0.5`. Pass `--api-base http://127.0.0.1:18082/v1 --api-base http://127.0.0.1:18083/v1` to `new_agent.run`. Both orders for a given image go to the same replica.

### Run unit tests

~~~bash
.venv-agent/bin/python -m unittest discover -s tests
~~~

See the source and license for the bundled Qwen reranker. [Third-party notices](THIRD_PARTY.md)
