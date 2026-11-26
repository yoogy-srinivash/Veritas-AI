# Veritas AI

**Multimodal content verification and explainable media manipulation detection**

Veritas AI is a local research prototype that investigates an image together with its accompanying caption or claim. It combines a pretrained cross-attention manipulation detector with project-trained synthetic-image and image–text consistency classifiers, calibrated scores, and evidence-based explanations.

The application reports **REAL**, **FAKE**, or **UNCERTAIN**, with separate assessments for localized manipulation, AI-generated origin and contextual mismatch. These are model-based assessments, not independent fact-checking or proof of authenticity.

**Python · PyTorch · HAMMER · CLIP ViT-L/14 · FastAPI · React · TypeScript · CUDA**

## Performance at a glance

| DGM4 selective accuracy | Prediction coverage | GenImage unseen accuracy | NewsCLIPpings accuracy |
| :---: | :---: | :---: | :---: |
| **90.01%** | **88.02%** | **93.65%** | **77.06%** |

| Visual localization IoU@50 | Full-test manipulation ROC-AUC | Local inference latency | Peak allocated GPU memory |
| :---: | :---: | :---: | :---: |
| **92.04%** | **0.9256** | **343.69 ms** | **3,112.31 MB** |

> **Evaluation scope:** Detection metrics above come from the frozen Stage B evaluation; runtime measurements come from Phase A7 on an RTX 4050 Laptop GPU (6 GB VRAM, batch size 1). The selective accuracy excludes abstentions. Later verdict-policy refinements (v1.2 in the current source) have not been established to reproduce these benchmark results. Metrics refer to different tasks and must not be combined into one overall accuracy.

[Architecture](#system-architecture) · [HAMMER](#inside-hammer) · [Evaluation](#evaluation-results) · [Setup](#requirements--setup) · [Limitations](#limitations-and-responsible-use) · [References](#references-and-attribution)

## What Veritas AI detects

| Assessment | What it examines | Evidence |
| --- | --- | --- |
| Multimodal manipulation | Face swaps, facial attribute edits, text swaps and text attribute edits | Manipulation score, category probabilities, predicted image region and caption words |
| Synthetic image origin | Whether visual characteristics resemble AI-generated imagery | Calibrated synthetic-origin score |
| Contextual mismatch | Whether image and caption appear semantically inconsistent | Calibrated mismatch score |
| Unified verification | Whether the available evidence supports a verdict or warrants abstention | Verdict, uncertainty reasons and plain-English explanation |

The web interface supports image upload, caption entry, actual model inference, image-region overlays, altered-word highlights, technical details and a gallery of 20 demonstration pairs. AI-generated media is not inherently deceptive; a low manipulation score does not establish that a claim is true.

## System architecture

The active Phase A7 architecture uses a single primary multimodal manipulation model and a shared CLIP backbone for two complementary detection tasks. Earlier experimental models are not loaded during normal application inference.

```mermaid
flowchart TD
    I["Image"] --> H["HAMMER - pretrained"]
    T["Caption / claim"] --> H
    I --> V["CLIP vision encoder"]
    T --> L["CLIP text encoder"]
    subgraph CLIP["Shared frozen CLIP ViT-L/14"]
        V
        L
    end
    V --> S["Synthetic-image MLP"]
    V --> C["Cosine similarity + logistic regression"]
    L --> C
    H --> M["Manipulation score, types, regions, words"]
    M --> A["Temperature scaling"]
    S --> B["Platt scaling"]
    C --> D["Platt scaling"]
    A --> E["Veritas verification engine"]
    B --> E
    D --> E
    T --> E
    E --> F["REAL / FAKE / UNCERTAIN"]
    E --> G["Evidence, applicability and explanations"]
    F --> UI["FastAPI + React interface"]
    G --> UI
```

| Runtime component | Architecture | Role / provenance |
| --- | --- | --- |
| HAMMER | ViT-B/16 + BERT + hierarchical cross-attention | Official pretrained manipulation model from Shao et al. |
| CLIP | ViT-L/14 image and text encoders | Frozen third-party feature extractor shared by both specialist heads |
| `A6_Syn_MLP_128_NormCLIP` | Normalized 768-dimensional image features + StandardScaler + MLP | Project-trained synthetic-image classifier |
| `C0_cosine_lr` | Logistic regression on negative image–text cosine similarity | Project-trained contextual consistency classifier |
| `VerificationEngine` | Task-specific calibration + rule-based decision and explanation logic | Project implementation |

See [architecture specification](docs/ARCHITECTURE.md) and [Phase A7 integration report](PHASE_A7_HAMMER_INTEGRATION_REPORT.md).

## Inside HAMMER

**HAMMER (Hierarchical Multi-modal Manipulation Reasoning Transformer)** was introduced in *Detecting and Grounding Multi-Modal Media Manipulation* (CVPR 2023). Its purpose is to detect manipulated image–text pairs and localize the suspected edits, rather than merely return a binary label.

```mermaid
flowchart TD
    I["RGB image - resized to 256 x 256"] --> V["ViT-B/16 visual encoder"]
    T["Caption - BERT tokenizer"] --> L["BERT text encoder"]
    V --> F["Cross-modal attention and aggregation"]
    L --> F
    F --> H1["Binary manipulation head"]
    F --> H2["Multi-label manipulation-type head"]
    F --> H3["Visual bounding-box grounding"]
    F --> H4["Text token grounding"]
```

*Conceptual inference schematic, adapted from the HAMMER architecture; the original paper describes the detailed hierarchical attention and training paths.*

HAMMER combines modality-specific features with learned cross-modal interactions. The original training framework uses manipulation-aware contrastive learning and fine-grained manipulation grounding. Veritas AI integrates the authors' trained checkpoint through an inference-only adapter; it does not claim to have trained HAMMER from scratch.

| HAMMER output | Interpretation |
| --- | --- |
| Binary manipulation head | Probability-like score for pristine versus manipulated media |
| Multi-label classification head | Face swap, face attribute, text swap, text attribute |
| Bounding-box head | Predicted manipulated region mapped back to original image pixels |
| Token classification head | Suspected edited words mapped to the original caption |

The localization outputs are model-derived evidence, not proof that a specific region or word was altered. Their applicability is limited outside the human-centric news domain.

**Implementation:** [HAMMER adapter](src/models/hammer_adapter.py) · [Official HAMMER repository](https://github.com/rshaojimmy/MultiModal-DeepFake) · [CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/html/Shao_Detecting_and_Grounding_Multi-Modal_Media_Manipulation_CVPR_2023_paper.html)

## Evaluation results

### 1. Multimodal manipulation detection — DGM4

The primary local test set is the donor-disjoint DGM4 subset. The original frozen Stage B policy abstained on 267 of 2,229 pairs. The remaining 1,962 accepted predictions achieved 90.01% accuracy.

| Metric | Primary donor-disjoint test | Original test subset |
| --- | ---: | ---: |
| Total samples | 2,229 | 2,246 |
| Accepted samples | 1,962 | 1,977 |
| Abstention rate | 11.98% | 11.98% |
| Selective accuracy | **90.01%** | **90.09%** |
| Balanced accuracy (accepted) | 86.91% | 86.94% |
| Macro F1 (accepted) | 0.8787 | 0.8791 |
| ROC-AUC (accepted) | 0.9378 | 0.9378 |
| ROC-AUC (full test) | 0.9256 | 0.9255 |
| PR-AUC (full test) | 0.9600 | — |

**Confusion matrix — accepted predictions only (primary test)**

| Actual / predicted | REAL | FAKE |
| --- | ---: | ---: |
| Pristine | 471 | 125 |
| Manipulated | 71 | 1,295 |

Of the full 2,229 samples, 1,766 were correctly classified, 196 were incorrectly classified and 267 were abstained on. The 90.01% accepted accuracy therefore must not be interpreted as accuracy at full coverage.

<details>
<summary><strong>Per-category results (accepted accuracy and abstention)</strong></summary>

| Manipulation category | Samples | Accepted accuracy | Abstention |
| --- | ---: | ---: | ---: |
| Pristine | 747 | 79.03% | 20.21% |
| Face swap | 452 | 93.86% | 9.96% |
| Face attribute | 396 | 95.64% | 7.32% |
| Text swap | 217 | 87.96% | 11.98% |
| Text attribute | 88 | 92.59% | 7.95% |
| Face swap + text swap | 128 | 100% | 3.91% |
| Face swap + text attribute | 50 | 97.87% | 6.00% |
| Face attribute + text swap | 112 | 100% | 0.89% |
| Face attribute + text attribute | 39 | 100% | 0.00% |

Small category counts and selective evaluation limit interpretation of the perfect scores.

</details>

### 2. AI-generated image detection and image–text consistency

| Task / test partition | Samples | Accuracy | Balanced accuracy | Macro F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GenImage — seen generator families | 366 | 97.27% | 97.25% | 0.9726 | 0.9929 | 0.9942 |
| GenImage — unseen generator families | 1,040 | **93.65%** | 93.65% | 0.9365 | 0.9812 | 0.9793 |
| NewsCLIPpings — contextual consistency | 497 | **77.06%** | 77.08% | 0.7689 | 0.8588 | 0.8711 |

"Unseen" refers to generator families excluded from training the project head, not necessarily unfamiliar to CLIP pretraining or representative of every modern image generator.

### 3. Evidence localization

| Metric | Evaluation subset | Result |
| --- | --- | ---: |
| Mean bounding-box IoU | 1,093 samples with ground-truth and predicted boxes | 0.7711 |
| IoU ≥ 0.50 | Same box subset | 92.04% |
| IoU ≥ 0.75 | Same box subset | 76.67% |
| Mean word-level F1 | 519 samples with manipulated-token annotations | 0.6177 |

These subset-specific localization scores are not equivalent to evaluation across all images or captions.

### 4. Does multimodal fusion help?

HAMMER modality-ablation experiment on 100 balanced development pairs:

| Input configuration | Accuracy | ROC-AUC |
| --- | ---: | ---: |
| Text only (blank gray image) | 55.00% | 0.5398 |
| Image only (blank caption) | 82.00% | 0.8654 |
| Image + text | **85.00%** | **0.9380** |

This masking-based ablation is evidence of the contribution of both modalities on this small development set; it is not a comparison of separately trained unimodal HAMMER classifiers.

### 5. Calibration and uncertainty

The frozen Stage B evaluation used temperature scaling for HAMMER (`T = 5.2603`) and Platt scaling for the specialist detectors.

| Detector | Calibration samples | ECE before → after | Brier before → after |
| --- | ---: | ---: | ---: |
| HAMMER | 400 | 0.1379 → 0.0620 | 0.1377 → 0.1057 |
| Synthetic-image classifier | 360 | 0.0255 → 0.0150 | 0.0249 → 0.0250 |
| Contextual consistency classifier | 347 | 0.1865 → 0.0475 | 0.1645 → 0.1239 |

Lower expected calibration error (ECE) is preferable, but calibration does not guarantee correctness on unfamiliar content. The synthetic classifier's Brier score did not improve.

```mermaid
flowchart TD
    A["Calibrated task-specific signals"] --> B["Check availability, disclosure and applicability"]
    B --> C["Evidence and abstention rules"]
    C --> R["REAL - no sufficient deception signal detected"]
    C --> U["UNCERTAIN - insufficient or conflicting evidence"]
    C --> F["FAKE - strong manipulation evidence under policy"]
    R --> D["Plain-English explanation"]
    U --> D
    F --> D
```

The diagram is a conceptual overview, not an exact executable decision tree. The [current verification engine](src/stage_b/verification_engine.py) includes later disclosure and contradictory-evidence handling. The historical Stage B scores have not been re-established for that revised policy.

**Evaluation sources:** [Stage B report](STAGE_B_FINAL_VERIFICATION_REPORT.md) · [DGM4 JSON](reports/stage_b_final_eval_dgm4.json) · [GenImage JSON](reports/stage_b_final_eval_genimage.json) · [NewsCLIPpings JSON](reports/stage_b_final_eval_nc.json) · [Ablation JSON](reports/stage_b_modality_ablation.json) · [Calibration JSON](reports/stage_b_calibration_report.json).

## Development history and benchmark context

<details>
<summary><strong>Earlier fusion experiments and transition to HAMMER</strong></summary>

The project first trained lightweight unimodal and multimodal baselines, expanded the eligible DGM4 training pool to 28,408 records and investigated both feature-level and decision-level fusion. These research artifacts are distinct from the current runtime.

| DGM4 validation model (2,250 pairs) | Accuracy | Macro F1 | ROC-AUC |
| --- | ---: | ---: | ---: |
| A3 CLIP feature fusion | 69.64% | 0.6746 | 0.7560 |
| A6 CLIP + DeBERTa decision fusion | 69.16% | 0.6857 | 0.7987 |
| A6 CLIP + DeBERTa feature fusion | 70.27% | 0.6980 | 0.7982 |
| A7 official pretrained HAMMER | **85.96%** | **0.8362** | **0.9299** |

The A7 gain reflects adoption of an externally trained specialist, not an improvement to HAMMER's original weights. Training histories and selection procedures differ.

[Phase A6 report](PHASE_A6_OPTIMIZATION_REPORT.md) · [Phase A7 report](PHASE_A7_HAMMER_INTEGRATION_REPORT.md)

![Historical Phase A6 model optimization comparison](reports/a6_phase_comparison_chart.png)

*Historical validation chart from Phase A6; not a final test comparison.*

</details>

## Datasets

| Dataset | Purpose | Evaluation in this project |
| --- | --- | --- |
| [DGM4](https://huggingface.co/datasets/rshaojimmy/DGM4) | Human-centric image–text manipulation and grounding | 2,229-pair primary test subset; earlier project-trained fusion experiments used up to 28,408 training pairs |
| [GenImage](https://github.com/GenImage-Dataset/GenImage) | Synthetic image origin | 366 seen-family and 1,040 unseen-family test images |
| [NewsCLIPpings](https://github.com/g-luo/news_clippings) | Out-of-context image–caption pairing | 497 test pairs |
| [VERITE](https://github.com/stevejpapad/VERITE) | External misinformation generalization | Not run: local image archive was incomplete |

Dataset labels represent different tasks. Synthetic origin and semantic mismatch must not automatically be equated with deception. See the [dataset audit](reports/dataset_audit.md) and [Stage C audit](reports/stage_c_audit.json).

## Runtime and engineering

Phase A7 local benchmark on NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Windows 11, batch size 1:

| Configuration | Latency per pair | Peak allocated VRAM |
| --- | ---: | ---: |
| HAMMER FP32 | 174.25 ms | 1,831.59 MB |
| HAMMER FP16 autocast | 142.65 ms | 2,288.56 MB |
| Full Phase A7 inference pipeline | 343.69 ms | 3,112.31 MB |

These measurements exclude browser rendering and network overhead. Actual application latency depends on hardware and input.

Stage C reported 84 passing automated tests across isolated test suites (41 A0–A6, 4 A7, 27 Stage B, 12 API) and a successful TypeScript/Vite production build. These are historical checks, not live CI status.

## Requirements & setup

The documented development environment is Windows 11, Python 3.12, PyTorch 2.6.0+cu124, Transformers 4.57.6, timm 1.0.31, Node.js 24+ and npm. CUDA is recommended for the demonstrated performance; the API includes CPU fallback.

The GitHub repository does **not** include trained model binaries or the upstream HAMMER checkout. A fresh clone is not sufficient for offline inference until local model artifacts and dependencies have been provisioned.

1. Clone the repository and create the Python environment:

   ```powershell
   git clone https://github.com/yoogy-srinivash/Veritas-AI.git D:\VeritasAI
   Set-Location D:\VeritasAI
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Obtain the official HAMMER code and authors' trained checkpoint through the [upstream repository](https://github.com/rshaojimmy/MultiModal-DeepFake), respecting its license. The tested upstream revision is `33fc04f3a1f550f923848737c864eea32556f699`; place the checkout under `third_party/MultiModal-DeepFake`.
3. Provision the original local project artifacts and calibration configuration, and populate the required Hugging Face/PyTorch caches under `data/cache/`. Verify the expected paths in the architecture and Stage B reports.

| Required artifact | Expected path |
| --- | --- |
| Official trained HAMMER weights | `checkpoints/HAMMER_checkpoint_best.pth` |
| Project synthetic-image classifier | `checkpoints/a6_syn_mlp_128_norm_clip.pt` |
| Project contextual consistency classifier | `checkpoints/nc_c0_cosine_lr.joblib` |
| Calibration parameters | `checkpoints/stage_b_calibration.json` |
| Frozen evaluation configuration | `checkpoints/stage_b_frozen_config.json` |

HAMMER checkpoint SHA-256: `edb26f1ea2787119089437c21ac912706f4a59bfcd530ec7af1e06e40ae5d85e`. This is the locally recorded hash from the Phase A7 report, not an upstream signed checksum.

The project-trained heads and local configuration must be supplied or reproduced separately; no public binary download is asserted here.

Install frontend dependencies:

```powershell
Set-Location D:\VeritasAI\frontend
npm install
```

## Running the application

```powershell
Set-Location D:\VeritasAI
.\start_veritas.ps1
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173) for the application. The API runs at [http://127.0.0.1:8000](http://127.0.0.1:8000).

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Model readiness and device status |
| `POST /analyze` | Multipart image + caption verification |
| `GET /demo/examples` | Demo manifest |
| `GET /demo/image/{example_id}` | Allowlisted original demo image |
| `GET /demo/thumb/{example_id}` | Allowlisted thumbnail |

GPU requests are serialized to reduce memory pressure. Stop existing GPU server instances before launching model-loading integration tests.

## Running automated tests

The Stage C report notes Windows memory-map conflicts when repeatedly loading CLIP within one process. Run test suites separately if necessary:

```powershell
Set-Location D:\VeritasAI
$python = ".\.venv\Scripts\python.exe"
& $python -m pytest tests/test_phase_a0.py tests/test_phase_a1.py tests/test_phase_a2.py tests/test_phase_a3.py tests/test_phase_a4.py tests/test_phase_a5.py tests/test_phase_a6.py -v
& $python -m pytest tests/test_phase_a7.py -v
& $python -m pytest tests/test_stage_b.py -v
& $python -m pytest tests/test_stage_c_api.py -v
```

Frontend build:

```powershell
Set-Location D:\VeritasAI\frontend
npm run build
```

## Repository structure

```text
Veritas-AI/
├── src/
│   ├── models/          # HAMMER adapter and pretrained/project model components
│   ├── inference/       # Active multimodal pipeline
│   ├── stage_b/         # Calibration, verification and evaluation
│   ├── training/        # Earlier model training experiments
│   └── api/             # FastAPI backend
├── frontend/           # React + TypeScript interface
├── data/               # Manifests, cache and local demo assets
├── checkpoints/        # Local model artifacts (not committed)
├── reports/            # Experiment and evaluation artifacts
├── docs/               # Architecture and progress documentation
├── notebooks/          # Research notebooks
├── tests/              # Automated regression tests
└── start_veritas.ps1   # Local application launcher
```

## Limitations and responsible use

- **Not a fact-checker:** REAL means the policy did not find sufficient evidence of deception, not that an event, identity, date or claim was independently verified.
- **Domain limitations:** HAMMER was designed for human-centric news manipulation. Localization and confidence may be unreliable on non-human or entirely synthetic images.
- **Compression and blur:** In the Stage B 30-sample robustness experiment, JPEG QF70 changed 13 verdicts (43.3%). The synthetic-image detector also showed reduced natural-image specificity under blur and resizing.
- **Evaluation caveats:** Calibration and development partitions share 17 content groups, although the audit reported no group overlap with the locked tests. The original authors' validation split may also have influenced checkpoint selection.
- **Policy versioning:** Stage B results describe the frozen historical decision policy, not the subsequently revised live verdict logic.
- **Generalization:** VERITE was not evaluated because image files were missing; coverage of newer AI image generators remains unverified.
- **Human review:** Fifteen difficult cases are documented; human explanation-quality review was still pending in the Stage C report.

Use model evidence as a starting point for investigation and human verification, particularly for high-stakes content.

## Documentation & reports

- [Architecture specification](docs/ARCHITECTURE.md)
- [Progress log](docs/PROGRESS.md)
- [Phase A6 optimization report](PHASE_A6_OPTIMIZATION_REPORT.md)
- [Phase A7 HAMMER integration report](PHASE_A7_HAMMER_INTEGRATION_REPORT.md)
- [Stage B final verification report](STAGE_B_FINAL_VERIFICATION_REPORT.md)
- [Stage C application report](STAGE_C_FINAL_REPORT.md)
- [Robustness evaluation](reports/stage_b_robustness_report.json)
- [Difficult-case analysis](reports/stage_b_difficult_cases.json)

## References and attribution

Veritas AI uses the official pretrained HAMMER checkpoint and a frozen OpenAI CLIP backbone. The synthetic-image head, contextual consistency head, application integration, earlier fusion experiments, calibration and verification logic are project contributions; HAMMER itself is not.

1. R. Shao, T. Wu, and Z. Liu, "[Detecting and Grounding Multi-Modal Media Manipulation](https://openaccess.thecvf.com/content/CVPR2023/html/Shao_Detecting_and_Grounding_Multi-Modal_Media_Manipulation_CVPR_2023_paper.html)," CVPR, 2023.
2. R. Shao, T. Wu, J. Wu, L. Nie, and Z. Liu, "[Detecting and Grounding Multi-Modal Media Manipulation and Beyond](https://arxiv.org/abs/2309.14203)," IEEE TPAMI, 2024.
3. A. Radford et al., "[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)," ICML, 2021.
4. [GenImage](https://github.com/GenImage-Dataset/GenImage) and [NewsCLIPpings](https://github.com/g-luo/news_clippings) dataset projects.

HAMMER upstream code is distributed under the [S-Lab License 1.0](https://github.com/rshaojimmy/MultiModal-DeepFake/blob/main/LICENSE), subject to its non-commercial research conditions. Checkpoint and dataset usage and redistribution must comply with their respective terms. No broader commercial-use permission is implied.
