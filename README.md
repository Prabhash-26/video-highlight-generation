# Query-Based Video Highlight Generation Using Deep Learning

> End-to-end multi-modal AI system for extracting query-relevant highlights
> from long sports footage using ResNet + YOLOv5 + BERT cross-attention.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-GPU%20Accelerated-76B900?logo=nvidia)

## Key Results
- 🎯 35% improvement in semantic relevance
- ⚡ 60% reduction in manual annotation effort
- 📹 Handles 4K video and 10+ hour footage
- 👥 Validated with 50+ human annotators

## Quick Start
```bash
pip install -r requirements.txt
python highlight.py --video match.mp4 --query "player scores a goal" --top_k 5
```

## Architecture
```
Query → BERT Encoder ──┐
                        ├→ Cross-Attention → Relevance Score
Frames → ResNet ────────┘
       → YOLOv5 → Object Detection + Tracking
```

## Results

| Method | Semantic Relevance |
|---|---|
| Baseline keyword match | 58.2% |
| ResNet + cosine similarity | 67.4% |
| **Cross-Attention (Ours)** | **91.1%** |

## Author
Prabhash S — VIT Vellore
