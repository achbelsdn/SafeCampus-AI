# SafeCampus AI

**Early Psychological Distress Detection & Active Orientation Tool for University Students**

Built for **ForgeHacks December 2026** | Track: AI for Social Good / AI + Education

---

## Overview

SafeCampus AI is an AI-powered decision support tool designed for university health services. It analyzes student messages to assess risk levels, identify major stress factors, and generate immediate action plans. It also provides a batch admin mode for psychologists to prioritize urgent cases.

> **Disclaimer**: This tool is an aid for mental health professionals. It is **not** a substitute for professional diagnosis or emergency services. In case of immediate danger, contact emergency services or campus helplines.

## Key Features

- Multilingual few-shot risk assessment (Low / Medium / High)
- Stress factor classification (Academic, Social Isolation, Financial, General Stress, None)
- Immediate actionable orientation plan
- Admin batch analysis + CSV export for emergency reports
- Optimized inference on Google Colab (T4 GPU, float16)

## Tech Stack

- **Model**: `google/flan-t5-large` (780M parameters)
- **Optimization**: `torch.float16` on NVIDIA T4 (16GB VRAM)
- **Interface**: Gradio 6.0
- **Inference params**: temperature=0.1, do_sample=False, max_new_tokens=80

## Quick Start (Google Colab)

1. Open the notebook `SafeCampus_AI.ipynb`
2. Run all cells
3. The Gradio interface will launch with a public link

## Project Structure

```
├── README.md
├── SafeCampus_AI.ipynb      # Main notebook (ready to run)
├── app.py                    # Gradio app (standalone)
├── requirements.txt
└── prompts/
    └── few_shot_template.txt
```

## Submission Notes for ForgeHacks

- Real-world impact on student mental health
- Thoughtful AI integration (few-shot structured output, not a simple wrapper)
- Working demo with admin features
- Clear disclaimers and ethical considerations

---

Made for ForgeHacks December 2026