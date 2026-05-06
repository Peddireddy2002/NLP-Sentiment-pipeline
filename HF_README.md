---
title: NLP Sentiment Intent Pipeline
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# NLP Sentiment & Intent Pipeline

Multi-class sentiment classification using fine-tuned DistilBERT.

## Endpoints
- `GET /health`
- `POST /predict` — single prediction
- `POST /predict/batch` — batch predictions

## Example Request
```json
{
  "text": "I absolutely loved this product!",
  "return_probabilities": true
}
```
