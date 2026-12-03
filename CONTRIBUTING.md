# Contributing to PhytoSim AI

Thank you for contributing to PhytoSim AI.

## Principles
1. **Model-Independent Core:** Core application changes must install and run on CPU without requiring PyTorch, TensorFlow, CUDA, or model weights.
2. **Never Commit Weights or Secrets:** Do not commit `.pt`, `.pth`, `.safetensors`, `.gguf`, `.onnx`, `.env`, private SQLite databases, or uploaded field images.
3. **Scientific Honesty:** Never fabricate predictions, confidence scores, or benchmark metrics.

## Local Verification Before Opening a PR
```bash
pytest tests/test_contracts.py tests/test_fieldwork.py -v
python scripts/security_audit.py
npx tsc --noEmit && npm run build
```
