# Bartholomew Transformer
![Tests](https://github.com/TimOdemchuk/Bartholomew-Transformer/actions/workflows/tests.yml/badge.svg)

My first AI chatbot built from scratch in Python and PyTorch. It trains on a custom BPE tokenizer and learns from conversational datasets on GPU (or CPU depending on your device) and lets you chat with it within a terminal.

# What it has
- Custom BPE tokenizer made with Hugging Face `tokenizers`
- Decoder only transformer built from scratch in PyTorch with causal attention and top-k sampling
- Terminal menu to chat, train, or fine tune your saved model

# How to run it
```bash
pip install -r requirements.txt
python main.py
```

When it starts just pick an option:
- `[1] Chat` - load your saved model and talk to it
- `[2] Train` - train a new model or resume from a step
- `[3] Fine tune` - fine tune your saved model on custom chats

# Tests
```bash
pip install pytest
pytest
```

---
<sub>Thanks to [Jeremiah-Jahnke](https://github.com/Jeremiah-Jahnke) for explaining some concepts along the way!</sub>
