import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from src.tokenizer import trainTokenizer
from src.model import languageModel

def testTokenizerEncodeDecode():
    sampleTexts = [
        "[user] Hello there [end]",
        "[bartholomew] Hello! How are you doing today? [end]",
        "[user] I am doing good [end]"
    ]

    tokenizer = trainTokenizer(sampleTexts)
    message = "Hello there"
    encoded = tokenizer.encode(message)
    decoded = tokenizer.decode(encoded.ids)

    assert len(encoded.ids) > 0
    assert decoded == message

def testModelForwardShape():
    vocabSize = 128
    blocksSize = 16
    batchSize = 2
    seqLen = 8

    model = languageModel(vocabSize, blocksSize)
    model.eval()

    dummyInput = torch.randint(0, vocabSize, (batchSize, seqLen))
    with torch.no_grad():
        logits = model(dummyInput)

    assert logits.shape == (batchSize, seqLen, vocabSize)
