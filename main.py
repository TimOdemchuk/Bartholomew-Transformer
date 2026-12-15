import os
import sys
import torch
from src.data import prepareData
from src.model import languageModel
from src.train import trainModel
from src.chat import chat

def main():
    # see if to use gpu or cpu
    deviceType = "cuda" if torch.cuda.is_available() else "cpu" 

    blockSize = 256 # how many tokens ai can look at one flashcard
    batchSize = 64 # how many flashcards can ai study at same time
    maxSteps = 10000 # how many study steps to run

    # load dataset train tokenizer and split train data 
    tokenizer, trainData, dataKeep = prepareData(10000, 0.9, "data_cache") 
    vocabSize = tokenizer.get_vocab_size()

    model = languageModel(vocabSize, blockSize).to(deviceType) # build ai brain to move it to device

    totalParams = 0

    for param in model.parameters():
        totalParams += param.numel()

    print("Total parameters model:", totalParams) #check how much parameters it has

    # create optimizer that starts moving brains weights during training (adamw)
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4)

    modelPath = "data_cache/model.pt"

    # so we dont just rewrite everything
    if os.path.exists(modelPath):
        model.load_state_dict(torch.load(modelPath, map_location=deviceType, weights_only=True))
    else:
        # Otherwise, train it and save the brain for next time
        trainModel(model, optimizer, trainData, dataKeep, blockSize, batchSize, deviceType, maxSteps)
        torch.save(model.state_dict(), modelPath)

    chat(model, tokenizer, deviceType)

    chat(model, tokenizer, deviceType)
if __name__ == "__main__":
    main()