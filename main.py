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

    # create optimizer that starts moving brains weights during training (adamw)
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4)

    trainModel(model, optimizer, trainData, dataKeep, blockSize, batchSize, deviceType, maxSteps)

    chat(model, tokenizer, deviceType)
if __name__ == "__main__":
    main()