import os
import sys
import torch
from src.data import prepareData, formatMessage, encodeData
from src.model import languageModel
from src.train import trainModel
from src.chat import chat

def main():
    # see if to use gpu or cpu
    deviceType = "cuda" if torch.cuda.is_available() else "cpu" 

    blockSize = 256 # how many tokens ai can look at one flashcard
    batchSize = 64 # how many flashcards can ai study at same time
    maxSteps = 1000  # how many study steps to run

    # load dataset train tokenizer and split train data 
    tokenizer, trainData, dataKeep = prepareData(10000, 0.9, "data_cache") 
    vocabSize = tokenizer.get_vocab_size()

    model = languageModel(vocabSize, blockSize).to(deviceType) # build ai brain to move it to device

    totalParams = 0

    for param in model.parameters():
        totalParams += param.numel()

    print("Total parameters model:", totalParams) #check how much parameters it has

    # create optimizer that starts moving brains weights during training (adamw)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4)

    modelPath = "data_cache/model.pt"

    print("[1] Chat")
    print("[2] Train")
    print("[3] Fine tune")
    choice = input("Pick 1 or 2: ")

    if choice == "1":
        # Load the saved brain and go straight to chat
        model.load_state_dict(torch.load(modelPath, map_location=deviceType, weights_only=True))
        chat(model, tokenizer, deviceType)

    elif choice == "2":

        if os.path.exists(modelPath):#just in case so we dont replace it
            model.load_state_dict(torch.load(modelPath, map_location=deviceType, weights_only=True))

        start = int(input("What step are we resuming from? (0 for brand new): "))
        trainModel(model, optimizer, trainData, dataKeep, blockSize, batchSize, deviceType, maxSteps, startStep=start)
        torch.save(model.state_dict(), modelPath)
        chat(model, tokenizer, deviceType)
    elif choice == "3":
        model.load_state_dict(torch.load(modelPath, map_location=deviceType, weights_only=True))

        customChats = [ # just like a custom data set I can add onto while training
            formatMessage("user", "Hello") + formatMessage("bartholomew", "Hello! How are you doing today?"),
        ]

                # Generate basic math examples from 0 to 10
        for a in range(11):
            for b in range(11):
                customChats.append(formatMessage("user", f"what is {a}+{b}") + formatMessage("bartholomew", f"{a} + {b} is {a + b}!"))
                customChats.append(formatMessage("user", f"What is {a} + {b}?") + formatMessage("bartholomew", f"{a} + {b} is {a + b}!"))
                if a >= b:
                    customChats.append(formatMessage("user", f"what is {a}-{b}") + formatMessage("bartholomew", f"{a} - {b} is {a - b}!"))

        customData = encodeData(tokenizer, customChats * 20)

        trainModel(model, optimizer, customData, customData, blockSize, batchSize, deviceType, maxSteps=80, startStep=0)
        torch.save(model.state_dict(), modelPath)
        chat(model, tokenizer, deviceType)
        

if __name__ == "__main__":
    main()