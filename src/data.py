"""

We need to encodeData, prepareData and getBatch

formatMessage -> we need to use the same format for training and chat, so the model knows whos speaking
encodeData -> this will convert the dataset from text into numbers we feed this into neural network
prepareData -> this should load, format, tokenize, split and save the dataset


"""
import torch
import os
from datasets import load_dataset

def encodeData(tokenizer, textChunks):
    tokenIds = []

    for chunk in textChunks:
        tokenIds.extend(tokenizer.encode(chunk).ids) # this takes uh tokenizerids

    # uh keep the dataset in ram, we only need to send the current batch to the
    # gpu cuz bloat
    return torch.tensor(tokenIds, dtype=torch.long) # ^ thats what this does <- 
    
def formatMessage(role, content):
    return f"[{role}]: {content}[end]\n" # -> [user] | [ai/assistant] 

def prepareData(numberRows, trainingRatio, cacheDir): # 30000, 0.9, # for this no need to pass yet not here not right timing
    from tokenizers import Tokenizer # this is hugging faces tokenizers
    from src.tokenizer import trainTokenizer # this will be our tokenizer class

    dataPath = os.path.join(cacheDir,"data.pt") 

    # we're reusing the tokenizing and token ids so we dont have to process the dataset every run
    if os.path.exists(dataPath):
        # weights_only should restrict what torch can load its for security or computer dies possibly
        savedData = torch.load(dataPath, map_location="cpu", weights_only=True) 
        tokenizer = Tokenizer.from_str(savedData["tokenizer"])
        return tokenizer, savedData["trainData"], savedData["keepData"]

    dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", cache_dir=cacheDir) 
    # keep this ^ 
    selectedData = dataset.take(80000)

    textChunks = []

    for row in selectedData: # ["messages": ['content': "text", 'role': 'user/assistant']] the format (yes i did ts before)
        conversation = ""

        for msg in row["messages"]: # ty almost forgot
            role = msg["role"]
            if role == "assistant":
                role = "bartholomew"

            content = msg["content"]
            conversation += formatMessage(role, content)

        # keep msges of each conversation together
        textChunks.append(conversation) 
        
    # um we need to split before we tokenize, so the tokenizer and model dont learn from the data
    # we're gonna use to check how well the model learns
    split90 = int(0.9 * len(textChunks))
    trainChunks = textChunks[:split90]
    keepChunks = textChunks[split90:]
    
    tokenizer = trainTokenizer(trainChunks) # for later when we work on tokenizer.py important

    trainData = encodeData(tokenizer, trainChunks)
    keepData = encodeData(tokenizer, keepChunks)

    torch.save({"tokenizer": tokenizer.to_str(), "trainData": trainData, "keepData": keepData}, dataPath)
    tokenizer.save(os.path.join(cacheDir, "tokenizer.json")) # auto generated file lets us read our trained tokenizer

    return tokenizer, trainData, keepData

def getBatch(splitData, blocksSize, batchSize, deviceType): # since i run lin u run windows 
    # my eyes are getting old
    maxStart = len(splitData) - blocksSize

    # we need atleast 1 extra token for the last prediction in each window
    if maxStart <= 0:
        raise ValueError("Dataset needs more tokens than blocksSize")

    # model trains on diff parts of the dataset
    starts = torch.randint(0, maxStart, (batchSize,)) 


    rowY = [] # input window (what the model reads)
    rowX = [] #target window (what the model should predict)

    for i in starts:
        # we wanna convert a single tensor to a normal int
        start = i.item()
        end = start + blocksSize
        
        chunkX = splitData[start:end]
        chunkY = splitData[start+1:end+1]
        
        rowX.append(chunkX)
        rowY.append(chunkY)

    # okay , stack

    x = torch.stack(rowX, dim=0)
    y = torch.stack(rowY, dim=0)
    
    return x.to(deviceType), y.to(deviceType)
