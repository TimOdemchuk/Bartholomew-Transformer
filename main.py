# torch.tensor(<token ids>, dtype=torch.long <type>, device = "cuda" <string>

import torch
# from torch import nn
# from torch.utils.data import DataLoader
# from torchvision import datasets
# from torchvision.transforms import v2
from datasets import load_dataset


deviceType = "cuda" if torch.cuda.is_available() else "cpu" # see if to use gpu or cpu

print("Using device:",deviceType)

# load_dataset -> return IterableDataset
dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", cache_dir="./data_cache") #chat, datasplit, cache
selectedData =  dataset.select(range(10000)) # ["messages": ['content': "text", 'role': 'user/assistant']]


# make dataset into chunks
textChunks = []

for row in selectedData:
    for msg in row["messages"]:
        role = msg["role"]
        content = msg["content"]
        textChunks.append(f"[{role}]: {content}\n")

allText = "\n---\n".join(textChunks) # Combine chunks into one

# each character has a id
characters = sorted(list(set(allText))) #each unique character
vocabSize = len(characters) # 145 vocab size
characterToId = {}
idToCharacter = {}

# neutral networks only do math with numbers
for index,value in enumerate(characters):
    characterToId[value] = index # ["a"] = 1
    idToCharacter[index] = value # [1] = "a"

# convert to tokens
tokenIds = []
for character in allText:
    tokenIds.append(characterToId[character]) # tokenIds[1] = "a"

data = torch.tensor(tokenIds, dtype = torch.long, device = deviceType) # converts it into a tensor and sends to gpu (better because they are WAY faster than normal lists)
print(data) #tensor([61, 87, 85,  ..., 70, 16,  1], device='cuda:0')

# TRAINING
split90Percent = int(0.9 * len(data)) # hold 10% to check if model learns than memorising
trainData = data[:split90Percent] # 90%
keepData = data[split90Percent:] # 10%

# chunks
blocksSize = 64 # length of each text window
batchSize = 16 # number of windows trained togther?

# make batches of windows




