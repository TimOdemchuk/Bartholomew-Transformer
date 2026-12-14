# torch.tensor(<token ids>, dtype=torch.long <type>, device = "cuda" <string>

import os
import torch
from torch import nn
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


deviceType = "cuda" if torch.cuda.is_available() else "cpu" # see if to use gpu or cpu

print("Using device:",deviceType)


# load_dataset -> return IterableDataset
dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", cache_dir="./data_cache") #chat, datasplit, cache
selectedData =  dataset.select(range(10000)) # range because dataset is too huge # ["messages": ['content': "text", 'role': 'user/assistant']]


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

# TRAINING
split90Percent = int(0.9 * len(data)) # hold 10% to check if model learns than memorising
trainData = data[:split90Percent] # 90%
keepData = data[split90Percent:] # 10%

# chunks
blocksSize = 64 # length of each text window
batchSize = 16 # number of windows trained togther?

# make batches of windows

def getBatch(splitData):
    maxStat = max(1, len(splitData)-blocksSize) # get random position
    start = torch.randint(0, maxStat, (batchSize,))  #creates 1D array like tensor of batch size and random whole numbers

    rowsX = [] # input window (what model reads)
    rowsY = [] # target window (shifted by right 1 character)

    # make (input, target) pair for each random starting index
    for startIndex in start:
        start = startIndex.item() # convert a single tensor to normal int (tensor(42) -> 42)
        end = start + blocksSize # stop index for slice

        # input slice
        chunkX = splitData[start:end] # slice chunk

        # target slice
        chunkY = splitData[start+1:end+1] #shifted right by 1 token so each position predicts the next token

        # put chunks into their rows
        rowsX.append(chunkX)
        rowsY.append(chunkY)

    # turn each list of batchsize 1d tensors into single 2d tensor 
    # .to() makes them in the device type (gpu,cpu)
    x = torch.stack(rowsX, dim=0).to(deviceType)
    y = torch.stack(rowsY, dim=0).to(deviceType)

    return x, y
        
x,y = getBatch(trainData)

print(x,y)

class bigramModel(nn.Module):
    def __init__(self, vocabSize): # nn.Embedding(vocabSize, vocabSize) - embedding look up of vocab size (145 rows and 145 columns filled with random numbers)
        super().__init__() # run itself

        self.tokenEmbeddingTable = nn.Embedding(vocabSize,vocabSize)
    def forward(self, index): # get next character score
        return self.tokenEmbeddingTable(index)

    def generate(self, index, newTokens):
        for i in range(newTokens):
            logit = self(index[:,-blocksSize:]) # keep most of last blockssize token
            lastLogit = logit[:,-1,:] # take score of only very last character
            prob = torch.softmax(lastLogit, dim=1) # turn score into probability 0-1
            nextToken = torch.multinomial(prob,num_samples=1) #randomly pick 1 next token id weighted by prob
            index = torch.cat((index,nextToken),dim=1) #glue new token id to right end of index
        return index


model = bigramModel(vocabSize).to(deviceType) # send off to device

# loss function and optimizer
criterion = nn.CrossEntropyLoss() # loss (how wrong predicted scores are vs true next ids)
optimizer = torch.optim.AdamW(model.parameters(),lr=1e-2) # updates table weights using gradients

print(criterion,optimizer)

#TRAINING LOOP
maxSteps = 1000

for step in range(maxSteps):
    x, y = getBatch(trainData) # get the data

    # forward pass and predict next character scores
    logit = model(x) # predict next character score

    # .view( reshapes a TENSOR into new dimension without changing or copying the numbers)
    # CrossEntropyLoss expects 2d score and 1d targets so we flatten 
    flatLogit = logit.view(batchSize * blocksSize, vocabSize)
    flatY = y.view(batchSize * blocksSize) 

    loss = criterion(flatLogit, flatY) # compute single error number for batch

    optimizer.zero_grad() # wipe old gradient notes from old step
    loss.backward() # trace back from loss to see how each weight should change
    optimizer.step() # update the real numbers in self.tokenEmbeddingTable with gradient

    if step % 100 == 0: # quick loss chekc at every 100 times
        print("step:",step,"loss:",loss.item())

# CHAT
model.eval() # make model into evalution mode

while True:
    messageUser = input("\nyou:")
    if messageUser.strip().lower() == "q":
        break

    prompt = "[user]: "+ messageUser+ "\n[ai]: "
    promptId = []

    for character in prompt:
        if character in characterToId:
            promptId.append(characterToId[character])

    promptTensor = torch.tensor([promptId],dtype=torch.long,device=deviceType) # put id into 2d tensor (1 row) into device

    with torch.no_grad(): # make new token ids without tracking training gradients
        generatedTensor = model.generate(promptTensor, newTokens=120)

    # grab the onlyy first row and turn it into normal array
    outId = generatedTensor[0].tolist()

    reply = ""
    for index in range(len(promptId),len(outId)):
        tokenId = outId[index]
        reply = reply + idToCharacter[tokenId]
    reply = reply.split("\n---")[0]
    print("ai:",reply.strip())
