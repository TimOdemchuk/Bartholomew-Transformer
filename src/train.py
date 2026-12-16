import torch
from torch import nn
from src.data import getBatch 

@torch.no_grad() # just a memory comment <- python decorator
def getLoss(model, keepData, criterion, blocksSize, batchSize, deviceType): 
    model.eval() # okay turning off the dropout since we're checking the model not training

    totalLoss = 0
    for i in range(10): # flatten
        x, y = getBatch(keepData, blocksSize, batchSize, deviceType)
        logit = model(x)  # i need to overclock my brain with smarties
        # criterion is loss function to calculate how wrong our model 
        # predictions are compared to expected output ye hold on getting a mentos
        loss = criterion(logit.reshape(-1, logit.size(-1)), y.reshape(-1))
       
        totalLoss += loss.item()

    # okay turn the dropout back on for the training loop
    model.train()
    return totalLoss / 10

def trainModel(model, optimizer, trainData, keepData, blocksSize, batchSize, deviceType, maxSteps, startStep = 0):

    criterion = nn.CrossEntropyLoss()
    model.train()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=maxSteps)

    print(("-"*30))
    print("TRAINING STARTING")
    print(("-"*30))

    bestValLoss = float("inf")

    for step in range(startStep, maxSteps):
        x, y = getBatch(trainData,blocksSize,batchSize, deviceType) # get one batch of chunks and next token answers

        # get loss

        # logit.size(-1) gets the size of the last dimension 
        # logit reshape flattens 3d to 2d list 
        # y.reshape flattens 2d to 1d list of answer

        # flatLogit and flatY
        # CrossEntropyLoss expects 2d scores like you know already,
        with torch.amp.autocast(deviceType, dtype=torch.bfloat16): # use smaller numbers
            logit = model(x)
            flatLogit = logit.reshape(batchSize * blocksSize, logit.size(-1))
            flatY = y.reshape(batchSize * blocksSize)
            loss = criterion(flatLogit, flatY)
        
        optimizer.zero_grad() # wipe old 
        loss.backward() # check gradients showing where to nudge to make lower loss
        # prevents large gradients like really large gradient from making a huge change to 

        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) 
        optimizer.step() #update weights using gradients
        scheduler.step()

        if step % 50 == 0 or step == startStep + maxSteps - 1: 
            valLoss = getLoss(model, keepData, criterion, blocksSize, batchSize, deviceType)
            print(f"Step {step + 1} | Loss: {round(loss.item(), 4)} | Val Loss: {round(valLoss, 4)}")

            if valLoss < bestValLoss: # only save when it is smarter than before
                bestValLoss = valLoss
                torch.save(model.state_dict(), "data_cache/model.pt")

    return startStep + maxSteps