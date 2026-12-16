import torch
from src.data import formatMessage

def chat(model, tokenizer, deviceType):
    endId = tokenizer.token_to_id("[end]") # find the token id for [end] so then we can check when does bot finish

    history = "" # this will be our conversation so ai remembers messages (like context window)
    print(("-"*30))
    print("TRAINING FINISHED")
    print(("-"*30))

    while True:
        userInput = input("You: ")

        if userInput.lower() == "q": # q to break loop
            break

        history += formatMessage("user", userInput) + "[bartholomew]: " # add new message

        prompt = formatMessage("user", userInput) + "[bartholomew]: "# formatm essage as training data

        inputIds = tokenizer.encode(history).ids # turn prompt to token ids

        x = torch.tensor([inputIds],dtype=torch.long, device=deviceType) # wrap list in [...] (to make 2d grid 1 row and put on device)

        output = model.generate(x, newTokens=100, stopIds=(endId,), temperature=0.55)#ask model to generate 100 tokens and stop when it hits the end string

        botTokensHas = output[0][len(inputIds):] # slice off normal prompt so only keep bot tokens

        replyIds = botTokensHas.tolist() # convert to normal list
        replyText = tokenizer.decode(replyIds)

        history += replyText + "[end]\n" # save bot reply

        print("Bartholomew:", replyText)

