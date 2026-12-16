import torch
from torch import nn

class transformerBlock(nn.Module):
    """
    this lets each token look at the tokens before it and figure out which ones
    are important to what its trying to predict. we use uh attention to gather info
    from previous tokens and use a feedforward nn to process the info further

    we also add the original values back after attention and feedforward so the model
    can build on what it already learned instead of replacing it
    """
    def __init__(self, embeddingSize, headCount):
        super().__init__()
        # do i use https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html
        self.norm1 = nn.LayerNorm(embeddingSize) # attention norm
        self.norm2 = nn.LayerNorm(embeddingSize) # feedforward norm

        # nn.MultiheadAttention(embeddingSize, headCount, dropout=0.1, batch_first=True)
        # nn.Sequential(), nn.Linear, nn.GELU, nn.Dropout
        # torch.nn documentation -> https://docs.pytorch.org/docs/2.15/nn.html
        # https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html make dropout 0.1 and yes batch first lol
        self.attention = nn.MultiheadAttention(embeddingSize, headCount, dropout=0.1, batch_first=True) 
        self.feed = nn.Sequential(
            nn.Linear(embeddingSize, embeddingSize * 4),
            nn.GELU(), # lets the model learn relations that arent just straight lines
            nn.Linear(embeddingSize * 4, embeddingSize),
            nn.Dropout(0.1) # randomly zero out some stuff during training so it doesnt rely on them toooo much
        ) 
        # so after tokens look at each other we give the model more room to process thats nn.sequential
        # what it learned, then bring the values back to the original size
    def forward(self, x, mask):
        # first you want normalized attention
        normalized = self.norm1(x) # we just needed to separate attention norm from feedforward norm
        # query = what a token is looking for, key = what each token can offer*
        # value = the information we actually take from the tokens we looked at
        # all of them come from the same window since we're looking at our own tokens
        attentionOutput, _ = self.attention(normalized, normalized, normalized, attn_mask=mask, need_weights=False)

        # add the new values to the old ones so we do not lose what the model already knew
        x = x + attentionOutput # instead of replacing our original values with the output from attention we add them together
        # x   = [0.2, 0.5, 0.8]
        # ato = [0.1, 0.3, 0.2] this shows what we do
        # x   = [0.3, 0.8, 1.0]
        # below normalizes the values again before passing them through a feedforward nn,
        # the feedforward network takes each tokens 128 values, expends them to 512, applies
        # GELU and brings them back down to 128
        x = x + self.feed(self.norm2(x)) 
        # so the forward function itself handles how the data passes through the transformer block

        return x 

class languageModel(nn.Module):
    """
    this takes a window of token ids and converts them into learnable values
    that represent.. each token and its position within the window

    we should also pass the values through alot of transformer blocks so the model
    can learn how the tokens relate to each other and use the information to figure out what 
    comes next in line

    also the final layer should give us a score for every possible token in our vocab
    during generation we turn those into probabilities, pick a token
    and add it to the window until the model finishes its response or reaches its limit on tokens
    """
    def __init__(self, vocabSize, blocksSize):
        super().__init__()
        self.blocksSize = blocksSize
        embeddingSize = 768 # give each token numbers the model can adjust instead of just its id
        headCount = 12 # look for diff types of relationships between each token at the same time
        layerCount = 12 # this is how many times we pass the tokens through attention and feedfoward

        
        self.tokenEmbeddingTable = nn.Embedding(vocabSize, embeddingSize)

        # tokens need to know where they are in the window since changing the order
        self.positions = nn.Embedding(blocksSize, embeddingSize) # would this be lookup table then

        blockList = []

        for index in range(layerCount): # create 3 transformer blocks one by one and add them to list
            block = transformerBlock(embeddingSize,headCount)
            blockList.append(block)

        self.blocks = nn.ModuleList(blockList) # wrap list so pytorch knows how to train
        self.finalNorm = nn.LayerNorm(embeddingSize) # clean up so number stay balanced
        self.head = nn.Linear(embeddingSize, vocabSize) # turns 128 numbers to 4096 word scores (logits)


    def forward(self, index): # (takes input tokens and makes a guess for what comes after each one)
        # index is a 2d grid of token ids (flash cards in how many tokens each)
        batchSize, len = index.shape

        tokenVectors = self.tokenEmbeddingTable(index) # look up meaning vector for each token
        numberPos = torch.arange(len,device=index.device) # make position numbers and look up each token position vector
        posVectors = self.positions(numberPos) 

        x = tokenVectors + posVectors # combine meaning + position so word order matters

        gridOnes = torch.ones(len,len,device=index.device) # make it so words cant look ahead for future words
        mask = torch.triu(gridOnes * float("-inf"),diagonal=1)

        for block in self.blocks: # go through all vectors all 3 transformer blocks by 1
            x = block(x,mask)

        x = self.finalNorm(x)
        logits = self.head(x)

        return logits
    
    @torch.no_grad()
    def generate(self, index, newTokens, stopIds=(), temperature=0.8,topK =40):
        self.eval() # put model into test mode

        for i in range(newTokens):
            cropped = index[:,-self.blocksSize:] # keep only last blocksize tokens so it doesnt overflow our position table
            allLogit = self(cropped) # run forward to get predictions for all tokens in cropped
            lastLogit = allLogit[:,-1,:]/temperature # grab only last tokens scores and adjust creativity and tempature

            topValues, _ = torch.topk(lastLogit, topK) # find topk highest scores and ignore token id
            minAllowedValues = topValues[:, -1:] # get best score
            lastLogit = torch.where(lastLogit < minAllowedValues, float("-inf"),lastLogit) # if score small than minallowedvalues then make it 0% chance or keep
            probs = torch.softmax(lastLogit,dim=1) # turns raw score into percentages

            nextToken = torch.multinomial(probs,num_samples=1) # spin weighted wheel and pick 1 token id based off percentages we got

            index = torch.cat((index,nextToken),dim=1) # glue new token id to end of index

            if nextToken.item() in stopIds:
                break

        self.train() # switch the model back to study mode
        return index 