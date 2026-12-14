import torch
from torch import nn

class transformerBlock(nn.Module):
    """
    this lets each token look at the tokens before it and figure out which ones
    are important to what its trying to predict. we use uh attention to gather info <-- ohhh boyyyy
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
        self.attention = nn.MultiheadAttention(embeddingSize, headCount, dropout=0.1, batch_first=True) # why is true and false first letter cap True False fuckass python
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
        x = x + self.feed(self.norm2(x)) # i dont get it yes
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
        super().__init__() # time for this harder lol
        self.blocksSize = blocksSize
        embeddingSize = 128 # give each token 128 numbers the model can adjust instead of just its id
        headCount = 4 # look for 4 diff types of relationships between each token at the same time
        layerCount = 3 # this is how many times we pass the tokens through attention and feedfoward

        
        self.tokenEmbeddingTable = nn.Embedding(vocabSize, embeddingSize)

        # tokens need to know where they are in the window since changing the order
        self.positions = nn.Embedding(blocksSize, embeddingSize) # would this be lookup table then

    def forward(self, index):
        pass

    @torch.no_grad()
    def generate(self, index, newTokens, stopIds=(), temperature=0.8):
        pass