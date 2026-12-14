from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainsers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as BLDecoder

def trainTokenizer(textChunks):
    tokenizer = Tokenizer(BPE())

    # break text into bytes
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = BLDecoder()

    # instead of giving each char an id, BPE combines chars that
    # appear together the most, so common stuff, certain letters
    # put together can represent a word or part of a word, so common letters mixed together
    trainer = BpeTrainer(vocab_size=4096, min_frequency=2, special_tokens=["[user]", "[bartholomew]", "[end]"], initial_alphabet=ByteLevel.alphabet())

    tokenizer.train_from_iterator(textChunks, trainer=trainer) # i need to read more about ts

    return tokenizer