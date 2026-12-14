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
    pass

if __name__ == "__main__":
    main()