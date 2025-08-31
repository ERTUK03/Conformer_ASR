import os, re
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.trainers import WordPieceTrainer
from tokenizers.pre_tokenizers import Whitespace

def get_files(paths):
    audio_files = []
    text_files = []
    for path in paths:  
        for (root,dirs,files) in os.walk(path,topdown=True):
            if len(files)==0:
                continue

            for file in files:
                if file.endswith(".flac"):
                    audio_files.append(f"{root}/{file}")
                else:
                    text_files.append(f"{root}/{file}")

    return audio_files, text_files

def get_tokenizer(text_files, path, save, pretrained, vocab_size, special_tokens):
    if pretrained:
        tokenizer = Tokenizer.from_file(path)
    else:
        tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
        trainer = WordPieceTrainer(special_tokens = special_tokens, vocab_size=vocab_size)
        tokenizer.pre_tokenizer = Whitespace()

        texts = []

        for text_file in text_files:
            with open(text_file, 'r') as file:
                for line in file:
                    texts.append(''.join(re.findall('[0-9]+ (.+)',line)))

        tokenizer.train_from_iterator(texts, trainer)

        if save:
            tokenizer.save(path)

    return tokenizer
