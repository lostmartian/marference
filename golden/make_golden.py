from transformers import PreTrainedTokenizerFast 

tok = PreTrainedTokenizerFast(tokenizer_file="../models/gpt2/tokenizer.json")

print(tok)