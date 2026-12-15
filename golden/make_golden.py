from transformers import PreTrainedTokenizerFast, GPT2LMHeadModel, GPT2Config

# tok is now a gpt2 tokenizer
tok = PreTrainedTokenizerFast(tokenizer_file="../models/gpt2/tokenizer.json")
# print(tok)

config = GPT2Config.from_pretrained("../models/gpt2/config.json")
# print(config)

model = GPT2LMHeadModel.from_pretrained("../models/gpt2", config=config)
# print(model)




