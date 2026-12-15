from torch import tensor, inference_mode
from transformers import PreTrainedTokenizerFast, GPT2LMHeadModel, GPT2Config
from safetensors.torch import save_file

# tok is now a gpt2 tokenizer
tok = PreTrainedTokenizerFast(tokenizer_file="../models/gpt2/tokenizer.json")
# print(tok)

config = GPT2Config.from_pretrained("../models/gpt2/config.json")
# print(config)

model = GPT2LMHeadModel.from_pretrained("../models/gpt2", config=config).eval()
# print(model)

prompts = ["How are you?", "What's up", "I am happy"]
token_ids = []
for prompt in prompts:
    token_ids.append(tensor([tok.encode(prompt)]))
# print(token_ids)
# for i in range(len(prompts)):
#     print(token_ids[i].shape)

out = {}
with inference_mode():
    for i in range(len(prompts)):
        outputs = model(token_ids[i], output_hidden_states=True)
        out[f"p{i}.ids"] = token_ids[i][0]
        out[f"p{i}.logits"] = outputs.logits[0]
        for j in range(len(outputs.hidden_states)):
            out[f"p{i}.hidden.{j}"] = outputs.hidden_states[j][0]

        output = model.generate(token_ids[i], max_new_tokens=20, do_sample=False)
        # print(tok.decode(output[0]))
        out[f"p{i}.greedy"] = output[0]

# for name, t in out.items():
#     print(name, tuple(t.shape))

save_file(out, "golden.safetensors")
    
    




