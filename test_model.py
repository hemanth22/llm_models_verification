"""Ask a local chat model a few questions and check the answers."""
import sys
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'ibm-granite/granite-4.0-350m'
# (prompt, text the answer must contain). Replace these with your own tasks.
TESTS = [
    ('What is the capital of France?', 'paris'),
    ('What is 7 + 5? Answer with the number only.', '12'),
    ('Is this review positive or negative? "Terrible, it broke in a day." '
     'Answer with one word.', 'negative'),
    ('Extract the email address: "Contact Sam at sam@example.com today."',
     'sam@example.com'),
    ('Translate to Spanish: Good morning', 'buenos'),
]

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype='auto').eval()
passed = 0
for prompt, expected in TESTS:
    ids = tok.apply_chat_template([{'role': 'user', 'content': prompt}],
                                  add_generation_prompt=True,
                                  return_dict=True, return_tensors='pt')
    start = time.time()
    with torch.inference_mode():
        out = model.generate(**ids, max_new_tokens=80, do_sample=False)
    new = out[0][ids['input_ids'].shape[1]:]
    answer = tok.decode(new, skip_special_tokens=True).strip()
    ok = expected in answer.lower()
    passed += ok
    print(f"[{'PASS' if ok else 'FAIL'}] {prompt}\n    -> {answer}\n"
          f'    {len(new)/(time.time()-start):.1f} tokens/s')
print(f'{passed}/{len(TESTS)} passed')
sys.exit(passed != len(TESTS))
