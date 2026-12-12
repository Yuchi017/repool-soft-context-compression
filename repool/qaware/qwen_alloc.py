"""12-04 (is the 22M allocator too small? train the Qwen reranker architecture as the allocator). Qwen3-Reranker-0.6B used with its own
prompt and yes / no read-out, but the document is NOT text: it is the stored coarse view of a passage (ratio-16 vectors of the compressor),
mapped by a linear layer into the reranker's embedding space. One sequence per passage (cross-encoder, passages do not see each other).
Trainable: LoRA on the reranker, the input projection, an output gain. Same call signature as MiniLMAllocator."""
import torch, torch.nn as nn

NAME = "Qwen/Qwen3-Reranker-0.6B"
PRE = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "
       "\"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: ")
MID = "\n<Document>: "
SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class QwenAllocator(nn.Module):
    no_ce = True; independent = True; tau_head = None; tau_logits = None

    def __init__(self, D, lora_r=16):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        tok = AutoTokenizer.from_pretrained(NAME); base = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32)
        self.bert = get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        d = base.config.hidden_size; self.u_inp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.head = nn.Linear(1, 1, bias=False); nn.init.constant_(self.head.weight, 0.05)  # output gain on (yes - no); small = near-uniform allocation at the start
        enc = lambda t: torch.tensor(tok.encode(t, add_special_tokens=False))
        self.register_buffer("pre", enc(PRE), persistent=False); self.register_buffer("mid", enc(MID), persistent=False); self.register_buffer("suf", enc(SUF), persistent=False)
        self.yes, self.no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")

    def state_dict(self, *a, **k):  # only what is trained (the 0.6B base stays on the hub)
        return {n: v for n, v in super().state_dict(*a, **k).items() if "lora_" in n or n.startswith(("u_inp.", "head."))}

    def load_state_dict(self, sd, strict=True):
        return super().load_state_dict(sd, strict=False)

    def forward(self, f, q, s=None, lens=None):
        """f [1, K, C, D] unit vectors (right-padded, lens [K] real ones); q LongTensor [1, Tq] = question ids of the Qwen tokenizer -> scores [1, K]."""
        B, K, C, _ = f.shape; assert B == 1; emb = self.bert.get_input_embeddings(); dev = f.device
        lens = torch.full((K,), C, device=dev) if lens is None else torch.as_tensor(lens, device=dev)
        head = torch.cat([emb(self.pre), emb(q[0]), emb(self.mid)], 0); tail = emb(self.suf); u = self.u_inp(f[0].float()).to(head.dtype)
        seqs = [torch.cat([head, u[k, : int(lens[k])], tail], 0) for k in range(K)]; L = max(x.shape[0] for x in seqs)
        E = torch.stack([torch.cat([x.new_zeros(L - x.shape[0], x.shape[1]), x], 0) for x in seqs])
        am = torch.tensor([[0] * (L - x.shape[0]) + [1] * x.shape[0] for x in seqs], device=dev)
        core = self.bert.get_base_model()  # LoRA layers are injected in place; the LM head is applied to the last position and the two answer tokens only
        h = core.model(inputs_embeds=E, attention_mask=am).last_hidden_state[:, -1]; W = core.lm_head.weight
        d = (h.float() @ (W[self.yes] - W[self.no]).float())
        return self.head(d[:, None]).squeeze(-1)[None]
