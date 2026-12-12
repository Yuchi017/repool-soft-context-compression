"""12-09 (the SAME model reads vectors and is distilled from itself reading text). monoT5 used as the allocator with its own prompt
("Query: q Document: d Relevant:") and true / false read-out, but the document is NOT text: it is the stored coarse view of a passage (the
compressor's ratio-16 vectors, or --rr_feat r4 / tok), mapped by a linear layer into T5's embedding space. Initialised from the teacher's own
weights (--rr_init t5:<dir of the fine-tuned monoT5>), so teacher and student differ only in text vs. vectors. One sequence per passage
(cross-encoder). Trainable: LoRA on the T5 attention, the input projection, an output gain. Same call signature as MiniLMAllocator."""
import torch, torch.nn as nn

PRE, MID, SUF = "Query: ", " Document: ", " Relevant:"


class T5Allocator(nn.Module):
    no_ce = True; independent = True; tau_head = None; tau_logits = None

    def __init__(self, D, path, lora_r=32, proj="linear"):
        super().__init__()
        from transformers import T5ForConditionalGeneration, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        self.tok = AutoTokenizer.from_pretrained(path); base = T5ForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float32)
        self.t5 = get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, target_modules=["q", "k", "v", "o"]))
        d = base.config.d_model
        from minilm_alloc import make_proj
        self.u_inp = make_proj(D, d, proj)
        self.head = nn.Linear(1, 1, bias=False); nn.init.constant_(self.head.weight, 0.05)  # small gain = near-uniform allocation at the start
        enc = lambda t: torch.tensor(self.tok.encode(t, add_special_tokens=False))
        self.register_buffer("pre", enc(PRE), persistent=False); self.register_buffer("mid", enc(MID), persistent=False)
        self.register_buffer("suf", torch.cat([enc(SUF), torch.tensor([self.tok.eos_token_id])]), persistent=False)
        self.true, self.false = self.tok.encode("true", add_special_tokens=False)[0], self.tok.encode("false", add_special_tokens=False)[0]
        self.start = base.config.decoder_start_token_id

    def state_dict(self, *a, **k):  # only what is trained (the base stays in its directory)
        return {n: v for n, v in super().state_dict(*a, **k).items() if "lora_" in n or n.startswith(("u_inp.", "head."))}

    def load_state_dict(self, sd, strict=True):
        return super().load_state_dict(sd, strict=False)

    def forward(self, f, q, s=None, lens=None):
        """f [1, K, C, D] unit vectors (right-padded, lens [K] real ones); q LongTensor [1, Tq] = question ids (no special tokens) -> scores [1, K]."""
        B, K, C, _ = f.shape; assert B == 1; emb = self.t5.get_input_embeddings(); dev = f.device
        lens = torch.full((K,), C, device=dev) if lens is None else torch.as_tensor(lens, device=dev)
        head = torch.cat([emb(self.pre), emb(q[0]), emb(self.mid)], 0); tail = emb(self.suf); u = self.u_inp(f[0].float()).to(head.dtype)
        seqs = [torch.cat([head, u[k, : int(lens[k])], tail], 0) for k in range(K)]; L = max(x.shape[0] for x in seqs)
        E = torch.stack([torch.cat([x, x.new_zeros(L - x.shape[0], x.shape[1])], 0) for x in seqs])  # T5: right padding
        am = torch.tensor([[1] * x.shape[0] + [0] * (L - x.shape[0]) for x in seqs], device=dev)
        dec = torch.full((K, 1), self.start, device=dev, dtype=torch.long)
        lg = self.t5(inputs_embeds=E, attention_mask=am, decoder_input_ids=dec).logits[:, 0].float()
        return self.head((lg[:, self.true] - lg[:, self.false])[:, None]).squeeze(-1)[None]
