"""Key-sketch quality on real Q/K: recall of the true top-k blocks.

For one dense decode step per prompt, the real query of every layer is scored
against (a) r query-weighted RoPE-pair key channels and (b) a rank-r PCA
projection of the keys (plain and query-weighted), fit on the prompt keys. Reports
top-k block recall at k = 2% and 5% of blocks. Isolates sketch quality from
query prediction and from the decode feedback loop.

    python -m apf_bench.sketch_quality
"""
import math, random, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from apf_bench.workloads import WORKLOADS
from policies.apf_v2 import rope_pair_channels

CAP = {"mode": None, "kabs": {}, "qabs": {}, "dec": {}}
def attn(module, query, key, value, mask, dropout=0.0, scaling=None, **kw):
    l = module.layer_idx
    if CAP["mode"] == "prefill":
        CAP["kabs"][l] = key[0].float().abs().mean(1).numpy()
        g = module.num_key_value_groups
        CAP["qabs"][l] = query[0, :, -16:].float().abs().mean(1).view(key.shape[1], g, -1).mean(1).numpy()
    elif CAP["mode"] == "decode":
        CAP["dec"][l] = (query[0, :, 0].float(), key[0].float(), module.num_key_value_groups, module.scaling)
    return sdpa_attention_forward(module, query, key, value, mask, dropout=dropout, scaling=scaling, **kw)
AttentionInterface.register("diag", attn); AttentionMaskInterface.register("diag", sdpa_mask)
name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="diag").eval()

def blocks(x, nb, bs=16, red="sum"):          # x [Hq, N]
    pad = nb * bs - x.shape[1]
    fill = 0.0 if red == "sum" else -1e30
    x = torch.nn.functional.pad(x, (0, pad), value=fill).view(x.shape[0], nb, bs)
    return x.sum(-1) if red == "sum" else x.amax(-1)

res = {}
for wl in ["niah_single", "niah_multikey"]:
    for i in range(3):
        p = WORKLOADS[wl](tok, 4096, random.Random(f"1-{wl}-{i}"))
        ids = tok.apply_chat_template([{"role": "user", "content": p.text}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)["input_ids"]
        with torch.no_grad():
            CAP["mode"] = "prefill"; out = model(input_ids=ids, use_cache=True)
            nxt = out.logits[:, -1:].argmax(-1)
            CAP["mode"] = "decode"; model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)
        for l, (q, k, g, sc) in CAP["dec"].items():
            hkv, n, d = k.shape; nb = math.ceil(n / 16)
            kr = k.repeat_interleave(g, 0)
            true = blocks(torch.softmax(kr @ q.unsqueeze(-1) * sc, 1).squeeze(-1), nb)  # [Hq, nb]
            for budget in (0.02, 0.05):
                kk = max(1, math.ceil(budget * nb))
                tt = true.topk(kk, -1).indices
                def recall(score):
                    pp = score.topk(kk, -1).indices
                    return np.mean([len(set(tt[h].tolist()) & set(pp[h].tolist())) / kk for h in range(q.shape[0])])
                variants = {}
                kp = k[:, :-1]                                       # prompt keys (post-RoPE)
                for r in (8, 16, 32):
                    for pname in ("pca", "pca_q"):
                        U = []
                        for h in range(hkv):
                            M = kp[h].T @ kp[h] / kp.shape[1]          # [D, D]
                            if pname == "pca_q":                        # weight by query energy per channel
                                w = torch.from_numpy(CAP["qabs"][l][h]).float() + 1e-6
                                M = w[:, None] * M * w[None, :]
                            ev, vec = torch.linalg.eigh(M)
                            B = vec[:, -r:]
                            if pname == "pca_q":
                                B = torch.linalg.qr(B / w[:, None])[0]  # back to key space, orthonormal
                            U.append(B)
                        U = torch.stack(U).repeat_interleave(g, 0)      # [Hq, D, r]
                        ks = torch.einsum("hnd,hdr->hnr", kr, U)
                        qs = torch.einsum("hd,hdr->hr", q, U)
                        lg = torch.einsum("hnr,hr->hn", ks, qs) * sc
                        variants[f"r{r}_{pname}_mass"] = blocks(torch.softmax(lg, -1), nb)
                    for sel in ("pairs_qk",):
                        if sel == "absK":
                            ch = np.argsort(-CAP["kabs"][l], -1)[:, :r]
                        else:
                            ch = rope_pair_channels(CAP["kabs"][l] * CAP["qabs"][l], r)
                        ch = torch.from_numpy(np.ascontiguousarray(ch)).repeat_interleave(g, 0)   # [Hq, r]
                        ks = torch.gather(kr, 2, ch[:, None, :].expand(-1, n, -1))
                        qs = torch.gather(q, 1, ch)
                        lg = torch.einsum("hnr,hr->hn", ks, qs) * sc
                        variants[f"r{r}_{sel}_mass"] = blocks(torch.softmax(lg, -1), nb)
                for kname, v in variants.items():
                    res.setdefault((budget, kname), []).append(recall(v))
for (b, k), v in sorted(res.items()):
    print(f"budget {b:.0%}  {k:22s} top-k recall {np.mean(v):.3f}")
