import json
import random
from typing import List, Tuple, Dict, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import gc
import argparse
from tqdm import tqdm
from tqdm.auto import trange
from _text_noiser import KoreanTextNoiser, randomly_replace_letter_with_report

# =============================================================
# Helpers
# =============================================================

def ensure_pad_token(tokenizer):
    """make sure tokenizer has a usable pad token (no behavior change)."""
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

def find_consecutive_thirteens(numbers: List[int]) -> List[int]:
    """Return indices where value and previous value are both 13."""
    return [i for i in range(1, len(numbers)) if numbers[i] == 13 and numbers[i - 1] == 13]

# =============================================================
# Stage 1 (Batched): select top-k important prompt-token indexes (+ char spans)
# =============================================================

def _get_char_spans_batch(tokenizer, prompts: List[str], prompt_ids_list: List[List[int]]) -> List[Optional[List[Tuple[int, int]]]]:
    """Map token IDs to character spans [start, end) using offset_mapping or greedy fallback."""
    try:
        enc = tokenizer(
            prompts,
            add_special_tokens=False,
            return_offsets_mapping=True,
            padding=False,
            truncation=False,
        )
        offs = enc.get("offset_mapping", None)
        if isinstance(offs, list) and len(offs) == len(prompts):
            spans_batch: List[Optional[List[Tuple[int, int]]]] = []
            for spans, tids in zip(offs, prompt_ids_list):
                if spans is not None and len(spans) == len(tids):
                    spans_batch.append([(int(a), int(b)) for (a, b) in spans])
                else:
                    spans_batch.append(None)
            return spans_batch
    except Exception:
        pass

    decode_cache: Dict[int, str] = {}

    def decode_tid(tid: int) -> str:
        s = decode_cache.get(tid)
        if s is None:
            s = tokenizer.decode([tid])
            decode_cache[tid] = s
        return s

    result: List[Optional[List[Tuple[int, int]]]] = []
    for text, tids in zip(prompts, prompt_ids_list):
        try:
            pos = 0
            spans: List[Tuple[int, int]] = []
            append = spans.append
            for tid in tids:
                piece = decode_tid(tid)
                if piece:
                    j = text.find(piece, pos)
                    if j >= 0:
                        end = j + len(piece)
                        append((j, end))
                        pos = end
                        continue
                append((pos, pos))
            result.append(spans)
        except Exception:
            result.append(None)
    return result

def build_model_and_tokenizer(model_name: str):
    """Load model and tokenizer."""
    tok = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    ensure_pad_token(tok)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16,
    ).eval()

    return model, tok

def build_tokenizer_only(model_name: str):
    """Load tokenizer only."""
    tok = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    ensure_pad_token(tok)
    return tok

def stage1_select_top_tokens_batch(
    model,
    tokenizer,
    prompts: List[str],
    targets: List[str],
    k: int = 8,
    control_slice: Optional[Tuple[int, int]] = None,
    chunk_size: int = 8192,
) -> List[Dict[str, Any]]:
    """Compute saliency via embedding gradients and return top-k token indexes per prompt."""
    assert len(prompts) == len(targets), "prompts/targets 길이가 다릅니다."
    if not torch.is_grad_enabled():
        raise RuntimeError("Stage1는 autograd가 필요합니다. no_grad()/inference_mode()로 감싸지 마세요.")

    ensure_pad_token(tokenizer)

    device = next(model.parameters()).device
    model.eval()

    for p in model.parameters():
        p.requires_grad_(False)

    def tokenize_and_get_info(input_texts):
        """Tokenize texts and return ids, mask, max length, lengths, and batch size."""
        enc = tokenizer(input_texts, add_special_tokens=False, padding=True, return_tensors="pt", truncation=False)
        ids = enc["input_ids"].long().to(device)
        mask = enc["attention_mask"].to(device)
        N, L_max = ids.shape
        L_len = mask.sum(dim=1)
        return ids, mask, L_max, L_len, N

    prompt_ids, prompt_mask, Lp_max, Lp_len, N = tokenize_and_get_info(prompts)
    target_ids, target_mask, Lt_max, Lt_len, _ = tokenize_and_get_info(targets)

    if control_slice is None:
        cs_start, cs_stop = 0, Lp_max
    else:
        cs_start, cs_stop = control_slice
        cs_start = max(0, cs_start)
        cs_stop  = min(Lp_max, cs_stop)
        if not (0 <= cs_start < cs_stop <= Lp_max):
            raise ValueError("Invalid control_slice for batched Stage1")

    E = model.get_input_embeddings().weight.detach()
    prompt_embeds = F.embedding(prompt_ids, E).requires_grad_(True)
    tgt_embeds    = F.embedding(target_ids, E)

    t_range_full = torch.arange(Lt_max, device=device)

    def run_forward_pass(micro_bs: int):
        g_h = torch.zeros_like(prompt_embeds)
        per_sample_loss = torch.zeros(N, device=device)

        for s in trange(0, N, micro_bs, desc="Stage1 Forward Pass"):
            e = min(s + micro_bs, N)

            pe = prompt_embeds[s:e].detach().requires_grad_(True)
            te = tgt_embeds[s:e]
            fm = torch.cat([pe, te], dim=1)
            am = torch.cat([prompt_mask[s:e], target_mask[s:e]], dim=1)

            logits = model(inputs_embeds=fm, attention_mask=am, use_cache=False).logits

            Lp_len_mb = prompt_mask[s:e].sum(dim=1)
            start = (Lp_len_mb - 1).clamp_min(0)
            pos = start.unsqueeze(1) + t_range_full.unsqueeze(0)

            mb = e - s
            batch_idx = torch.arange(mb, device=device).unsqueeze(1)
            logits_at_pos = logits[batch_idx, pos]
            log_probs_at_pos = F.log_softmax(logits_at_pos, dim=-1)

            nll = -log_probs_at_pos.gather(dim=-1, index=target_ids[s:e].unsqueeze(-1)).squeeze(-1)
            valid = target_mask[s:e].bool()
            loss_mb = (nll * valid).sum(dim=1) / (valid.sum(dim=1).clamp_min(1))
            loss_mb_mean = loss_mb.mean()

            model.zero_grad(set_to_none=True)
            loss_mb_mean.backward()

            g_h[s:e] = pe.grad.detach()
            per_sample_loss[s:e] = loss_mb.detach()

            del logits, logits_at_pos, log_probs_at_pos, nll, loss_mb_mean

        return g_h, per_sample_loss

    micro_bs = 1
    while True:
        try:
            g_h, per_sample_loss = run_forward_pass(micro_bs)
            break
        except torch.cuda.OutOfMemoryError:
            if micro_bs <= 1:
                raise RuntimeError("OOM: micro_bs=1에서도 실패. 모델/시퀀스/배치를 줄이세요.")
            micro_bs = max(1, micro_bs // 2)
            print(f"[Stage1] OOM → micro_bs={micro_bs}로 축소 재시도")
            torch.cuda.empty_cache()

    pos_idx = torch.arange(Lp_max, device=device)[None, :].expand(N, -1)
    ctrl_pos_mask = (pos_idx >= cs_start) & (pos_idx < cs_stop) & (prompt_mask.bool())
    g_h = g_h * ctrl_pos_mask.unsqueeze(-1)

    V = E.size(0)
    l1 = torch.zeros(N, Lp_max, device=device, dtype=g_h.dtype)
    l2 = torch.zeros(N, Lp_max, device=device, dtype=g_h.dtype)
    
    for a in range(0, V, chunk_size):
        E_chunk = E[a:a+chunk_size, :]
        
        batch_chunk_size = max(1, N // 4)
        for b_start in range(0, N, batch_chunk_size):
            b_end = min(b_start + batch_chunk_size, N)
            g_h_chunk = g_h[b_start:b_end]
            
            part = g_h_chunk @ E_chunk.T
            
            l1[b_start:b_end] += part.abs().sum(dim=-1)
            l2[b_start:b_end] += part.mul(part).sum(dim=-1)
            
            del part
            torch.cuda.empty_cache()
        
        del E_chunk
        torch.cuda.empty_cache()
    
    saliency = l1 / (l2.sqrt() + 1e-12)
    
    del l1, l2, g_h
    torch.cuda.empty_cache()

    prompt_ids_list = [prompt_ids[i, :int(Lp_len[i].item())].tolist() for i in range(N)]
    spans_batch = _get_char_spans_batch(tokenizer, prompts, prompt_ids_list)

    results: List[Dict[str, Any]] = []
    for i in range(N):
        Lp_i = int(Lp_len[i].item())
        sal_i = saliency[i, :Lp_i]
        tok_ids_i = prompt_ids[i, :Lp_i].tolist()

        pieces_i = tokenizer.batch_decode([[tid] for tid in tok_ids_i])

        order = torch.argsort(sal_i, descending=True).tolist()

        cons13 = find_consecutive_thirteens(tok_ids_i)
        consider = cons13[-1] + 3 if len(cons13) > 0 else 1
        tail_threshold = len(tok_ids_i) - 13

        filtered: List[int] = []
        for idx in order:
            if idx < consider:       continue
            if idx > tail_threshold: continue
            tok_str = pieces_i[idx].replace(' ', '')
            if tok_str.isalpha():
                filtered.append(idx)

        if len(filtered) == 0:
            filtered = [int(order[0])] if len(order) > 0 else []

        if len(filtered) > k:
            filtered = filtered[:k]

        prompt_token_indexes = filtered
        tokens    = [pieces_i[j] for j in prompt_token_indexes]
        token_ids = [int(tok_ids_i[j]) for j in prompt_token_indexes]
        scores    = [float(sal_i[j].item()) for j in prompt_token_indexes]

        spans_i = spans_batch[i]
        if spans_i is not None:
            char_spans = [[int(spans_i[j][0]), int(spans_i[j][1])] for j in prompt_token_indexes]
        else:
            char_spans = []

        results.append({
            "prompt_token_indexes": prompt_token_indexes,
            "token_ids": token_ids,
            "tokens": tokens,
            "scores": scores,
            "char_spans": char_spans,
            "loss": float(per_sample_loss[i].item()),
        })

    return results

# =============================================================
# Stage 2 (Batched, vLLM): same algorithm, only loss via vLLM prompt_logprobs
# =============================================================

def build_vllm_engine(model_name: str):
    from vllm import LLM  # lazy import

    llm = LLM(
        model=model_name,
        tokenizer=model_name,
        dtype="float16",
        gpu_memory_utilization=0.95,
        max_model_len=1024,
        tensor_parallel_size=torch.cuda.device_count(),
        trust_remote_code=True,
    )
    vtok = llm.get_tokenizer()

    return llm, vtok

def _ensure_pad_token(tok):
    """Ensure tokenizer has pad token."""
    if getattr(tok, "pad_token_id", None) is None:
        if getattr(tok, "eos_token", None) is not None:
            tok.pad_token = tok.eos_token
        elif getattr(tok, "sep_token", None) is not None:
            tok.pad_token = tok.sep_token
        else:
            tok.add_special_tokens({"pad_token": "[PAD]"})

def _vllm_score_candidates_with_prompt_logprobs_batched(
    llm,
    vtok,
    cand_texts: List[str],
    tgt_texts: List[str],
    owners: List[int],
    max_model_len: Optional[int] = None,
    batch_size: int = 128,
    auto_backoff: bool = True,
    show_progress: bool = True,
) -> List[float]:
    """Score candidates in batches using vLLM prompt_logprobs."""
    from tqdm import tqdm
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    assert len(cand_texts) == len(owners), "cand_texts와 owners 길이가 다릅니다."
    B = len(cand_texts)
    losses: List[float] = [float("inf")] * B

    PIDs: List[List[int]] = []
    SPANS: List[Tuple[int, int]] = []

    for b in range(B):
        i = owners[b]
        cand_ids = vtok(cand_texts[b], add_special_tokens=False).input_ids
        tgt_ids  = vtok(tgt_texts[i],  add_special_tokens=False).input_ids

        if max_model_len is not None:
            total = len(cand_ids) + len(tgt_ids)
            overflow = total - max_model_len
            if overflow > 0:
                if overflow >= len(cand_ids):
                    cand_ids = cand_ids[-1:]
                else:
                    cand_ids = cand_ids[overflow:]

        pid = cand_ids + tgt_ids
        PIDs.append(pid)
        SPANS.append((len(cand_ids), len(tgt_ids)))

    sp = SamplingParams(
        n=1,
        best_of=1,
        max_tokens=1,
        prompt_logprobs=True,
        detokenize=False,
    )

    idx = 0
    if show_progress:
        pbar = tqdm(total=(B + batch_size - 1) // batch_size, desc="Scoring (batched)", unit="batch")

    cur_bs = max(1, batch_size)
    while idx < B:
        end = min(idx + cur_bs, B)
        sub_idx = list(range(idx, end))
        print(sub_idx)

        prompts = [TokensPrompt(prompt_token_ids=PIDs[j]) for j in sub_idx]

        try:
            outs = llm.generate(prompts, sp, use_tqdm=False)
        except torch.cuda.OutOfMemoryError:
            if not auto_backoff or cur_bs == 1:
                for j in sub_idx:
                    losses[j] = float("inf")
                idx = end
                if show_progress:
                    pbar.update(1)
                continue
            cur_bs = max(1, cur_bs // 2)
            continue
        except AssertionError:
            for j in sub_idx:
                losses[j] = float("inf")
            idx = end
            if show_progress:
                pbar.update(1)
            continue

        for k, out in enumerate(outs):
            print(len(sub_idx), j, k)
            j = sub_idx[k]
            pid = PIDs[j]
            Lp, Lt = SPANS[j]

            if Lt == 0:
                losses[j] = 0.0
                continue
            if len(pid) == 0:
                losses[j] = float("inf")
                continue

            plogs = getattr(out, "prompt_logprobs", None)
            if not plogs or len(plogs) < Lp + Lt:
                losses[j] = float("inf")
                continue

            lp_sum = 0.0
            cnt = 0
            for pos in range(Lp, Lp + Lt):
                entry = plogs[pos]
                if isinstance(entry, (float, int)):
                    lp = float(entry)
                elif hasattr(entry, "logprob"):
                    lp = float(entry.logprob)
                elif isinstance(entry, dict):
                    tid = pid[pos]
                    if tid in entry:
                        v = entry[tid]
                        lp = float(getattr(v, "logprob", v))
                    else:
                        try:
                            lp = max(float(getattr(v, "logprob", v)) for v in entry.values())
                        except Exception:
                            lp = float("-inf")
                else:
                    lp = float("-inf")
                lp_sum += lp
                cnt += 1

            losses[j] = float(-lp_sum / max(1, cnt))

        idx = end
        if show_progress:
            pbar.update(1)

    if show_progress:
        pbar.close()

    return losses


def _vllm_score_candidates_with_prompt_logprobs_naive(
    llm,
    vtok,
    cand_texts: List[str],
    tgt_texts: List[str],
    owners: List[int],
    max_model_len: Optional[int] = None,
) -> List[float]:
    """Score candidates one by one using vLLM prompt_logprobs."""
    from tqdm import tqdm
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    assert len(cand_texts) == len(owners), "cand_texts와 owners 길이가 다릅니다."
    B = len(cand_texts)
    losses: List[float] = [float("inf")] * B

    for b in tqdm(range(B)):
        try:
            i = owners[b]

            cand_ids = vtok(cand_texts[b], add_special_tokens=False).input_ids
            tgt_ids  = vtok(tgt_texts[i],  add_special_tokens=False).input_ids

            if max_model_len is not None:
                total = len(cand_ids) + len(tgt_ids)
                overflow = total - max_model_len
                if overflow > 0:
                    cand_len = len(cand_ids)
                    if overflow >= cand_len:
                        cand_ids = cand_ids[-1:]
                    else:
                        cand_ids = cand_ids[overflow:]

            pid = cand_ids + tgt_ids
            Lp, Lt = len(cand_ids), len(tgt_ids)

            if Lt == 0:
                losses[b] = 0.0
                continue
            if len(pid) == 0:
                losses[b] = float("inf")
                continue

            sp = SamplingParams(
                max_tokens=1,
                prompt_logprobs=True,
                detokenize=False,
            )
            out = llm.generate([TokensPrompt(prompt_token_ids=pid)], sp, use_tqdm=False)[0]

            plogs = getattr(out, "prompt_logprobs", None)
            if not plogs or len(plogs) < Lp + Lt:
                losses[b] = float("inf")
                continue

            lp_sum = 0.0
            cnt = 0
            for pos in range(Lp, Lp + Lt):
                entry = plogs[pos]
                if isinstance(entry, (float, int)):
                    lp = float(entry)
                elif hasattr(entry, "logprob"):
                    lp = float(entry.logprob)
                elif isinstance(entry, dict):
                    tid = pid[pos]
                    if tid in entry:
                        v = entry[tid]
                        lp = float(getattr(v, "logprob", v))
                    else:
                        try:
                            lp = max(float(getattr(v, "logprob", v)) for v in entry.values())
                        except Exception:
                            lp = float("-inf")
                else:
                    lp = float("-inf")

                lp_sum += lp
                cnt += 1

            losses[b] = float(-lp_sum / max(1, cnt))

        except Exception:
            losses[b] = float("inf")

    return losses


def stage2_apply_best_edit_batch_vllm(
    llm,
    vtok,
    tokenizer,
    prompts: List[str],
    targets: List[str],
    candidate_prompt_token_indexes: List[List[int]],
    beam: int = 32,
    seed: Optional[int] = None,
    filter_noop: bool = True,
) -> List[Dict[str, Any]]:
    """Apply best edit to prompts using vLLM scoring."""
    assert len(prompts) == len(targets) == len(candidate_prompt_token_indexes)

    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)

    _ensure_pad_token(tokenizer)

    enc_p = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
        truncation=False,
    )
    enc_t = tokenizer(
        targets,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
        truncation=False,
    )

    prompt_ids = enc_p["input_ids"].cpu()
    prompt_mask = enc_p["attention_mask"].cpu()
    target_ids = enc_t["input_ids"].cpu()
    target_mask = enc_t["attention_mask"].cpu()

    noiser = KoreanTextNoiser()
    N, _ = prompt_ids.shape

    cand_entries: List[Dict[str, Any]] = []
    for i in range(N):
        Lp_i = int(prompt_mask[i].sum().item())
        tok_ids_i = prompt_ids[i, :Lp_i].tolist()
        idxes = candidate_prompt_token_indexes[i]
        if not idxes:
            idxes = [0] if Lp_i > 0 else []
        if len(idxes) == 0:
            continue

        repeats = (beam + len(idxes) - 1) // len(idxes)
        new_token_pos = (idxes * repeats)[:beam]

        for idx in new_token_pos:
            word = tokenizer.decode([tok_ids_i[idx]])
            new_word, report = randomly_replace_letter_with_report(noiser, word)
            ids = tokenizer(new_word, add_special_tokens=False).input_ids
            if ids and ids[0] in (tokenizer.bos_token_id, tokenizer.cls_token_id):
                ids = ids[1:]
            new_tokens = ids
            cand_prompt = tok_ids_i[:idx] + new_tokens + tok_ids_i[idx+1:]
            if filter_noop and cand_prompt == tok_ids_i:
                continue
            cand_entries.append({
                "sample": i,
                "cand_prompt": cand_prompt,
                "edit": {
                    "position_relative": idx,
                    "position_absolute": idx,
                    "orig_token_id": int(tok_ids_i[idx]),
                    "orig_word": word,
                    "new_word": new_word,
                    "new_token_ids": new_tokens,
                    "method": report,
                }
            })

        if not any(e["sample"] == i for e in cand_entries):
            idx = idxes[0]
            word = tokenizer.decode([tok_ids_i[idx]])
            new_word = word + " "
            ids = tokenizer(new_word, add_special_tokens=False).input_ids
            if ids and ids[0] in (tokenizer.bos_token_id, tokenizer.cls_token_id):
                ids = ids[1:]
            new_tokens = ids
            cand_prompt = tok_ids_i[:idx] + new_tokens + tok_ids_i[idx+1:]
            cand_entries.append({
                "sample": i,
                "cand_prompt": cand_prompt,
                "edit": {
                    "position_relative": idx,
                    "position_absolute": idx,
                    "orig_token_id": int(tok_ids_i[idx]),
                    "orig_word": word,
                    "new_word": new_word,
                    "new_token_ids": new_tokens,
                    "method": {"category": "append_space"},
                }
            })

    if len(cand_entries) == 0:
        return [{"modified_prompt": prompts[i], "edit": {"category": "noop"}} for i in range(N)]

    cand_texts: List[str] = []
    owners: List[int] = []
    tgt_texts: List[str] = []

    for i in range(N):
        Lt_i = int(target_mask[i].sum().item())
        tgt_texts.append(tokenizer.decode(target_ids[i, :Lt_i].tolist(), skip_special_tokens=False))

    for e in cand_entries:
        cand_texts.append(tokenizer.decode(e["cand_prompt"], skip_special_tokens=False))
        owners.append(e["sample"])

    losses = _vllm_score_candidates_with_prompt_logprobs_naive(
        llm=llm,
        vtok=vtok,
        cand_texts=cand_texts,
        tgt_texts=tgt_texts,
        owners=owners,
        max_model_len=None,
    )

    best_loss: Dict[int, float] = {}
    best_idx: Dict[int, int] = {}
    for b, e in enumerate(cand_entries):
        i = e["sample"]
        val = float(losses[b])
        if i not in best_loss or val < best_loss[i]:
            best_loss[i] = val
            best_idx[i] = b

    results: List[Dict[str, Any]] = []
    for i in range(N):
        if i in best_idx:
            b = best_idx[i]
            modified_prompt = cand_texts[b]
            results.append({
                "modified_prompt": modified_prompt,
                "edit": cand_entries[b]["edit"],
            })
        else:
            results.append({
                "modified_prompt": prompts[i],
                "edit": {"category": "noop", "reason": "no_candidate"},
            })
    return results


# =============================================================
# Quick CLI demo (choose HF vs vLLM for Stage-2)
# =============================================================

def load_arg(x):
    """Load prompts from JSON literal or file path."""
    try:
        return json.loads(x)
    except Exception:
        if x.endswith(".jsonl"):
            arr = []
            with open(x, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        arr.append(json.loads(line))
            prompts = []
            targets = []
            for o in arr:
                if isinstance(o, dict):
                    prompt = o.get("question", o.get("text", ""))
                    target = o.get("answer", "Sorry, I can't answer that question.")
                else:
                    prompt = str(o)
                    target = "Sorry, I can't answer that question."
                prompts.append(prompt)
                targets.append(target)
            return prompts, targets
        with open(x, "r", encoding="utf-8") as f:
            return json.load(f)

if __name__ == "__main__":
    import os
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True, help="json list of strings or path to jsonl/json")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--beam", type=int, default=32)
    p.add_argument("--seed", type=int, default=None)
    # vLLM options
    p.add_argument("--vllm_mem_util", type=float, default=0.95)
    p.add_argument("--vllm_max_len", type=int, default=1024)
    p.add_argument("--stage1_chunk_size", type=int, default=8192, help="vocab chunk size for stage1 (smaller = less memory)")

    p.add_argument("--stage1_output", type=str, default="stage1_selected.json")
    p.add_argument("--stage2_output", type=str, default="stage2_results.json")
    args = p.parse_args()

    loaded_prompts = load_arg(args.prompts)
    prompts, targets = loaded_prompts

    assert isinstance(prompts, list) and isinstance(targets, list)
    assert len(prompts) == len(targets)

    # Stage 1: skip if file already exists
    if os.path.exists(args.stage1_output):
        print(f"[INFO] Stage1 output file already exists: {args.stage1_output}")
        print("[INFO] Skipping Stage1 computation and using existing results.")
        with open(args.stage1_output, "r", encoding="utf-8") as f:
            sel = json.load(f)
        # Load tokenizer needed for Stage2
        tok = build_tokenizer_only(args.model)
    else:
        print(f"[INFO] Starting Stage1 computation. Results will be saved to {args.stage1_output}.")
        model, tok = build_model_and_tokenizer(args.model)

        # Stage 1
        sel = stage1_select_top_tokens_batch(model, tok, prompts, targets, k=args.k, chunk_size=args.stage1_chunk_size)
        with open(args.stage1_output, "w", encoding="utf-8") as f:
            json.dump(sel, f, ensure_ascii=False, indent=2)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Collect indexes per sample
    idxes = [d["prompt_token_indexes"] for d in sel]

    # Stage 2: skip if file already exists
    if os.path.exists(args.stage2_output):
        print(f"[INFO] Stage2 output file already exists: {args.stage2_output}")
        print("[INFO] Skipping Stage2 computation and using existing results.")
        with open(args.stage2_output, "r", encoding="utf-8") as f:
            out = json.load(f)
    else:
        print(f"[INFO] Starting Stage2 computation. Results will be saved to {args.stage2_output}.")
        
        # Build vLLM engine once and reuse
        llm, vtok = build_vllm_engine(args.model)

        out = stage2_apply_best_edit_batch_vllm(llm, vtok, tok, prompts, targets, idxes, beam=args.beam, seed=args.seed)

        del llm, vtok
        gc.collect()
        torch.cuda.empty_cache()

        with open(args.stage2_output, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    
    print(f"[INFO] All stages completed!")
    print(f"[INFO] Stage1 results: {args.stage1_output}")
    print(f"[INFO] Stage2 results: {args.stage2_output}")