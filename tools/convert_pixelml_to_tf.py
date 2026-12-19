#!/usr/bin/env python3
"""Convert PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw into a TensorFold-compatible EXL3 checkpoint
with 4-bit EXL3 DSpark MTP speculative draft blocks (DRAFTS=1).

- Preserves ALL 184,320 PixelML 3-bit EXL3 backbone routed-expert tensors (190.48 GiB, all 40 layers) raw byte-for-byte.
- Preserves all embeddings, norms, hyper-connections, attn_sink, layers.*.gate.bias, gate.bias_vl, markov_head.embed,
  and vision/aligner weights raw byte-for-byte.
- Dequantizes the ~7.2B backbone non-routed linear weights (FP8 block-32x32 or BF16) and quantizes them to EXL3
  (mul1 codebook, out_scales=always) matching Mia-1017 bitwidths:
    * head: 6-bit
    * layers.*.attn (wq_a, wq_b, wkv, wo_a split into wo_a.slice.0..7, wo_b, compressor.wkv/wgate, indexer.wq_b): 5-bit
    * layers.*.attn.indexer.wk: 8-bit
    * layers.*.ffn.shared_experts.{w1,w2,w3}: 5-bit
    * layers.{1,14}.engram.wkv (read from 1214 Engram shards 47 & 48): 5-bit
- Converts all 3 MTP DSpark draft blocks (mtp.{0,1,2} in PixelML shards 44-46) for lossless speculative decoding:
    * mtp.{0,1,2}.ffn.experts.{0..127}.{w1,w2,w3} (1,152 matrices from MXFP4 E2M1 + UE8M0 1x32): 4-bit EXL3 (K=4)
    * mtp.{0,1,2}.attn (wq_a, wq_b, wkv, wo_a.slice.0..7, wo_b), ffn.shared_experts.{w1,w2,w3}, main_proj: 4-bit EXL3 (K=4)
    * mtp.{0,1,2}.{confidence_head.proj.weight, ffn.gate.weight, ffn.gate.bias, markov_head.head.weight}: cast to F16
- Casts backbone plain tensors required by TensorFold's loader:
    * layers.*.ffn.gate.weight: BF16 -> F16
    * layers.*.attn.indexer.weights_proj.weight: BF16 -> F16
    * layers.{1,14}.engram.{q_weight,k_weight}: BF16 -> F32
- Output layout: 47 shards (1..43 backbone, 44..46 MTP DSpark 4-bit, 47 Engram projections).
- Resumable per shard with atomic .part -> .safetensors rename. Never modifies HF cache.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import time
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"

DEFAULT_SRC_MODEL = os.path.expanduser(
    "~/.cache/huggingface/hub/models--PixelML--DeepSeek-V4.1-Flash-1214-EXL3-3bpw/snapshots/dd1c6a72d023d46de9d6206ba5b9d176f50b3b42"
)
DEFAULT_SRC_ENGRAM = os.path.expanduser(
    "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe"
)
DEFAULT_DST = os.path.expanduser("~/dsv41-1214-dspark4/converted")

TOTAL_SHARDS = 47
SUPPORTED_TF_DTYPES = {"BOOL", "U8", "I8", "U16", "I16", "F16", "BF16", "U32", "I32", "F32", "U64", "I64", "F64"}
TORCH_TO_ST_DTYPE = None

_MXFP4_LUT_VALS = [
    +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def mem_available_gib() -> float:
    with open("/proc/meminfo", "r") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    return 0.0


def read_st_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def verify_st_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        sz = path.stat().st_size
        base, hdr = read_st_header(path)
        max_end = 0
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if v["dtype"] not in SUPPORTED_TF_DTYPES:
                return False
            s, e = v["data_offsets"]
            if e < s or base + e > sz:
                return False
            if e > max_end:
                max_end = e
        return base + max_end == sz
    except Exception:
        return False


def tensor_to_bytes_and_meta(t) -> tuple[str, list[int], bytes]:
    import torch

    global TORCH_TO_ST_DTYPE
    if TORCH_TO_ST_DTYPE is None:
        TORCH_TO_ST_DTYPE = {
            torch.bool: "BOOL",
            torch.uint8: "U8",
            torch.int8: "I8",
            torch.int16: "I16",
            torch.float16: "F16",
            torch.bfloat16: "BF16",
            torch.int32: "I32",
            torch.float32: "F32",
            torch.int64: "I64",
            torch.float64: "F64",
        }
    t = t.detach().cpu().contiguous()
    dt = TORCH_TO_ST_DTYPE[t.dtype]
    sh = list(t.shape)
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
    return dt, sh, raw


def load_tensor_from_st(path: Path, base: int, entry: dict):
    import torch

    s, e = entry["data_offsets"]
    dt = entry["dtype"]
    sh = entry["shape"]
    with open(path, "rb") as f:
        f.seek(base + s)
        raw = f.read(e - s)
    assert len(raw) == e - s
    u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    if dt == "BF16":
        return u8.view(torch.bfloat16).reshape(sh)
    elif dt == "F16":
        return u8.view(torch.float16).reshape(sh)
    elif dt == "F32":
        return u8.view(torch.float32).reshape(sh)
    elif dt == "F8_E4M3":
        return u8.view(torch.float8_e4m3fn).reshape(sh)
    elif dt == "F8_E8M0":
        return u8.reshape(sh)
    elif dt == "I8":
        return u8.view(torch.int8).reshape(sh)
    else:
        raise ValueError(f"Unexpected dtype to load: {dt}")


def dequant_fp8_block32(w_fp8, s_u8, device: str = "cuda:0"):
    import torch

    wf = w_fp8.to(device=device, dtype=torch.float32)
    su = s_u8.to(device=device)
    assert (su != 255).all().item(), "Found NaN (0xFF) in E8M0 scale!"
    rows, cols = wf.shape
    sr, sc = su.shape
    assert rows % sr == 0 and cols % sc == 0, f"FP8 shape {rows}x{cols} not divisible by scale {sr}x{sc}"
    sf = torch.exp2(su.to(torch.float32) - 127.0)
    out = (wf.reshape(sr, rows // sr, sc, cols // sc) * sf.reshape(sr, 1, sc, 1)).reshape(rows, cols)
    return out.to(torch.bfloat16)


def dequant_mxfp4_block32(w_i8, s_u8, device: str = "cuda:0"):
    """Dequantize DeepSeek-V4 packed MXFP4 (2x E2M1 nibbles per I8 byte, low nibble first) + UE8M0 [rows, cols/32]."""
    import torch

    u8 = w_i8.to(device=device).contiguous().view(torch.uint8)
    su = s_u8.to(device=device)
    assert (su != 255).all().item(), "Found NaN (0xFF) in MXFP4 E8M0 scale!"
    lut = torch.tensor(_MXFP4_LUT_VALS, dtype=torch.float32, device=device)
    lo = (u8 & 0x0F).long()
    hi = (u8 >> 4).long()
    w = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(u8.shape[0], u8.shape[1] * 2)
    rows, cols = w.shape
    sr, sc = su.shape
    assert rows % sr == 0 and cols % sc == 0, f"MXFP4 shape {rows}x{cols} not divisible by scale {sr}x{sc}"
    sf = torch.exp2(su.to(torch.float32) - 127.0)
    out = (w.reshape(sr, rows // sr, sc, cols // sc) * sf.reshape(sr, 1, sc, 1)).reshape(rows, cols)
    return out.to(torch.bfloat16)


def bits_for_prefix(prefix: str, mtp_expert_bits: int = 4, mtp_non_routed_bits: int = 4) -> int:
    if prefix == "head":
        return 6
    if prefix.startswith("mtp."):
        if ".ffn.experts." in prefix:
            return mtp_expert_bits
        return mtp_non_routed_bits
    if prefix.endswith(".attn.indexer.wk"):
        return 8
    return 5


def make_identity_H(k: int, device: str, h_cache: dict):
    import torch

    hit = h_cache.get(k)
    if hit is not None:
        return hit
    dev = torch.device(device)
    h = {
        "H": torch.eye(k, dtype=torch.float32, device=dev),
        "device": dev,
        "finalized": False,
        "count": 1,
        "first_key": f"id.{k}",
        "num_total": 1,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "L": None,
        "q_fallback": False,
    }
    h_cache[k] = h
    return h


def quantize_group_exl3(items: list[tuple[str, object, int]], h_cache: dict, device: str = "cuda:0", seed: int = 0):
    """Quantize a list of (prefix, w_out_in, bits) chunking same-(in_f, bits) matrices into GPU batches."""
    import torch
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3, quantize_exl3_batch

    groups: dict[tuple[int, int], list[tuple[str, object]]] = defaultdict(list)
    for pref, w_oi, bits in items:
        in_f = int(w_oi.shape[1])
        out_f = int(w_oi.shape[0])
        assert in_f % 128 == 0 and out_f % 128 == 0, f"Shape not mult of 128: {pref} ({in_f}, {out_f})"
        groups[(in_f, bits)].append((pref, w_oi))

    out_all: dict[str, dict] = {}
    errs: list[float] = []
    max_batch_numel = 260_000_000

    for (in_f, bits), grp in groups.items():
        H_data = make_identity_H(in_f, device, h_cache)
        idx = 0
        while idx < len(grp):
            sub = []
            sub_numel = 0
            while idx < len(grp):
                pref_i, w_oi_i = grp[idx]
                n_el = int(w_oi_i.numel())
                if sub and (sub_numel + n_el > max_batch_numel):
                    break
                sub.append((pref_i, w_oi_i))
                sub_numel += n_el
                idx += 1

            if len(sub) > 1:
                ws = [w_oi.to(device=device, dtype=torch.float32).t().contiguous() for _, w_oi in sub]
                hds = [H_data] * len(sub)
                qas = [
                    {
                        "K": int(bits),
                        "seed": int(seed),
                        "sigma_reg": 0.025,
                        "devices": [device],
                        "apply_out_scales": True,
                        "mul1": True,
                    }
                    for _ in sub
                ]
                res_list = quantize_exl3_batch(ws, hds, qas, verbose=False)
                del ws
                for (pref, _), (proxy_err, out_tensors) in zip(sub, res_list):
                    out_all[pref] = {k: out_tensors[k].detach().cpu() for k in ("trellis", "suh", "svh", "mul1")}
                    errs.append(float(proxy_err))
            else:
                pref, w_oi = sub[0]
                qa = {
                    "K": int(bits),
                    "seed": int(seed),
                    "sigma_reg": 0.025,
                    "devices": [device],
                    "apply_out_scales": True,
                    "mul1": True,
                }
                w_dev = w_oi.to(device=device, dtype=torch.float32).t().contiguous()
                _, proxy_err, out_tensors = quantize_exl3(w_dev, H_data, qa, return_weight_q=False, verbose=False)
                del w_dev
                out_all[pref] = {k: out_tensors[k].detach().cpu() for k in ("trellis", "suh", "svh", "mul1")}
                errs.append(float(proxy_err))

        if H_data.get("L") is not None and H_data["L"].is_cuda:
            H_data["L"] = H_data["L"].cpu()

    return out_all, errs


def classify_shard_tensors(hdr: dict):
    keys = [k for k in hdr if k != "__metadata__"]
    key_set = set(keys)
    raw_copy, cast_f16, quant_fp8, quant_mxfp4, quant_bf16, quant_wo_a = [], [], [], [], [], []
    handled = set()
    for k in sorted(keys):
        if k in handled:
            continue
        # Backbone routed experts: already 3-bit EXL3 in PixelML -> raw byte copy
        if k.startswith("layers.") and ".ffn.experts." in k:
            raw_copy.append(k)
            handled.add(k)
            continue
        # MTP DSpark routed experts: packed MXFP4 (I8 + F8_E8M0) in PixelML -> 4-bit EXL3 (K=4)
        if k.startswith("mtp.") and ".ffn.experts." in k:
            if k.endswith(".weight"):
                pref = k[: -len(".weight")]
                sk = pref + ".scale"
                assert sk in key_set and hdr[k]["dtype"] == "I8", f"Expected MXFP4 I8+scale for {k}: {hdr[k]}"
                quant_mxfp4.append((pref, k, sk))
                handled.update((k, sk))
            continue
        if k == "head.weight":
            quant_bf16.append(("head", k))
            handled.add(k)
            continue
        # Plain F16 casts required by TensorFold's Zig backbone & DSpark drafter loaders
        if (
            (k.startswith("layers.") and (k.endswith(".ffn.gate.weight") or k.endswith(".attn.indexer.weights_proj.weight")))
            or (
                k.startswith("mtp.")
                and (
                    k.endswith(".ffn.gate.weight")
                    or k.endswith(".ffn.gate.bias")
                    or k.endswith(".confidence_head.proj.weight")
                    or k.endswith(".markov_head.head.weight")
                )
            )
        ):
            cast_f16.append(k)
            handled.add(k)
            continue
        # MTP markov_head.embed.weight stays BF16 (matches Mia 1017 & TensorFold drafter)
        if k.startswith("mtp.") and k.endswith(".markov_head.embed.weight"):
            raw_copy.append(k)
            handled.add(k)
            continue
        # Attention wo_a -> 8 contiguous slices wo_a.slice.0..7 (both backbone layers.* and mtp.*)
        if (k.startswith("layers.") or k.startswith("mtp.")) and k.endswith(".attn.wo_a.weight"):
            pref = k[: -len(".weight")]
            sk = pref + ".scale"
            assert sk in key_set
            quant_wo_a.append((pref, k, sk))
            handled.update((k, sk))
            continue
        # Attention, shared_experts, and mtp.*.main_proj linear weights
        if (
            (k.startswith("layers.") and (".attn." in k or ".ffn.shared_experts." in k))
            or (k.startswith("mtp.") and (".attn." in k or ".ffn.shared_experts." in k or k.endswith(".main_proj.weight")))
        ) and k.endswith(".weight"):
            if k.endswith("_norm.weight") or k.endswith(".norm.weight"):
                raw_copy.append(k)
                handled.add(k)
                continue
            pref = k[: -len(".weight")]
            sk = pref + ".scale"
            if sk in key_set:
                quant_fp8.append((pref, k, sk))
                handled.update((k, sk))
            else:
                assert hdr[k]["dtype"] == "BF16", f"Unexpected non-FP8 linear {k}: {hdr[k]}"
                quant_bf16.append((pref, k))
                handled.add(k)
            continue
        if k.endswith(".scale") and (k[: -len(".scale")] + ".weight") in key_set:
            continue
        assert hdr[k]["dtype"] in SUPPORTED_TF_DTYPES, f"Unhandled unsupported dtype for {k}: {hdr[k]}"
        raw_copy.append(k)
        handled.add(k)
    missing = key_set - handled
    assert not missing, f"Unhandled keys: {sorted(missing)}"
    return raw_copy, cast_f16, quant_fp8, quant_mxfp4, quant_bf16, quant_wo_a


def write_mixed_safetensors(
    out_path: Path,
    src_path: Path | None,
    src_base: int,
    src_hdr: dict,
    raw_copy_keys: list[str],
    new_tensors: dict[str, tuple[str, list[int], bytes]],
    chunk_bytes: int = 64 * 1024 * 1024,
):
    out_hdr = {}
    offset = 0
    copy_plan = []
    raw_sorted = sorted(raw_copy_keys, key=lambda k: src_hdr[k]["data_offsets"][0])
    for k in raw_sorted:
        e = src_hdr[k]
        s, en = e["data_offsets"]
        nbytes = en - s
        assert e["dtype"] in SUPPORTED_TF_DTYPES, f"Bad dtype in raw copy: {k} {e['dtype']}"
        out_hdr[k] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [offset, offset + nbytes]}
        copy_plan.append((src_base + s, nbytes))
        offset += nbytes

    new_plan = []
    for k in sorted(new_tensors):
        dt, sh, raw = new_tensors[k]
        assert dt in SUPPORTED_TF_DTYPES, f"Bad dtype in new tensor: {k} {dt}"
        nbytes = len(raw)
        out_hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [offset, offset + nbytes]}
        new_plan.append(raw)
        offset += nbytes

    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    part_path = out_path.with_suffix(".safetensors.part")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(part_path, "wb") as fout:
        fout.write(struct.pack("<Q", len(hdr_bytes)))
        fout.write(hdr_bytes)
        if copy_plan:
            assert src_path is not None
            merged = []
            for src_off, nbytes in copy_plan:
                if merged and merged[-1][0] + merged[-1][1] == src_off:
                    merged[-1] = (merged[-1][0], merged[-1][1] + nbytes)
                else:
                    merged.append((src_off, nbytes))
            with open(src_path, "rb") as fin:
                for src_off, total in merged:
                    fin.seek(src_off)
                    rem = total
                    while rem > 0:
                        buf = fin.read(min(rem, chunk_bytes))
                        if not buf:
                            raise IOError(f"Short read from {src_path}")
                        fout.write(buf)
                        rem -= len(buf)
        for raw in new_plan:
            fout.write(raw)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(part_path, out_path)
    return out_hdr


def parse_shards(spec: str | None, total: int = TOTAL_SHARDS) -> list[int]:
    if not spec:
        return list(range(1, total + 1))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def finalize_index_and_config(
    src_model: Path, dst: Path, total_shards: int = TOTAL_SHARDS, mtp_expert_bits: int = 4, mtp_non_routed_bits: int = 4
):
    weight_map = {}
    total_bytes = 0
    for idx in range(1, total_shards + 1):
        fn = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        fp = dst / fn
        assert verify_st_file(fp), f"Missing or invalid shard: {fp}"
        _, hdr = read_st_header(fp)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            assert k not in weight_map, f"Duplicate tensor key: {k} ({weight_map.get(k)} vs {fn})"
            weight_map[k] = fn
            s, e = v["data_offsets"]
            total_bytes += e - s

    index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(weight_map.items()))}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n")

    cfg = json.loads((src_model / "config.json").read_text())
    cfg["quantization_config"] = {
        "quant_method": "exl3",
        "version": "1.6.1",
        "avg_bits": 3.0,
        "head_bits": 6,
        "out_scales": "always",
        "codebook": "mul1",
        "source_model": "PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw@dd1c6a72",
        "non_routed_converted": True,
        "mtp_included": True,
        "mtp_expert_bits": mtp_expert_bits,
        "mtp_non_routed_bits": mtp_non_routed_bits,
    }
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    for sidecar in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"):
        sp = src_model / sidecar
        if sp.is_file():
            shutil.copy2(sp.resolve(), dst / sidecar)
    if (src_model / "encoding").is_dir() and not (dst / "encoding").exists():
        shutil.copytree((src_model / "encoding").resolve(), dst / "encoding")

    print(
        f"[FINALIZE] OK! {len(weight_map)} tensors across {total_shards} shards, total_size={total_bytes/1024**3:.2f} GiB",
        flush=True,
    )


def convert_shards(
    src_model: Path,
    src_engram: Path,
    dst: Path,
    shard_ids: list[int],
    finalize: bool,
    mtp_expert_bits: int = 4,
    mtp_non_routed_bits: int = 4,
):
    import torch

    dst.mkdir(parents=True, exist_ok=True)
    total_shards = TOTAL_SHARDS
    h_cache = {}
    t_start = time.time()

    for idx in shard_ids:
        dst_fn = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        dst_path = dst / dst_fn
        if verify_st_file(dst_path):
            print(f"[{idx:02d}/{total_shards}] SKIP (already valid): {dst_fn}", flush=True)
            continue

        avail = mem_available_gib()
        if avail < 10.0:
            raise RuntimeError(f"MemAvailable dropped to {avail:.1f} GiB (< 10 GiB safety floor); stopping cleanly.")

        t0 = time.time()

        # Shard 47: 1214 Engram projections from base Engram shards 47 & 48
        if idx == 47:
            new47: dict[str, tuple[str, list[int], bytes]] = {}
            quant_items = []
            for layer_id, efn in [(1, "model-00047-of-00048.safetensors"), (14, "model-00048-of-00048.safetensors")]:
                epath = src_engram / efn
                ebase, ehdr = read_st_header(epath)
                pref = f"layers.{layer_id}.engram.wkv"
                W = dequant_fp8_block32(
                    load_tensor_from_st(epath, ebase, ehdr[pref + ".weight"]),
                    load_tensor_from_st(epath, ebase, ehdr[pref + ".scale"]),
                ).cpu()
                quant_items.append((pref, W, 5))
                for qk in ("q_weight", "k_weight"):
                    k = f"layers.{layer_id}.engram.{qk}"
                    t = load_tensor_from_st(epath, ebase, ehdr[k]).to(torch.float32)
                    new47[k] = tensor_to_bytes_and_meta(t)
            out_q, errs = quantize_group_exl3(quant_items, h_cache=h_cache)
            del quant_items
            for pref, exl3 in out_q.items():
                for suf, ten in exl3.items():
                    new47[f"{pref}.{suf}"] = tensor_to_bytes_and_meta(ten)
            torch.cuda.empty_cache()
            write_mixed_safetensors(dst_path, None, 0, {}, [], new47)
            print(
                f"[47/{total_shards}] DONE {dst_fn}: new={len(new47)} mean_proxy={sum(errs)/len(errs):.5f} dt={time.time()-t0:.1f}s MemAvail={mem_available_gib():.1f}GiB",
                flush=True,
            )
            continue

        # Shards 1..46 map 1-to-1 to PixelML model-00001..00046-of-00048.safetensors
        src_fn = f"model-{idx:05d}-of-00048.safetensors"
        src_path = src_model / src_fn
        base, hdr = read_st_header(src_path)
        raw_copy, cast_f16, quant_fp8, quant_mxfp4, quant_bf16, quant_wo_a = classify_shard_tensors(hdr)

        if not (cast_f16 or quant_fp8 or quant_mxfp4 or quant_bf16 or quant_wo_a):
            part_path = dst_path.with_suffix(".safetensors.part")
            shutil.copy2(src_path.resolve(), part_path)
            os.replace(part_path, dst_path)
            print(
                f"[{idx:02d}/{total_shards}] COPY {dst_fn} ({len(raw_copy)} tensors) dt={time.time()-t0:.1f}s MemAvail={mem_available_gib():.1f}GiB",
                flush=True,
            )
            continue

        new_tensors: dict[str, tuple[str, list[int], bytes]] = {}
        for k in cast_f16:
            t = load_tensor_from_st(src_path, base, hdr[k]).to(torch.float16)
            new_tensors[k] = tensor_to_bytes_and_meta(t)

        quant_items = []
        for pref, wk, sk in quant_fp8:
            W = dequant_fp8_block32(
                load_tensor_from_st(src_path, base, hdr[wk]), load_tensor_from_st(src_path, base, hdr[sk])
            ).cpu()
            quant_items.append((pref, W, bits_for_prefix(pref, mtp_expert_bits, mtp_non_routed_bits)))
        for pref, wk, sk in quant_mxfp4:
            W = dequant_mxfp4_block32(
                load_tensor_from_st(src_path, base, hdr[wk]), load_tensor_from_st(src_path, base, hdr[sk])
            ).cpu()
            quant_items.append((pref, W, bits_for_prefix(pref, mtp_expert_bits, mtp_non_routed_bits)))
        for pref, wk in quant_bf16:
            W = load_tensor_from_st(src_path, base, hdr[wk]).to(torch.bfloat16)
            quant_items.append((pref, W, bits_for_prefix(pref, mtp_expert_bits, mtp_non_routed_bits)))
        for pref, wk, sk in quant_wo_a:
            W_full = dequant_fp8_block32(
                load_tensor_from_st(src_path, base, hdr[wk]), load_tensor_from_st(src_path, base, hdr[sk])
            ).cpu()
            assert tuple(W_full.shape) == (8192, 4096)
            wo_bits = mtp_non_routed_bits if pref.startswith("mtp.") else 5
            for g in range(8):
                quant_items.append((f"{pref}.slice.{g}", W_full[g * 1024 : (g + 1) * 1024, :].contiguous(), wo_bits))
            del W_full

        out_q, errs = quantize_group_exl3(quant_items, h_cache=h_cache)
        del quant_items
        for pref, exl3 in out_q.items():
            for suf, ten in exl3.items():
                new_tensors[f"{pref}.{suf}"] = tensor_to_bytes_and_meta(ten)

        torch.cuda.empty_cache()
        write_mixed_safetensors(dst_path, src_path, base, hdr, raw_copy, new_tensors)
        mean_err = sum(errs) / max(len(errs), 1)
        print(
            f"[{idx:02d}/{total_shards}] DONE {dst_fn}: raw={len(raw_copy)} new={len(new_tensors)} mean_proxy={mean_err:.5f} dt={time.time()-t0:.1f}s elapsed={time.time()-t_start:.0f}s MemAvail={mem_available_gib():.1f}GiB",
            flush=True,
        )

    if finalize:
        finalize_index_and_config(
            src_model, dst, total_shards=total_shards, mtp_expert_bits=mtp_expert_bits, mtp_non_routed_bits=mtp_non_routed_bits
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-model", type=Path, default=Path(DEFAULT_SRC_MODEL))
    ap.add_argument("--src-engram", type=Path, default=Path(DEFAULT_SRC_ENGRAM))
    ap.add_argument("--dst", type=Path, default=Path(DEFAULT_DST))
    ap.add_argument("--shards", type=str, default=None, help="e.g. 1-47 or 44-47")
    ap.add_argument("--mtp-expert-bits", type=int, default=4, help="EXL3 bitwidth for MTP draft routed experts (default: 4)")
    ap.add_argument("--mtp-non-routed-bits", type=int, default=4, help="EXL3 bitwidth for MTP draft non-routed matrices (default: 4)")
    ap.add_argument("--no-finalize", action="store_true")
    ap.add_argument("--finalize-only", action="store_true")
    args = ap.parse_args()

    if args.finalize_only:
        finalize_index_and_config(
            args.src_model, args.dst, mtp_expert_bits=args.mtp_expert_bits, mtp_non_routed_bits=args.mtp_non_routed_bits
        )
        return
    shard_ids = parse_shards(args.shards)
    convert_shards(
        args.src_model,
        args.src_engram,
        args.dst,
        shard_ids,
        finalize=(not args.no_finalize and args.shards is None),
        mtp_expert_bits=args.mtp_expert_bits,
        mtp_non_routed_bits=args.mtp_non_routed_bits,
    )


if __name__ == "__main__":
    main()
