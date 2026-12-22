#!/usr/bin/python3
"""Convert a local BF16 DFlash2 release (35B next_layer_mix or Flash-Next hc_mean) to QwenEdge GGUF."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import struct
import sys

import numpy as np


def pack_af4(values):
    """AF4G64 quantization with CUDA row-major groups (8 words and BF16 scale/bias)."""
    if values.ndim != 2 or values.shape[1] % 64:
        raise ValueError('AF4 requires 64-column groups')
    groups = values.reshape(-1, 64)
    out = np.empty((len(groups), 36), dtype=np.uint8)
    for start in range(0, len(groups), 32768):
        x = groups[start:start + 32768]
        dst = out[start:start + len(x)]
        lo = x.min(axis=1)
        hi = np.maximum(x.max(axis=1), 0)
        negative = np.abs(lo) > np.abs(hi)
        edge = np.where(negative, lo, hi)
        step = np.maximum((hi - lo) / 15, np.float32(1e-7))
        step = np.where(negative, step, -step)
        def nearest(v):
            return np.copysign(np.floor(np.abs(v) + 0.5), v)
        q0 = nearest(edge / step)
        np.divide(edge, q0, out=step, where=q0 != 0)
        bias = np.where(q0 != 0, edge, np.float32(0))
        q = nearest((x - bias[:, None]) / step[:, None]).clip(0, 15).astype(np.uint8)
        q = q.reshape(-1, 8, 8)
        dst[:, :32] = (q[:, :, :4] | (q[:, :, 4:] << 4)).reshape(-1, 32)
        meta = np.stack((step, bias), axis=1).view('<u4')
        bf16 = ((meta + 0x7fff + ((meta >> 16) & 1)) >> 16).astype('<u2')
        dst[:, 32:] = bf16.view(np.uint8)
    return out.reshape(len(values), -1).view(np.int8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--gguf-python', type=Path,
                   default=Path.home() / 'Library/Caches/llama_cpp_pinned/gguf-py')
    p.add_argument('--quant', choices=['q8_0', 'f16', 'bf16', 'af4'], default='q8_0',
                   help='projection storage (af4 uses CUDA AF4G64, bf16 keeps the original precision)')
    a = p.parse_args()
    sys.path.insert(0, str(a.gguf_python))
    import gguf
    if a.output.exists():
        p.error('Output exists; choose a new path to preserve the previous model')
    cfg = json.loads((a.checkpoint / 'config.json').read_text())
    flash = cfg['dflash_config']
    assert cfg['architectures'] == ['DFlash2DraftModel']
    assert cfg['head_dim'] == 128
    assert flash['conv_kernel_size'] == 2 and flash['conv_group_size'] == 16
    assert flash['selector_rank'] == 256 and flash['selector_top_k'] == 16
    assert flash.get('output_multiplier', 1) == 1
    assert cfg['sliding_window'] == 2048

    is_causal = bool(cfg.get('is_causal', False))
    hc_mean = not is_causal
    arch = 'dflash' if hc_mean else 'dflash2'
    rope_theta = cfg.get('rope_theta') or cfg.get('rope_parameters', {}).get('rope_theta', 10000.0)
    target_layers = [int(t) + 1 for t in flash['target_layer_ids']] if hc_mean else list(flash['target_layer_ids'])

    a.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = a.output.with_name(a.output.name + '.partial')
    if temporary.exists():
        p.error('Incomplete conversion exists: ' + str(temporary))
    w = gguf.GGUFWriter(str(temporary), arch, use_temp_file=True)
    w.add_custom_alignment(128)
    revision = 2 if a.quant == 'af4' else 1
    w.add_uint32(arch + '.converter_revision', revision)
    w.add_string(arch + '.projection_dtype', a.quant)
    w.add_string('general.name', a.checkpoint.name)
    w.add_string(arch + '.target_architecture', 'qwen4exp')
    w.add_string(arch + '.target_capture', 'hc_mean' if hc_mean else 'next_layer_mix')
    ints = {'block_count': cfg['num_hidden_layers'], 'embedding_length': cfg['hidden_size'],
            'vocab_size': cfg['vocab_size'], 'attention.head_count': cfg['num_attention_heads'],
            'attention.head_count_kv': cfg['num_key_value_heads'], 'attention.key_length': cfg['head_dim'],
            'attention.value_length': cfg['head_dim'], 'rope.dimension_count': cfg['head_dim'],
            'attention.sliding_window': cfg['sliding_window'],
            'block_size': flash['block_size'], 'conv_kernel_size': flash['conv_kernel_size'],
            'conv_group_size': flash['conv_group_size'],
            'selector_rank': flash['selector_rank'], 'selector_top_k': flash['selector_top_k']}
    if 'intermediate_size' in cfg:
        ints['feed_forward_length'] = cfg['intermediate_size']
    for k, v in ints.items():
        w.add_uint32(arch + '.' + k, v)
    if hc_mean:
        w.add_bool(arch + '.attention.causal', is_causal)
    else:
        w.add_uint32(arch + '.attention.causal', int(is_causal))
    w.add_float32(arch + '.attention.layer_norm_rms_epsilon', cfg['rms_norm_eps'])
    w.add_float32(arch + '.rope.freq_base', float(rope_theta))
    w.add_float32(arch + '.logit_softcap', flash.get('final_logit_softcapping') or 0)
    w.add_array(arch + '.target_layers', target_layers)
    w.add_array(arch + '.attention.sliding_window_pattern', [1] * cfg['num_hidden_layers'])
    w.add_uint32('tokenizer.ggml.mask_token_id', flash['mask_token_id'])

    source = a.checkpoint / 'model.safetensors'
    with source.open('rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(size))
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        tensors = []
        def add(src, dst, projection=False, codebook=False):
            entry = header[src]
            if entry['dtype'] != 'BF16':
                raise ValueError('Expected BF16: ' + src)
            begin, end = entry['data_offsets']
            bits = np.frombuffer(data, '<u2', (end - begin) // 2,
                                 8 + size + begin).reshape(entry['shape'])
            if np.any((bits & 0x7f80) == 0x7f80):
                raise ValueError('Nonfinite source tensor: ' + src)
            if codebook or (projection and a.quant == 'bf16'):
                value = bits.copy()
                w.add_tensor(dst, value, raw_dtype=gguf.GGMLQuantizationType.BF16)
            else:
                value = (bits.astype(np.uint32) << 16).view(np.float32)
                if not np.isfinite(value).all():
                    raise ValueError('Nonfinite source tensor: ' + src)
                if projection and a.quant == 'af4':
                    w.add_tensor(dst, pack_af4(value))
                elif projection and a.quant == 'q8_0':
                    value = gguf.quants.quantize(value, gguf.GGMLQuantizationType.Q8_0)
                    w.add_tensor(dst, value, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                else:
                    w.add_tensor(dst, value.astype(np.float16) if projection else value)
            tensors.append(dict(source=src, tensor=dst, shape=entry['shape']))
            print(dst, entry['shape'], flush=True)
        for i in range(cfg['num_hidden_layers']):
            src, dst = f'layers.{i}.', f'blk.{i}.'
            add(src + 'input_layernorm.weight', dst + 'attn_norm.weight')
            add(src + 'post_attention_layernorm.weight', dst + 'ffn_norm.weight')
            if hc_mean:
                add(src + 'attention_conv.base_kernel', dst + 'attn_conv_base')
                add(src + 'attention_conv.kernel_projection.weight', dst + 'attn_conv_proj.weight', True)
                add(src + 'mlp_conv.base_kernel', dst + 'ffn_conv_base')
                add(src + 'mlp_conv.kernel_projection.weight', dst + 'ffn_conv_proj.weight', True)
            else:
                for part in ('attention', 'mlp'):
                    add(src + part + '_conv.base_kernel', dst + part + '_conv.base_kernel')
                    add(src + part + '_conv.kernel_projection.weight', dst + part + '_conv.weight', True)
            for key in ('q', 'k', 'v'):
                add(src + f'self_attn.{key}_proj.weight', dst + f'attn_{key}.weight', True)
            for key in ('q', 'k'):
                add(src + f'self_attn.{key}_norm.weight', dst + f'attn_{key}_norm.weight')
            add(src + 'self_attn.o_proj.weight', dst + 'attn_output.weight', True)
            for key in ('gate', 'up', 'down'):
                add(src + f'mlp.{key}_proj.weight', dst + f'ffn_{key}.weight', True)
        add('fc.weight', 'fc.weight', True)
        add('hidden_norm.weight', 'enc.output_norm.weight')
        add('norm.weight', 'output_norm.weight')
        if hc_mean:
            add('candidate_selector.hidden_projection.weight', 'selector_hidden.weight', True)
            add('candidate_selector.predecessor_codebook', 'selector_predecessor.weight', codebook=True)
            add('candidate_selector.successor_codebook', 'selector_successor.weight', codebook=True)
        else:
            add('candidate_selector.hidden_projection.weight', 'selector.weight', True)
            add('candidate_selector.predecessor_codebook', 'selector.predecessor', codebook=True)
            add('candidate_selector.successor_codebook', 'selector.successor', codebook=True)
        if 'mask_embedding' in header:
            add('mask_embedding', 'mask_embd.weight')
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file(progress=True)
        w.close()
        data.close()
    reader = gguf.GGUFReader(str(temporary))
    size_bytes = temporary.stat().st_size
    for tensor in reader.tensors:
        if tensor.data_offset % 128 or tensor.data_offset + tensor.n_bytes > size_bytes:
            raise ValueError('Invalid tensor extent/alignment: ' + tensor.name)
    del tensor
    del reader
    temporary.rename(a.output)
    manifest = dict(converter_revision=revision, alignment=128, source=str(source.resolve()),
                    source_bytes=source.stat().st_size,
                    config_sha256=hashlib.sha256((a.checkpoint / 'config.json').read_bytes()).hexdigest(),
                    quant=a.quant, target_architecture='qwen4exp',
                    capture='hc_mean' if hc_mean else 'next_layer_mix', tensors=tensors)
    a.output.with_suffix(a.output.suffix + '.json').write_text(json.dumps(manifest, indent=2))
    print(a.output)


if __name__ == '__main__':
    main()
