"""Convert an OpenAI Whisper checkpoint (.pt) into a Hugging Face transformers folder.

transformers 5.x no longer ships convert_openai_to_hf.py, so this does the same job.
Only the small config/tokenizer/preprocessor files are fetched from the Hub; the weights
come from the local .pt file.

    python convert_whisper_pt.py large-v3-turbo.pt models/whisper-large-v3-turbo
"""

import argparse
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import GenerationConfig, WhisperConfig, WhisperForConditionalGeneration

# The same renames the old transformers script applied, in the same order.
RENAMES = [
    ("blocks", "layers"),
    ("mlp.0", "fc1"),
    ("mlp.2", "fc2"),
    ("mlp_ln", "final_layer_norm"),
    (".attn.query", ".self_attn.q_proj"),
    (".attn.key", ".self_attn.k_proj"),
    (".attn.value", ".self_attn.v_proj"),
    (".attn_ln", ".self_attn_layer_norm"),
    (".attn.out", ".self_attn.out_proj"),
    (".cross_attn.query", ".encoder_attn.q_proj"),
    (".cross_attn.key", ".encoder_attn.k_proj"),
    (".cross_attn.value", ".encoder_attn.v_proj"),
    (".cross_attn_ln", ".encoder_attn_layer_norm"),
    (".cross_attn.out", ".encoder_attn.out_proj"),
    ("decoder.ln.", "decoder.layer_norm."),
    ("encoder.ln.", "encoder.layer_norm."),
    ("token_embedding", "embed_tokens"),
    ("encoder.positional_embedding", "encoder.embed_positions.weight"),
    ("decoder.positional_embedding", "decoder.embed_positions.weight"),
    ("ln_post", "layer_norm"),
]

# Small files that describe the model but hold no weights.
EXTRA_FILES = [
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "normalizer.json",
    "added_tokens.json",
    "special_tokens_map.json",
]


def rename(key: str) -> str:
    for old, new in RENAMES:
        key = key.replace(old, new)
    return key


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--hub-repo", default="openai/whisper-large-v3-turbo", help="where to get config and tokenizer")
    args = p.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    dims, state = ck["dims"], ck["model_state_dict"]

    args.out.mkdir(parents=True, exist_ok=True)
    for name in EXTRA_FILES:
        try:
            src = hf_hub_download(args.hub_repo, name)
        except Exception as e:  # some repos lack the optional files
            print(f"skip {name}: {type(e).__name__}")
            continue
        (args.out / name).write_bytes(Path(src).read_bytes())

    config = WhisperConfig.from_pretrained(args.out)
    expected = {
        "num_mel_bins": dims["n_mels"],
        "vocab_size": dims["n_vocab"],
        "max_source_positions": dims["n_audio_ctx"],
        "d_model": dims["n_audio_state"],
        "encoder_attention_heads": dims["n_audio_head"],
        "encoder_layers": dims["n_audio_layer"],
        "max_target_positions": dims["n_text_ctx"],
        "decoder_attention_heads": dims["n_text_head"],
        "decoder_layers": dims["n_text_layer"],
    }
    wrong = {k: (getattr(config, k), v) for k, v in expected.items() if getattr(config, k) != v}
    if wrong:
        raise SystemExit(f"config from {args.hub_repo} does not match the checkpoint (hub, pt): {wrong}")

    model = WhisperForConditionalGeneration(config).to(torch.float16).eval()
    # Keep the Hub generation config (language table etc.); save_pretrained would otherwise write a blank one.
    model.generation_config = GenerationConfig.from_pretrained(args.out)
    assert "<|ta|>" in model.generation_config.lang_to_id
    new_state = {rename(k): v for k, v in state.items()}
    target = model.model.state_dict()
    for k, v in new_state.items():
        if k not in target:
            raise SystemExit(f"unexpected weight {k}")
        if target[k].shape != v.shape:
            raise SystemExit(f"shape mismatch for {k}: {tuple(v.shape)} vs {tuple(target[k].shape)}")
    missing = set(target) - set(new_state)
    if missing:
        raise SystemExit(f"weights missing from checkpoint: {sorted(missing)}")
    model.model.load_state_dict(new_state, strict=True)
    model.tie_weights()  # proj_out shares the token embedding, as in the original model
    assert torch.equal(model.proj_out.weight, model.model.decoder.embed_tokens.weight)

    model.save_pretrained(args.out)
    print(f"saved {len(new_state)} tensors to {args.out}")


if __name__ == "__main__":
    main()
