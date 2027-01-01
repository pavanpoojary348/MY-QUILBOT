"""Export and INT8-quantize a fine-tuned T5 model for Transformers.js (browser ONNX).

Strictly CPU-only (disables CUDA before importing torch) so it never touches a laptop GPU.
Quantizes encoder, decoder, and decoder_with_past BEFORE merging the decoders, because
ONNX Runtime dynamic quantization skips weights inside `If` subgraphs created by merging.

Usage:
  backend\\.venv\\Scripts\\python.exe experiments\\export_onnx_web.py ^
      --model-dir models/paraphraser-v8 ^
      --out-dir models/paraphraser-v8-onnx-web
"""

from __future__ import annotations

import os

# Enforce CPU-only BEFORE importing torch / transformers / onnxruntime.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ORT_TENSORRT_UNAVAILABLE"] = "1"

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.exporters.onnx import main_export
from optimum.onnx.graph_transformations import merge_decoders
from transformers import AutoTokenizer

META_FILENAME = "my_quilbot_meta.json"
TOKENIZER_FILES = (
    "added_tokens.json",
    "special_tokens_map.json",
    "spiece.model",
    "tokenizer.json",
    "tokenizer_config.json",
)


def _needs_ascii_copy(path: Path) -> bool:
    try:
        str(path).encode("ascii")
        return False
    except UnicodeEncodeError:
        return True


def _dir_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def export_web_onnx(model_dir: Path, out_dir: Path, opset: int = 14) -> Path:
    if not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_out = out_dir / "onnx"
    onnx_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="openquil_onnx_") as tmp:
        tmp_path = Path(tmp)
        work_src = model_dir
        if _needs_ascii_copy(model_dir):
            work_src = tmp_path / "src_model"
            print(f"Copying model to ASCII temp path (Windows SentencePiece safety): {work_src}")
            shutil.copytree(model_dir, work_src)

        raw_dir = tmp_path / "raw_onnx"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # Ensure config.json allows KV-cache for text2text-generation-with-past export.
        cfg_path = work_src / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["use_cache"] = True
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        print(f"[1/4] Exporting FP32 ONNX (CPU-only, opset={opset}) ...")
        main_export(
            model_name_or_path=str(work_src),
            output=raw_dir,
            task="text2text-generation-with-past",
            device="cpu",
            opset=opset,
            no_post_process=True,
        )

        print("[2/4] Quantizing encoder, decoder, and decoder_with_past to QUInt8 ...")
        q_encoder = onnx_out / "encoder_model_quantized.onnx"
        q_decoder = tmp_path / "decoder_model_quantized.onnx"
        q_decoder_past = tmp_path / "decoder_with_past_model_quantized.onnx"

        for src_name, dst_path in (
            ("encoder_model.onnx", q_encoder),
            ("decoder_model.onnx", q_decoder),
            ("decoder_with_past_model.onnx", q_decoder_past),
        ):
            src_file = raw_dir / src_name
            if not src_file.is_file():
                raise RuntimeError(f"Expected ONNX file missing: {src_file}")
            print(f"  quantizing {src_name} ({_dir_size_mb(src_file):.1f} MB) ...")
            quantize_dynamic(
                model_input=str(src_file),
                model_output=str(dst_path),
                per_channel=False,
                weight_type=QuantType.QUInt8,
            )
            print(f"  -> {dst_path.name} ({_dir_size_mb(dst_path):.1f} MB)")

        print("[3/4] Merging quantized decoder + decoder_with_past ...")
        merged_decoder = onnx_out / "decoder_model_merged_quantized.onnx"
        merge_decoders(
            decoder=str(q_decoder),
            decoder_with_past=str(q_decoder_past),
            save_path=str(merged_decoder),
            strict=False,
        )
        print(f"  -> {merged_decoder.name} ({_dir_size_mb(merged_decoder):.1f} MB)")

        print("[4/4] Writing config and fast tokenizer (with tokenizer.json) ...")
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        for extra_name in ("generation_config.json", META_FILENAME):
            extra_src = work_src / extra_name
            if extra_src.is_file():
                shutil.copy2(extra_src, out_dir / extra_name)

        # Save fast tokenizer so Transformers.js gets tokenizer.json.
        tok = AutoTokenizer.from_pretrained(str(work_src), use_fast=True)
        tok.save_pretrained(str(out_dir))

        for fname in TOKENIZER_FILES:
            if not (out_dir / fname).is_file() and (work_src / fname).is_file():
                shutil.copy2(work_src / fname, out_dir / fname)

        if not (out_dir / "tokenizer.json").is_file():
            raise RuntimeError("Failed to generate tokenizer.json required by Transformers.js.")

    total_mb = sum(
        _dir_size_mb(p) for p in out_dir.rglob("*") if p.is_file()
    )
    print(f"\nDone! Web ONNX bundle written to {out_dir} ({total_mb:.1f} MB total)")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(out_dir)}  ({_dir_size_mb(p):.2f} MB)")
    return out_dir


def upload_to_hf(out_dir: Path, repo_id: str, card_path: Path | None) -> None:
    api = HfApi()
    print(f"\nUploading {out_dir} -> https://huggingface.co/{repo_id} ...")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload quantized ONNX model for OpenQuil browser inference",
    )
    if card_path and card_path.is_file():
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add OpenQuil v8 ONNX model card",
        )
    print(f"Uploaded: https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export T5 to quantized ONNX for Transformers.js.")
    parser.add_argument("--model-dir", default="models/paraphraser-v8")
    parser.add_argument("--out-dir", default="models/paraphraser-v8-onnx-web")
    parser.add_argument("--opset", type=int, default=14)
    parser.add_argument("--upload-repo", default=None, help="Optional HF repo id, e.g. powerkick/openquil-paraphraser-v8-onnx")
    parser.add_argument("--card", default=None, help="Optional model card markdown path to upload as README.md")
    args = parser.parse_args()

    out_dir = export_web_onnx(Path(args.model_dir), Path(args.out_dir), opset=args.opset)
    if args.upload_repo:
        card = Path(args.card) if args.card else None
        upload_to_hf(out_dir, args.upload_repo, card)


if __name__ == "__main__":
    main()
