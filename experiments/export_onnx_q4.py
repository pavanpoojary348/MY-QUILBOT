"""Export and 4-bit (MatMulNBits) quantize a T5 model for Transformers.js (`dtype: "q4"`).

Strictly CPU-only (disables CUDA before importing torch / onnxruntime) so laptop GPUs stay idle.
Applies MatMulNBitsQuantizer BEFORE merging decoders, and optionally also applies INT8
dynamic quantization to Gather embeddings if --quantize-embeddings is passed (keeps size tiny).

Usage:
  backend\\.venv\\Scripts\\python.exe experiments\\export_onnx_q4.py ^
      --model-dir models/paraphraser-v7 ^
      --out-dir models/paraphraser-v7-onnx-q4
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ORT_TENSORRT_UNAVAILABLE"] = "1"

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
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


def _size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def _quantize_q4(src: Path, dst: Path, block_size: int = 32, quant_gather: bool = True) -> None:
    with tempfile.TemporaryDirectory(prefix="openquil_q4_step_") as step_tmp:
        intermediate = Path(step_tmp) / "gather_q8.onnx" if quant_gather else src
        if quant_gather:
            # Compress the huge 32k vocab Gather embedding matrix to QUInt8 first.
            quantize_dynamic(
                model_input=str(src),
                model_output=str(intermediate),
                op_types_to_quantize=["Gather"],
                per_channel=False,
                weight_type=QuantType.QUInt8,
            )
        quant = MatMulNBitsQuantizer(
            str(intermediate),
            block_size=block_size,
            is_symmetric=True,
            accuracy_level=4,
        )
        quant.process()
        quant.model.save_model_to_file(str(dst), use_external_data_format=False)


def export_q4(
    model_dir: Path,
    out_dir: Path,
    opset: int = 14,
    block_size: int = 32,
    quant_gather: bool = True,
) -> None:
    if not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_out = out_dir / "onnx"
    onnx_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="openquil_q4_") as tmp:
        tmp_path = Path(tmp)
        work_src = model_dir
        if _needs_ascii_copy(model_dir):
            work_src = tmp_path / "src_model"
            shutil.copytree(model_dir, work_src)

        raw_dir = tmp_path / "raw_onnx"
        raw_dir.mkdir(parents=True, exist_ok=True)

        cfg_path = work_src / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["use_cache"] = True
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        print(f"[1/4] Exporting FP32 ONNX (CPU-only, opset={opset}) from {model_dir} ...")
        main_export(
            model_name_or_path=str(work_src),
            output=raw_dir,
            task="text2text-generation-with-past",
            device="cpu",
            opset=opset,
            no_post_process=True,
        )

        print(f"[2/4] Quantizing to Q4 MatMulNBits (block={block_size}, quant_gather={quant_gather}) ...")
        q_encoder = onnx_out / "encoder_model_q4.onnx"
        q_decoder = tmp_path / "decoder_model_q4.onnx"
        q_decoder_past = tmp_path / "decoder_with_past_model_q4.onnx"

        for src_name, dst_path in (
            ("encoder_model.onnx", q_encoder),
            ("decoder_model.onnx", q_decoder),
            ("decoder_with_past_model.onnx", q_decoder_past),
        ):
            src_file = raw_dir / src_name
            print(f"  {src_name} ({_size_mb(src_file):.1f} MB) ...")
            _quantize_q4(src_file, dst_path, block_size=block_size, quant_gather=quant_gather)
            print(f"  -> {dst_path.name} ({_size_mb(dst_path):.1f} MB)")

        print("[3/4] Merging Q4 decoder + decoder_with_past ...")
        merged = onnx_out / "decoder_model_merged_q4.onnx"
        merge_decoders(
            decoder=str(q_decoder),
            decoder_with_past=str(q_decoder_past),
            save_path=str(merged),
            strict=False,
        )
        print(f"  -> {merged.name} ({_size_mb(merged):.1f} MB)")

        print("[4/4] Writing config and fast tokenizer ...")
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        for extra_name in ("generation_config.json", META_FILENAME):
            extra_src = work_src / extra_name
            if extra_src.is_file():
                shutil.copy2(extra_src, out_dir / extra_name)

        tok = AutoTokenizer.from_pretrained(str(work_src), use_fast=True)
        tok.save_pretrained(str(out_dir))
        for fname in TOKENIZER_FILES:
            if not (out_dir / fname).is_file() and (work_src / fname).is_file():
                shutil.copy2(work_src / fname, out_dir / fname)

    total_mb = sum(_size_mb(p) for p in out_dir.rglob("*") if p.is_file())
    print(f"\nDone! Q4 ONNX bundle written to {out_dir} ({total_mb:.1f} MB total)")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(out_dir)}  ({_size_mb(p):.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export T5 to Q4 MatMulNBits ONNX.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--opset", type=int, default=14)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--no-quant-gather", action="store_true")
    args = parser.parse_args()
    export_q4(
        Path(args.model_dir),
        Path(args.out_dir),
        opset=args.opset,
        block_size=args.block_size,
        quant_gather=not args.no_quant_gather,
    )


if __name__ == "__main__":
    main()
