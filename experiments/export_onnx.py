"""Export and optionally INT8-quantize a fine-tuned T5 model to ONNX for fast CPU inference.

Requires:
  pip install "optimum[onnxruntime]"

Usage:
  python experiments/export_onnx.py --model-dir models/paraphraser-v7 --quantize
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from v7_utils import META_FILENAME  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MY-QUILBOT T5 model to ONNX.")
    parser.add_argument("--model-dir", required=True, help="Directory with saved T5 model + tokenizer.")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to <model-dir>-onnx).")
    parser.add_argument("--quantize", action="store_true", help="Apply dynamic INT8 quantization for smaller/faster CPU serving.")
    args = parser.parse_args()

    try:
        from optimum.onnxruntime import ORTModelForSeq2SeqLM, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing optional dependency. Install with:\n"
            '  pip install "optimum[onnxruntime]"'
        ) from exc

    src = Path(args.model_dir)
    out = Path(args.out_dir) if args.out_dir else src.parent / f"{src.name}-onnx"
    out.mkdir(parents=True, exist_ok=True)

    print(f"Exporting {src} -> {out} ...")
    model = ORTModelForSeq2SeqLM.from_pretrained(str(src), export=True)
    tokenizer = AutoTokenizer.from_pretrained(str(src))
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))

    meta_src = src / META_FILENAME
    if meta_src.is_file():
        shutil.copy2(meta_src, out / META_FILENAME)

    if args.quantize:
        print("Applying dynamic INT8 quantization ...")
        q_cfg = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
        for onnx_file in sorted(out.glob("*.onnx")):
            if onnx_file.stem.endswith("_quantized"):
                continue
            quantizer = ORTQuantizer.from_pretrained(str(out), file_name=onnx_file.name)
            quantizer.quantize(save_dir=str(out), quantization_config=q_cfg)
        print("Quantized ONNX artifacts written to", out)

    print(f"\nDone. ONNX model saved to {out}")


if __name__ == "__main__":
    main()
