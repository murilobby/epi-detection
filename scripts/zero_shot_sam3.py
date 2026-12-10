"""Detecta as 4 classes com o SAM 3 sem treino, pedindo cada classe por texto, e grava as caixas.

O codificador da imagem roda uma vez por imagem e é reaproveitado por todos os pedidos. Na
validação, roda todos os pedidos de `configs/sam3_prompts.yaml`; no teste, só os escolhidos na
validação (`--chosen`). As caixas saem normalizadas, com confiança mínima de 0,01, para o mAP.
A execução pode ser interrompida e retomada.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from PIL import Image
from transformers import Sam3Model, Sam3Processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sh17_epi"))
    parser.add_argument("--prompts", type=Path, default=Path("configs/sam3_prompts.yaml"))
    parser.add_argument("--chosen", type=Path, default=None, help="JSON com o pedido escolhido para cada classe")
    parser.add_argument("--out", type=Path, default=Path("runs/sam3/zero_shot"))
    parser.add_argument("--model", default="facebook/sam3")
    parser.add_argument("--min-score", type=float, default=0.01)
    parser.add_argument("--classes", nargs="+", default=None, help="só estas classes (padrão: todas)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pause", type=float, default=0.0,
                        help="segundos de espera entre imagens, para a GPU esfriar em rodadas longas")
    return parser.parse_args()


def load_prompts(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.chosen:
        chosen = json.loads(args.chosen.read_text(encoding="utf-8"))["prompts"]
        prompts = list(chosen.items())
    else:
        config = yaml.safe_load(args.prompts.read_text(encoding="utf-8"))
        prompts = [(class_name, prompt) for class_name, items in config.items() for prompt in items]
    unknown = set(args.classes or []) - {c for c, _ in prompts}
    if unknown:
        raise SystemExit(f"classes sem pedido: {sorted(unknown)}")
    return [(c, p) for c, p in prompts if args.classes is None or c in args.classes]


def encode_prompts(model: Sam3Model, processor: Sam3Processor, prompts: list[tuple[str, str]]) -> list[dict]:
    encoded = []
    for class_name, prompt in prompts:
        text = processor(text=prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            # Nesta versão do transformers, o forward lê `.pooler_output` do objeto inteiro (não do tensor).
            embeds = model.get_text_features(**text)
        encoded.append({"class_name": class_name, "prompt": prompt, "text_embeds": embeds,
                        "attention_mask": text["attention_mask"]})
    return encoded


def detect(model: Sam3Model, processor: Sam3Processor, image: Image.Image, prompts: list[dict],
           min_score: float) -> tuple[list[dict], float]:
    width, height = image.size
    inputs = processor(images=image, return_tensors="pt").to(model.device)
    rows = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        vision = model.get_vision_features(pixel_values=inputs["pixel_values"])
        for prompt in prompts:
            outputs = model(vision_embeds=vision, text_embeds=prompt["text_embeds"],
                            attention_mask=prompt["attention_mask"])
            result = processor.post_process_object_detection(outputs, threshold=min_score,
                                                             target_sizes=[(height, width)])[0]
            for score, box in zip(result["scores"].float().cpu().tolist(), result["boxes"].float().cpu().tolist()):
                rows.append({"class_name": prompt["class_name"], "prompt": prompt["prompt"], "conf": score,
                             "x0": box[0] / width, "y0": box[1] / height, "x1": box[2] / width, "y1": box[3] / height})
    torch.cuda.synchronize()
    return rows, time.perf_counter() - start


def main() -> None:
    args = parse_args()
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    model = Sam3Model.from_pretrained(args.model).to("cuda").eval()
    processor = Sam3Processor.from_pretrained(args.model)
    prompts = encode_prompts(model, processor, load_prompts(args))
    print("pedidos:", [(p["class_name"], p["prompt"]) for p in prompts])

    table, timing = out / "predictions.csv", out / "timing.csv"
    done = set(pd.read_csv(timing, usecols=["stem"])["stem"]) if timing.exists() else set()
    stems = [Path(line).stem for line in (args.dataset / f"{args.split}.txt").read_text().split()][: args.limit]
    remaining = [s for s in stems if s not in done]
    torch.cuda.reset_peak_memory_stats()
    for count, stem in enumerate(remaining, start=1):
        image = Image.open(args.dataset / "images" / f"{stem}.jpg").convert("RGB")
        rows, seconds = detect(model, processor, image, prompts, args.min_score)
        if rows:
            pd.DataFrame(rows).assign(stem=stem).to_csv(table, mode="a", header=not table.exists(), index=False,
                                                        lineterminator="\n")
        pd.DataFrame([{"stem": stem, "prompts": len(prompts), "seconds": seconds}]).to_csv(
            timing, mode="a", header=not timing.exists(), index=False, lineterminator="\n")
        if count % 100 == 0 or count == len(remaining):
            print(f"  {count}/{len(remaining)}", flush=True)
        time.sleep(args.pause)
    print(f"pico de VRAM: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
