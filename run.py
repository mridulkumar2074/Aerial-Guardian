"""
CLI entry point for the Aerial Guardian pipeline.

Usage
-----
# Process one sequence (auto-selects first in dataset):
  python run.py --seq uav0000086_00000_v --dataset ../VisDrone2019-MOT-val

# Process all sequences:
  python run.py --all --dataset ../VisDrone2019-MOT-val

# Quick smoke test (first 100 frames):
  python run.py --seq uav0000086_00000_v --dataset ../VisDrone2019-MOT-val --max_frames 100
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pipeline import Pipeline


def parse_args():
    p = argparse.ArgumentParser(description="Aerial Guardian – drone person tracker")
    p.add_argument("--dataset",    default="../VisDrone2019-MOT-val", help="Path to VisDrone val root")
    p.add_argument("--seq",        default=None, help="Single sequence name (e.g. uav0000086_00000_v)")
    p.add_argument("--all",        action="store_true", help="Process all sequences")
    p.add_argument("--output_dir", default="outputs", help="Output video directory")
    p.add_argument("--max_frames", type=int, default=None, help="Limit frames per sequence")
    p.add_argument("--fps_out",    type=float, default=15.0, help="Output video FPS")
    p.add_argument("--model",      default="yolov8n.pt", help="YOLO weights path or name")
    p.add_argument("--conf",       type=float, default=0.25, help="Detection confidence threshold")
    p.add_argument("--tile",       type=int,   default=640,  help="SAHI tile size")
    p.add_argument("--no_ego",     action="store_true", help="Disable ego-motion compensation")
    p.add_argument("--no_full",    action="store_true", help="Skip full-frame inference pass")
    p.add_argument("--device",     default="cpu", help="Inference device: cpu or cuda:0")
    return p.parse_args()


def build_pipeline(args) -> Pipeline:
    return Pipeline(
        model_path=args.model,
        conf_thresh=args.conf,
        tile_size=args.tile,
        full_pass=not args.no_full,
        use_ego=not args.no_ego,
        device=args.device,
    )


def run_single(pipeline, seq_dir: Path, out_dir: Path, args) -> dict:
    name = seq_dir.name
    out_path = out_dir / f"{name}_tracked.mp4"
    print(f"\n▶ {name}  →  {out_path}")
    t0 = time.perf_counter()
    stats = pipeline.run_sequence(
        seq_dir, out_path,
        max_frames=args.max_frames,
        fps_out=args.fps_out,
    )
    elapsed = time.perf_counter() - t0
    print(f"  ✓ done in {elapsed:.1f}s | "
          f"pipeline FPS={stats['fps']:.2f} | "
          f"det={stats['t_det_ms']:.1f}ms "
          f"ego={stats['t_ego_ms']:.1f}ms "
          f"track={stats['t_track_ms']:.1f}ms")
    return stats


def main():
    args = parse_args()
    dataset = Path(args.dataset)
    seq_root = dataset / "sequences"
    out_dir  = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not seq_root.exists():
        sys.exit(f"ERROR: sequences directory not found: {seq_root}")

    pipeline = build_pipeline(args)

    if args.all:
        seqs = sorted(seq_root.iterdir())
        print(f"Processing {len(seqs)} sequences …")
        all_stats = []
        for seq in seqs:
            if seq.is_dir():
                stats = run_single(pipeline, seq, out_dir, args)
                all_stats.append(stats)
        if all_stats:
            avg_fps = sum(s["fps"] for s in all_stats) / len(all_stats)
            print(f"\nMean pipeline FPS across all sequences: {avg_fps:.2f}")
    else:
        name = args.seq
        if name is None:
            seqs = sorted(seq_root.iterdir())
            if not seqs:
                sys.exit("No sequences found.")
            name = seqs[0].name
            print(f"No --seq specified; defaulting to: {name}")
        seq_dir = seq_root / name
        if not seq_dir.exists():
            sys.exit(f"Sequence not found: {seq_dir}")
        run_single(pipeline, seq_dir, out_dir, args)


if __name__ == "__main__":
    main()
