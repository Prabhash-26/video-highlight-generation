"""
CLI Entry Point — Video Highlight Generator
Author: Prabhash S

Usage:
    python highlight.py --video match.mp4 --query "player scores a goal" --top_k 5
"""

import argparse
from pipeline.highlight_generator import HighlightGenerator


def main():
    parser = argparse.ArgumentParser(description="Query-Based Video Highlight Generator")
    parser.add_argument("--video",  required=True, help="Path to input video")
    parser.add_argument("--query",  required=True, help="Natural language query")
    parser.add_argument("--top_k",  type=int, default=5)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--output", default="outputs/")
    args = parser.parse_args()

    generator  = HighlightGenerator(window_size=args.window, stride=args.stride)
    highlights = generator.extract(args.video, args.query, args.top_k)

    print(f"\n{'='*55}")
    print(f"  TOP {len(highlights)} HIGHLIGHTS for: '{args.query}'")
    print(f"{'='*55}")
    for h in highlights:
        print(f"  #{h.rank:02d} | {h.start:6.1f}s–{h.end:6.1f}s | "
              f"Score: {h.score:.3f} | {h.scoreboard}")
        h.save(f"{args.output}/highlight_{h.rank:02d}.mp4")


if __name__ == "__main__":
    main()
