from __future__ import annotations

import argparse
from pathlib import Path

from .core import display_name, get_mic_list, resolve_mic, run_matcher

DEFAULT_MASTER = "Master_Microphone_Frequency_Data.csv"


def _cmd_list(args):
    mics = get_mic_list(args.master_csv)
    mics = sorted(mics, key=lambda m: (str(m[0]).lower(), str(m[1]).lower()))
    limit = args.limit if args.limit and args.limit > 0 else len(mics)
    for mic in mics[:limit]:
        print(f"{display_name(mic)} | {mic[2]}")
    print(f"Total mics: {len(mics)}")
    return 0


def _cmd_match(args):
    mics = get_mic_list(args.master_csv)
    src = resolve_mic(args.source, mics)
    tgt = resolve_mic(args.target, mics)

    result = run_matcher(
        src_tuple=src,
        tgt_tuple=tgt,
        master_csv=args.master_csv,
        out_dir=args.out,
        show_plot=args.plot,
    )

    print("Match complete")
    print(f"Source: {display_name(src)} ({src[2]})")
    print(f"Target: {display_name(tgt)} ({tgt[2]})")
    print(f"EFX: {result['efx_path']}")
    print(f"CHN: {result['chn_path']}")
    if result["plot_path"]:
        print(f"Plot: {result['plot_path']}")
    return 0


def _cmd_demo(args):
    mics = get_mic_list(args.master_csv)
    src = resolve_mic("5cbe99d00cb5fc4ef8459c14", mics)
    tgt = resolve_mic("5cbe953b0cb5fcdb98459be8", mics)
    result = run_matcher(src, tgt, master_csv=args.master_csv, out_dir=args.out, show_plot=True)
    print("Demo complete")
    print(f"EFX: {result['efx_path']}")
    print(f"CHN: {result['chn_path']}")
    print(f"Plot: {result['plot_path']}")
    return 0


def _cmd_gui(args):
    import mic_matcher_gui as gui

    gui.MASTER_CSV = args.master_csv
    app = gui.MicMatcherGUI()
    app.geometry("1020x620")
    app.mainloop()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="atk-frequencycurves",
        description="Mic frequency curve matching tools for ATK_FrequencyCurves.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    list_cmd = sub.add_parser("list", help="List available microphones from the master CSV.")
    list_cmd.add_argument("--master-csv", default=DEFAULT_MASTER, help="Path to Master_Microphone_Frequency_Data.csv")
    list_cmd.add_argument("--limit", type=int, default=30, help="Max rows to print (0 = all)")
    list_cmd.set_defaults(func=_cmd_list)

    match_cmd = sub.add_parser("match", help="Generate .efx/.chn from a source and target mic.")
    match_cmd.add_argument("--source", required=True, help="Source mic name or S3 ID")
    match_cmd.add_argument("--target", required=True, help="Target mic name or S3 ID")
    match_cmd.add_argument("--master-csv", default=DEFAULT_MASTER, help="Path to Master_Microphone_Frequency_Data.csv")
    match_cmd.add_argument("--out", default="out", help="Output directory (default: ./out)")
    match_cmd.add_argument("--plot", action="store_true", help="Also write a PNG comparison plot")
    match_cmd.set_defaults(func=_cmd_match)

    demo_cmd = sub.add_parser("demo", help="Run a known demo pair and write outputs.")
    demo_cmd.add_argument("--master-csv", default=DEFAULT_MASTER, help="Path to Master_Microphone_Frequency_Data.csv")
    demo_cmd.add_argument("--out", default="out/demo", help="Output directory (default: ./out/demo)")
    demo_cmd.set_defaults(func=_cmd_demo)

    gui_cmd = sub.add_parser("gui", help="Launch the existing Tkinter GUI.")
    gui_cmd.add_argument("--master-csv", default=DEFAULT_MASTER, help="Path to Master_Microphone_Frequency_Data.csv")
    gui_cmd.set_defaults(func=_cmd_gui)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    master = Path(getattr(args, "master_csv", DEFAULT_MASTER))
    if hasattr(args, "master_csv") and not master.exists():
        parser.error(f"Master CSV not found: {master}")
    return args.func(args)
