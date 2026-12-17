"""Compare eager decode with a selected fusion combination on one node."""

import argparse

from bench_local_decode import add_local_options, run_local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_local_options(parser, rounds=5)
    parser.add_argument("--moe-backend", choices=("eager", "fused"), default="fused")
    parser.add_argument("--attn-backend", choices=("eager", "fused"), default="fused")
    parser.add_argument("--hc-backend", choices=("eager", "fused"), default="eager")
    args = parser.parse_args()
    fused = "+".join(
        name for name, option in (
            ("megakernel", args.moe_backend), ("attn", args.attn_backend), ("hc", args.hc_backend),
        ) if option == "fused"
    )
    if not fused:
        parser.error("at least one fused backend must be selected")
    run_local(parser, args, f"eager,{fused}")
    print("E2E_MEGA_DONE", flush=True)


if __name__ == "__main__":
    main()
