"""Shared selector CLI and cache isolation for cloud and direct entrypoints."""
import os


def add_task_arguments(parser):
    parser.add_argument("--task_selector", choices=["kl_dro", "cvar_kde"], default=os.environ.get("METAGAMEBO_TASK_SELECTOR", "kl_dro"))
    parser.add_argument("--t_start", type=float, default=float(os.environ.get("METAGAMEBO_T_START", 2.0)))
    parser.add_argument("--t_end", type=float, default=float(os.environ.get("METAGAMEBO_T_END", 0.25)))


def configure(args, output):
    import math
    if not all(math.isfinite(v) and v > 0 for v in (args.t_start, args.t_end)):
        raise ValueError("temperatures must be positive and finite")
    os.environ["METAGAMEBO_TASK_SELECTOR"] = args.task_selector
    os.environ["METAGAMEBO_T_START"] = str(args.t_start)
    os.environ["METAGAMEBO_T_END"] = str(args.t_end)
    tag = f"{args.task_selector}_T{args.t_start:g}_{args.t_end:g}_v1"
    output = output if output.name == tag else output / tag
    os.environ["METAGAMEBO_RESULTS"] = str(output.resolve())
    output.mkdir(parents=True, exist_ok=True)
    return output
