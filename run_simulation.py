#!/usr/bin/env python3
"""Run or resume one configured simulation."""

from __future__ import annotations

import argparse
from pathlib import Path

from shared_coordinate_dynamics.config import load_config, resolve_output_directory
from shared_coordinate_dynamics.simulation import resume, run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--additional-steps", type=int)
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    config = load_config(config_path)
    if (args.resume_from is None) != (args.additional_steps is None):
        parser.error("--resume-from and --additional-steps must be used together")
    if args.resume_from is not None:
        resume(config, config_path, args.resume_from, args.additional_steps)
        return
    output = resolve_output_directory(config_path, config, args.output_dir)
    run(config, config_path, output)


if __name__ == "__main__":
    main()
