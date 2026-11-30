"""Validate a Sparrow draft config for use by the SpecForge launcher."""

from __future__ import annotations

import argparse

try:
    from Dflash_sparrow.config import load_sparrow_config
    from Dflash_sparrow.feature_layout import SPARROW_VARIANTS
except ModuleNotFoundError:
    from src.Dflash_sparrow.config import load_sparrow_config
    from src.Dflash_sparrow.feature_layout import SPARROW_VARIANTS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-size", required=True, choices=("3b", "7b"))
    parser.add_argument("--target-layer-ids")
    parser.add_argument("--draft-depth", type=int)
    parser.add_argument("--print-variant", action="store_true")
    args = parser.parse_args(argv)

    config, _layout = load_sparrow_config(
        args.config,
        model_size=args.model_size,
        target_layer_ids=args.target_layer_ids,
        draft_depth=args.draft_depth,
    )
    if args.print_variant:
        method = config["dflash_config"]
        variant = SPARROW_VARIANTS[method["projector_type"]]
        print(f"sparrow-{variant}-d{config['num_hidden_layers']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
