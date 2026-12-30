def prune_norm_tiles(configs, named_args, **kwargs):
    """Unroll only complete rows and bound the live tile in the reverse."""
    args = {**named_args, **kwargs}
    rows, width = args["M"], args["BLOCK_N"]
    if args["DETERMINISTIC"]:
        # Pick the same tree with or without a recomputed output. The
        # environment can change after the autotuner was constructed.
        warps = min(max(width // 256, 1), 8)
        single = [cfg for cfg in configs if cfg.kwargs["BLOCK_M"] == 1]
        return [min(single, key=lambda cfg: abs(cfg.num_warps - warps))]
    if args.get("HAS_DROPOUT"):
        # Avoid replicating the random-number generator in an unrolled tile.
        return [cfg for cfg in configs if cfg.kwargs["BLOCK_M"] == 1]
    # Always retain the original one-row path for odd lengths or wide rows.
    return [
        cfg for cfg in configs
        if (m := cfg.kwargs["BLOCK_M"]) == 1 or (rows % m == 0 and m * width <= 8192)
    ]
