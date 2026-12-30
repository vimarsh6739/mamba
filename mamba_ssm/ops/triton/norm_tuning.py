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
    def keep(cfg):
        m = cfg.kwargs["BLOCK_M"]
        if m == 1:
            return True
        if rows % m:
            return False
        # With immutable input loads scheduled per reverse row, a wide
        # block can work on eight rows without holding all eight live.
        # Keep the extra warps for wide vectors, where they pay off.
        if m == 8 and cfg.num_warps >= 8:
            return width <= 2048 and (cfg.num_warps == 8 or width == 2048)
        return m * width <= 8192

    return [cfg for cfg in configs if keep(cfg)]
