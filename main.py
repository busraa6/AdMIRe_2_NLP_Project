"""CLI entry point for the AdMIRe 2 pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import Config, ABLATION_CONFIGS
from src.data.loader import POOLS, load_data, load_pool
from src.data.submission import write_baseline_scores, write_submission
from src.evaluation.metrics import evaluate_predictions, ndcg_at_5, top1_accuracy
from src.models.llm import LLMClient
from src.pipeline.runner import PipelineRunner
from src.pipeline.precompute import load_llm_outputs, precompute_llm_outputs, save_llm_outputs
from src.pipeline.baseline import rank_baseline_batch, score_baseline_batch
from src.pipeline.embedding_cache import (
    get_paraphrase_cache_dir,
    get_split_cache_dir,
    load_or_compute_text_embeddings,
    load_or_compute_split_embeddings,
)
from src.pipeline.context import generate_context
from src.pipeline.sense import (
    classify_sense,
    classify_sense_baseline,
    classify_sense_single_step,
    get_sense_prompt_schemas,
)
from tqdm import tqdm


def _apply_model_overrides(args, config: Config) -> None:
    """Apply optional CLI overrides for model config."""
    if hasattr(args, "batch_size") and args.batch_size is not None:
        config.model.batch_size = args.batch_size


def _load_or_generate_paraphrase_texts(
    items,
    config: Config,
    precomputed_path: str | None = None,
) -> tuple[list[str], str]:
    """Return paraphrase texts from precomputed TSV or by calling the LLM."""
    precomputed = None
    if precomputed_path:
        pre_path = Path(precomputed_path)
        if pre_path.exists():
            precomputed = load_llm_outputs(pre_path)
            print(f"Loaded {len(precomputed)} precomputed LLM outputs")

    llm = None
    if precomputed is None:
        llm = LLMClient(config.model)

    context_texts = []
    for item in tqdm(items, desc=f"Paraphrases {items[0].language}/{items[0].split}"):
        key = (item.compound, item.sentence)
        if precomputed and key in precomputed:
            context_texts.append(precomputed[key]["paraphrase"])
            continue

        if config.pipeline.sense_mode == "single_step":
            sense = classify_sense_single_step(item.compound, item.sentence, llm, item.language)
        else:
            sense = classify_sense(item.compound, item.sentence, llm, item.language)
        context_texts.append(
            generate_context(
                item.compound,
                item.sentence,
                sense,
                llm,
                config.pipeline.paraphrase_mode,
                item.language,
            )
        )
    return context_texts, "precomputed" if precomputed is not None else "llm"


def cmd_baseline(args):
    """Run Phase 0 baseline on a split."""
    config = Config.from_yaml(args.config)
    _apply_model_overrides(args, config)
    config.pipeline = ABLATION_CONFIGS["baseline"]
    if args.alpha is not None:
        config.pipeline.alpha = args.alpha
    if args.query_mode is not None:
        config.pipeline.baseline_query_mode = args.query_mode
    if args.sense_mode is not None:
        config.pipeline.sense_mode = args.sense_mode
    if args.paraphrase_mode is not None:
        config.pipeline.paraphrase_mode = args.paraphrase_mode
    items = load_data(args.language, args.split, config.data)
    print(f"Loaded {len(items)} items for {args.language}/{args.split}")
    print(f"Alpha: {config.pipeline.alpha}")
    print(f"Query mode: {config.pipeline.baseline_query_mode}")

    runner = PipelineRunner(config)
    sentence_embs, compound_embs, caption_embs, image_embs, source = load_or_compute_split_embeddings(
        items,
        args.language,
        args.split,
        runner.encoder,
        config.model,
    )
    print(f"Embedding cache: {source}")
    query_embs = sentence_embs

    if config.pipeline.baseline_query_mode == "paraphrase":
        context_texts, text_source = _load_or_generate_paraphrase_texts(
            items,
            config,
            precomputed_path=args.precomputed,
        )
        print(f"Paraphrase texts: {text_source}")

        cache_dir = get_paraphrase_cache_dir(args.language, args.split, config.model)
        query_embs, paraphrase_cache_source = load_or_compute_text_embeddings(
            context_texts,
            cache_dir,
            "paraphrase",
            runner.encoder,
            config.model,
            extra_meta={
                "query_mode": "paraphrase",
                "sense_mode": config.pipeline.sense_mode,
                "paraphrase_mode": config.pipeline.paraphrase_mode,
            },
        )
        print(f"Paraphrase cache: {paraphrase_cache_source}")

    predictions = rank_baseline_batch(
        items,
        query_embs,
        caption_embs,
        image_embs,
        compound_embs,
        config.pipeline,
    )
    score_rows = score_baseline_batch(
        items,
        query_embs,
        caption_embs,
        image_embs,
        compound_embs,
        config.pipeline,
    )

    # Evaluate if gold labels exist
    golds = [item.expected_order for item in items if item.expected_order]
    preds_with_gold = [p for p, item in zip(predictions, items) if item.expected_order]

    if golds:
        metrics = evaluate_predictions(preds_with_gold, golds)
        print(f"\nResults:")
        print(f"  nDCG@5:         {metrics['ndcg_at_5']:.4f}")
        print(f"  Top-1 accuracy: {metrics['top1_accuracy']:.4f}")
        print(f"  Items:          {metrics['n_items']}")

        literal_pairs = [
            (pred, item.expected_order)
            for pred, item in zip(predictions, items)
            if item.expected_order and item.sentence_type == "literal"
        ]
        idiomatic_pairs = [
            (pred, item.expected_order)
            for pred, item in zip(predictions, items)
            if item.expected_order and item.sentence_type == "idiomatic"
        ]

        if literal_pairs:
            literal_metrics = evaluate_predictions(
                [pred for pred, _ in literal_pairs],
                [gold for _, gold in literal_pairs],
            )
            print(f"\nLiteral-only:")
            print(f"  nDCG@5:         {literal_metrics['ndcg_at_5']:.4f}")
            print(f"  Top-1 accuracy: {literal_metrics['top1_accuracy']:.4f}")
            print(f"  Items:          {literal_metrics['n_items']}")

        if idiomatic_pairs:
            idiomatic_metrics = evaluate_predictions(
                [pred for pred, _ in idiomatic_pairs],
                [gold for _, gold in idiomatic_pairs],
            )
            print(f"\nIdiomatic-only:")
            print(f"  nDCG@5:         {idiomatic_metrics['ndcg_at_5']:.4f}")
            print(f"  Top-1 accuracy: {idiomatic_metrics['top1_accuracy']:.4f}")
            print(f"  Items:          {idiomatic_metrics['n_items']}")

    if args.output:
        write_baseline_scores(score_rows, Path(args.output))
        print(f"Scores written to {args.output}")


def cmd_run(args):
    """Run pipeline with a named ablation config."""
    config = Config.from_yaml(args.config)
    _apply_model_overrides(args, config)
    if args.ablation in ABLATION_CONFIGS:
        config.pipeline = ABLATION_CONFIGS[args.ablation]
        if args.sense_mode is not None:
            config.pipeline.sense_mode = args.sense_mode
        if args.paraphrase_mode is not None:
            config.pipeline.paraphrase_mode = args.paraphrase_mode
        if getattr(args, "alpha", None) is not None:
            config.pipeline.alpha = args.alpha
        if getattr(args, "beta", None) is not None:
            config.pipeline.beta = args.beta
    else:
        print(f"Unknown config: {args.ablation}. Available: {list(ABLATION_CONFIGS)}")
        return

    pool = getattr(args, "pool", None)
    if pool:
        items = load_pool(pool, config.data)
        source_label = f"pool:{pool}"
    else:
        items = load_data(args.language, args.split, config.data)
        source_label = f"{args.language}/{args.split}"
    print(f"Loaded {len(items)} items for {source_label}")
    print(f"Config: {args.ablation}  α={config.pipeline.alpha}  β={config.pipeline.beta}")

    pre_path = Path(args.precomputed) if args.precomputed else None
    runner = PipelineRunner(config, precomputed_path=pre_path)
    predictions = runner.run(
        items,
        desc=f"{args.ablation} {source_label}",
        pool_label=pool,
    )

    golds = [item.expected_order for item in items if item.expected_order]
    preds_with_gold = [p for p, item in zip(predictions, items) if item.expected_order]

    if golds:
        metrics = evaluate_predictions(preds_with_gold, golds)
        print(f"\nResults ({args.ablation}):")
        print(f"  nDCG@5:         {metrics['ndcg_at_5']:.4f}")
        print(f"  Top-1 accuracy: {metrics['top1_accuracy']:.4f}")
        print(f"  Items:          {metrics['n_items']}")

    if args.output:
        write_submission(items, predictions, Path(args.output))
        print(f"Predictions written to {args.output}")


def cmd_evaluate(args):
    """Compute metrics from a prediction TSV vs gold."""
    config = Config.from_yaml(args.config)
    gold_items = load_data(args.language, args.split, config.data)
    pred_items = load_data(args.language, args.split, config.data)

    # If a prediction file is provided, load it instead
    if args.predictions:
        import pandas as pd
        import ast

        df = pd.read_csv(args.predictions, sep="\t", header=0, dtype=str)
        pred_orders = []
        for _, row in df.iterrows():
            order = ast.literal_eval(row["expected_order"])
            pred_orders.append([str(x) for x in order])
    else:
        pred_orders = [item.expected_order for item in pred_items]

    golds = [item.expected_order for item in gold_items if item.expected_order]

    if not golds:
        print("No gold labels available for this split.")
        return

    metrics = evaluate_predictions(pred_orders, golds)
    print(f"Results for {args.language}/{args.split}:")
    print(f"  nDCG@5:         {metrics['ndcg_at_5']:.4f}")
    print(f"  Top-1 accuracy: {metrics['top1_accuracy']:.4f}")
    print(f"  Items:          {metrics['n_items']}")

    # Per-item breakdown
    if args.verbose:
        for i, (pred, gold) in enumerate(zip(pred_orders, golds)):
            n = ndcg_at_5(pred, gold)
            t = top1_accuracy(pred, gold)
            item = gold_items[i]
            print(f"  [{i:3d}] {item.compound:30s} nDCG={n:.3f} top1={t:.0f}")


def _slice_metrics(predictions, items, mask_fn):
    """Compute (nDCG@5, Top-1, n) over the items where mask_fn(item) is True."""
    pairs = [(p, it.expected_order) for p, it in zip(predictions, items) if mask_fn(it) and it.expected_order]
    if not pairs:
        return None
    preds, golds = zip(*pairs)
    m = evaluate_predictions(list(preds), list(golds))
    return {"ndcg_at_5": m["ndcg_at_5"], "top1_accuracy": m["top1_accuracy"], "n_items": m["n_items"]}


def _distractor_acc(predictions, items, mask_fn) -> dict | None:
    """Fraction of items where the predicted rank-5 candidate matches gold rank-5.

    For configs that use Phase 4, this directly measures distractor-detection
    accuracy. For configs that don't, it measures whether the ordering happens
    to place the true distractor at the bottom (a pure similarity signal).
    """
    pairs = [(p, it.expected_order) for p, it in zip(predictions, items)
             if mask_fn(it) and it.expected_order]
    if not pairs:
        return None
    correct = sum(1 for p, g in pairs if p[-1] == g[-1])
    return {"accuracy": correct / len(pairs), "n_items": len(pairs), "correct": correct}


def _sense_slice(items, predicted_senses, mask_fn):
    """Sense classifier accuracy on a slice."""
    pairs = [(p, it.sentence_type) for p, it in zip(predicted_senses, items)
             if mask_fn(it) and it.sentence_type in {"idiomatic", "literal"}]
    if not pairs:
        return None
    preds, golds = zip(*pairs)
    return _sense_metrics(list(preds), list(golds))


def _print_metrics_table(results: dict, items, predictions_by_config: dict) -> None:
    """Print nDCG@5 / Top-1 / Distractor-Acc across Total / EN / PT / Idio / Lit slices."""
    slices = [
        ("Total",     lambda it: True),
        ("EN",        lambda it: it.language == "EN"),
        ("PT",        lambda it: it.language == "PT"),
        ("Idiomatic", lambda it: it.sentence_type == "idiomatic"),
        ("Literal",   lambda it: it.sentence_type == "literal"),
    ]

    for slice_name, mask in slices:
        rows = []
        for name in ABLATION_CONFIGS:
            preds = predictions_by_config[name]
            m = _slice_metrics(preds, items, mask)
            d = _distractor_acc(preds, items, mask)
            if m is None:
                continue
            rows.append((name, m, d))
        if not rows:
            continue
        n = rows[0][1]["n_items"]
        print(f"\n[{slice_name}]  n={n}")
        print(f"  {'Config':<22} {'nDCG@5':>8} {'Top-1':>8} {'DistAcc':>8}")
        print("  " + "-" * 51)
        for name, m, d in rows:
            dist = f"{d['accuracy']:>8.4f}" if d else f"{'-':>8}"
            print(f"  {name:<22} {m['ndcg_at_5']:>8.4f} {m['top1_accuracy']:>8.4f} {dist}")


def _print_sense_block(items, predicted_senses) -> None:
    """Print sense classifier accuracy across Total / EN / PT."""
    slices = [
        ("Total", lambda it: True),
        ("EN",    lambda it: it.language == "EN"),
        ("PT",    lambda it: it.language == "PT"),
    ]
    print("\nSense classifier (Phase 1) — predicted vs gold sentence_type")
    print(f"  {'Slice':<8} {'Acc':>8} {'n':>5} {'FP_idio':>10} {'FN_lit':>10}")
    print("  " + "-" * 44)
    for name, mask in slices:
        m = _sense_slice(items, predicted_senses, mask)
        if m is None:
            print(f"  {name:<8} {'-':>8} {'0':>5}")
            continue
        print(
            f"  {name:<8} {m['accuracy']:>8.4f} {m['n_items']:>5} "
            f"{m['fp_idiomatic']:>10} {m['fn_literal']:>10}"
        )


def cmd_ablation(args):
    """Run all ablation configs and report metrics across language/sense slices."""
    config = Config.from_yaml(args.config)
    _apply_model_overrides(args, config)
    if args.sense_mode is not None:
        config.pipeline.sense_mode = args.sense_mode
    if args.paraphrase_mode is not None:
        config.pipeline.paraphrase_mode = args.paraphrase_mode
    pool = getattr(args, "pool", None)
    if pool:
        items = load_pool(pool, config.data)
        source_label = f"pool:{pool}"
    else:
        items = load_data(args.language, args.split, config.data)
        source_label = f"{args.language}/{args.split}"
    print(f"Loaded {len(items)} items for {source_label}")

    items_with_gold = [item for item in items if item.expected_order]
    if not items_with_gold:
        print("No gold labels — cannot run ablation comparison.")
        return

    pre_path = Path(args.precomputed) if args.precomputed else None
    alpha_override = getattr(args, "alpha", None)
    beta_override = getattr(args, "beta", None)
    predictions_by_config: dict[str, list] = {}
    for name, pcfg in ABLATION_CONFIGS.items():
        config.pipeline = pcfg
        if alpha_override is not None:
            config.pipeline.alpha = alpha_override
        if beta_override is not None:
            config.pipeline.beta = beta_override
        runner = PipelineRunner(config, precomputed_path=pre_path)
        predictions_by_config[name] = runner.run(items_with_gold, desc=name, pool_label=pool)

    # Sense block (uses the precomputed TSV's predicted sense if available)
    if pre_path and pre_path.exists():
        precomputed = load_llm_outputs(pre_path)
        predicted_senses = [
            precomputed.get((it.compound, it.sentence), {}).get("sense").sense
            if precomputed.get((it.compound, it.sentence)) else "idiomatic"
            for it in items_with_gold
        ]
        _print_sense_block(items_with_gold, predicted_senses)

    _print_metrics_table(ABLATION_CONFIGS, items_with_gold, predictions_by_config)


def cmd_precompute(args):
    """Precompute LLM outputs (Phases 1-2) and save to readable TSV."""
    config = Config.from_yaml(args.config)
    if args.paraphrase_mode is not None:
        config.pipeline.paraphrase_mode = args.paraphrase_mode
    if args.sense_mode is not None:
        config.pipeline.sense_mode = args.sense_mode
    pool = getattr(args, "pool", None)
    if pool:
        items = load_pool(pool, config.data)
        source_label = f"pool:{pool}"
    else:
        items = load_data(args.language, args.split, config.data)
        source_label = f"{args.language}/{args.split}"
    print(f"Loaded {len(items)} items for {source_label}")

    llm = LLMClient(config.model)
    df = precompute_llm_outputs(
        items,
        llm,
        desc=f"Precompute {source_label}",
        paraphrase_mode=config.pipeline.paraphrase_mode,
        sense_mode=config.pipeline.sense_mode,
    )

    out = Path(args.output)
    save_llm_outputs(df, out)
    print(f"\nSaved to {out}")
    print(f"Columns: {list(df.columns)}")
    print(df[["compound", "sense", "paraphrase"]].to_string(index=False))


def cmd_submit(args):
    """Generate submission TSVs for all test languages."""
    config = Config.from_yaml(args.config)
    _apply_model_overrides(args, config)
    if args.ablation in ABLATION_CONFIGS:
        config.pipeline = ABLATION_CONFIGS[args.ablation]
        if args.sense_mode is not None:
            config.pipeline.sense_mode = args.sense_mode
        if args.paraphrase_mode is not None:
            config.pipeline.paraphrase_mode = args.paraphrase_mode

    languages = config.data.test_languages()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating submissions for {len(languages)} languages with config: {args.ablation}")

    for lang in languages:
        items = load_data(lang, "test", config.data)
        runner = PipelineRunner(config)
        predictions = runner.run(items, desc=lang)
        out_path = output_dir / f"submission_{lang}.tsv"
        write_submission(items, predictions, out_path)
        print(f"  {lang}: {len(items)} items → {out_path}")

    print(f"\nAll submissions written to {output_dir}/")


def cmd_cache_embeddings(args):
    """Precompute and persist SigLIP embeddings for one or more splits."""
    config = Config.from_yaml(args.config)
    _apply_model_overrides(args, config)
    runner = PipelineRunner(config)

    if args.all:
        targets = [
            ("EN", "train"),
            ("EN", "dev"),
            ("EN", "test"),
            ("EN", "xeval"),
            ("PT", "train"),
            ("PT", "dev"),
            ("PT", "test"),
            ("PT", "xeval"),
        ]
        targets.extend((lang, "test") for lang in config.data.test_languages())
    elif args.language == "ALL":
        if args.split == "test":
            targets = [(lang, "test") for lang in config.data.test_languages()]
        else:
            targets = [("EN", args.split), ("PT", args.split)]
    else:
        targets = [(args.language, args.split)]

    print(f"Caching embeddings for {len(targets)} target(s)")
    for language, split in tqdm(targets, desc="Caching splits"):
        items = load_data(language, split, config.data)
        tqdm.write(f"\n{language}/{split}: {len(items)} items")
        _, _, _, _, source = load_or_compute_split_embeddings(
            items,
            language,
            split,
            runner.encoder,
            config.model,
        )
        cache_dir = get_split_cache_dir(language, split, config.model)
        tqdm.write(f"  cache status: {source}")
        tqdm.write(f"  cache dir: {cache_dir}")


def cmd_cache_paraphrase_embeddings(args):
    """Precompute and persist paraphrase-query SigLIP embeddings."""
    config = Config.from_yaml(args.config)
    _apply_model_overrides(args, config)
    if args.sense_mode is not None:
        config.pipeline.sense_mode = args.sense_mode
    if args.paraphrase_mode is not None:
        config.pipeline.paraphrase_mode = args.paraphrase_mode

    items = load_data(args.language, args.split, config.data)
    print(f"Loaded {len(items)} items for {args.language}/{args.split}")

    context_texts, text_source = _load_or_generate_paraphrase_texts(
        items,
        config,
        precomputed_path=args.precomputed,
    )
    print(f"Paraphrase texts: {text_source}")

    runner = PipelineRunner(config)
    cache_dir = get_paraphrase_cache_dir(args.language, args.split, config.model)
    _, cache_source = load_or_compute_text_embeddings(
        context_texts,
        cache_dir,
        "paraphrase",
        runner.encoder,
        config.model,
        extra_meta={
            "query_mode": "paraphrase",
            "sense_mode": config.pipeline.sense_mode,
            "paraphrase_mode": config.pipeline.paraphrase_mode,
        },
    )
    print(f"Paraphrase cache: {cache_source}")
    print(f"Paraphrase cache dir: {cache_dir}")


def _sense_metrics(predictions: list[str], golds: list[str]) -> dict[str, int | float]:
    tp = sum(pred == "idiomatic" and gold == "idiomatic" for pred, gold in zip(predictions, golds))
    tn = sum(pred == "literal" and gold == "literal" for pred, gold in zip(predictions, golds))
    fp = sum(pred == "idiomatic" and gold == "literal" for pred, gold in zip(predictions, golds))
    fn = sum(pred == "literal" and gold == "idiomatic" for pred, gold in zip(predictions, golds))
    n = len(golds)
    return {
        "accuracy": (tp + tn) / n if n else 0.0,
        "n_items": n,
        "tp_idiomatic": tp,
        "tn_literal": tn,
        "fp_idiomatic": fp,
        "fn_literal": fn,
    }


def _print_sense_metrics(title: str, metrics: dict[str, int | float]) -> None:
    print(f"\n{title}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Items:    {metrics['n_items']}")
    print("  Confusion Matrix (gold x pred)")
    print("                idiomatic  literal")
    print(f"    idiomatic   {metrics['tp_idiomatic']:>9} {metrics['fn_literal']:>8}")
    print(f"    literal     {metrics['fp_idiomatic']:>9} {metrics['tn_literal']:>8}")


def _sense_metrics_markdown(
    language: str,
    split: str,
    sense_mode: str,
    prompt_schemas: dict[str, object],
    baseline_metrics: dict[str, int | float],
    advanced_metrics: dict[str, int | float],
) -> str:
    advanced_title = "Advanced Prompt (Single-Step)" if sense_mode == "single_step" else "Advanced Prompt (Two-Step)"
    baseline_prompt = str(prompt_schemas["baseline"]).strip()
    if sense_mode == "single_step":
        advanced_prompt_block = (
            "### Advanced Prompt Schema\n\n"
            "```text\n"
            f"{str(prompt_schemas['advanced']).strip()}\n"
            "```\n\n"
        )
    else:
        advanced_prompt_block = (
            "### Advanced Prompt Schemas\n\n"
            "#### Scaffold\n\n"
            "```text\n"
            f"{str(prompt_schemas['advanced_scaffold']).strip()}\n"
            "```\n\n"
            "#### Decision\n\n"
            "```text\n"
            f"{str(prompt_schemas['advanced_decision']).strip()}\n"
            "```\n\n"
        )

    return f"""## Sense Evaluation

Language: `{language}`
Split: `{split}`
Advanced mode: `{sense_mode}`

### Baseline Prompt Schema

```text
{baseline_prompt}
```

{advanced_prompt_block}

### Baseline Prompt

- Accuracy: `{baseline_metrics["accuracy"]:.4f}`
- Items: `{baseline_metrics["n_items"]}`

| Gold \\ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | {baseline_metrics["tp_idiomatic"]} | {baseline_metrics["fn_literal"]} |
| literal | {baseline_metrics["fp_idiomatic"]} | {baseline_metrics["tn_literal"]} |

### {advanced_title}

- Accuracy: `{advanced_metrics["accuracy"]:.4f}`
- Items: `{advanced_metrics["n_items"]}`

| Gold \\ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | {advanced_metrics["tp_idiomatic"]} | {advanced_metrics["fn_literal"]} |
| literal | {advanced_metrics["fp_idiomatic"]} | {advanced_metrics["tn_literal"]} |
"""
def cmd_evaluate_sense(args):
    """Evaluate sense classification prompts against gold sentence_type."""
    config = Config.from_yaml(args.config)
    items = load_data(args.language, args.split, config.data)
    labeled_items = [item for item in items if item.sentence_type in {"idiomatic", "literal"}]

    if not labeled_items:
        print("No gold sentence_type labels available for this split.")
        return

    llm = LLMClient(config.model)
    golds = [item.sentence_type for item in labeled_items]
    baseline_preds = []
    advanced_preds = []

    for item in tqdm(labeled_items, desc=f"Sense eval {args.language}/{args.split}"):
        baseline_preds.append(classify_sense_baseline(item.compound, item.sentence, llm, item.language))
        if args.sense_mode == "single_step":
            advanced_preds.append(
                classify_sense_single_step(item.compound, item.sentence, llm, item.language).sense
            )
        else:
            advanced_preds.append(classify_sense(item.compound, item.sentence, llm, item.language).sense)

    baseline_metrics = _sense_metrics(baseline_preds, golds)
    advanced_metrics = _sense_metrics(advanced_preds, golds)
    prompt_schemas = get_sense_prompt_schemas(args.language, args.sense_mode)

    _print_sense_metrics("Baseline Prompt", baseline_metrics)
    advanced_title = (
        "Advanced Prompt (Single-Step)"
        if args.sense_mode == "single_step"
        else "Advanced Prompt (Two-Step)"
    )
    _print_sense_metrics(advanced_title, advanced_metrics)

    if args.verbose:
        print("\nPer-item predictions")
        for item, gold, base_pred, adv_pred in zip(labeled_items, golds, baseline_preds, advanced_preds):
            print(
                f"  {item.compound:30s} gold={gold:9s} baseline={base_pred:9s} advanced={adv_pred:9s}"
            )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "language": args.language,
            "split": args.split,
            "sense_mode": args.sense_mode,
            "prompt_schemas": prompt_schemas,
            "baseline": baseline_metrics,
            "advanced": advanced_metrics,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        md_path = out_path.with_suffix(".md")
        md_path.write_text(
            _sense_metrics_markdown(
                args.language,
                args.split,
                args.sense_mode,
                prompt_schemas,
                baseline_metrics,
                advanced_metrics,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved JSON to {out_path}")
        print(f"Saved Markdown to {md_path}")


def main():
    parser = argparse.ArgumentParser(description="AdMIRe 2 Pipeline")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # baseline
    p = subparsers.add_parser("baseline", help="Run cosine similarity baseline")
    p.add_argument("--language", default="EN", help="Language code (EN, PT, or test language)")
    p.add_argument("--split", default="dev", help="Data split (train/dev/test/xeval)")
    p.add_argument("--config", default="config.yaml", help="Config YAML path")
    p.add_argument("--alpha", type=float, help="Caption/image fusion weight (0=image only, 1=caption only)")
    p.add_argument("--query-mode", choices=["sentence", "compound", "paraphrase"], help="Baseline query text")
    p.add_argument("--batch-size", type=int, help="SigLIP batch size override")
    p.add_argument("--sense-mode", choices=["single_step", "two_step"], help="Sense classification mode for paraphrase query")
    p.add_argument("--paraphrase-mode", choices=["single_step", "two_step"], help="Paraphrase generation mode for paraphrase query")
    p.add_argument("--precomputed", help="Path to precomputed LLM outputs TSV for paraphrase query")
    p.add_argument("--output", help="Output TSV path for candidate-level baseline scores")
    p.set_defaults(func=cmd_baseline)

    # run
    p = subparsers.add_parser("run", help="Run pipeline with ablation config")
    p.add_argument("--ablation", default="full", choices=list(ABLATION_CONFIGS))
    p.add_argument("--language", default="EN")
    p.add_argument("--split", default="dev")
    p.add_argument("--pool", choices=sorted(POOLS), help="Use a named EN+PT pool (overrides --language/--split)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--alpha", type=float, help="Caption/image fusion weight (overrides ablation default)")
    p.add_argument("--beta", type=float, help="Distractor score: residual vs pairwise weight")
    p.add_argument("--batch-size", type=int, help="SigLIP batch size override")
    p.add_argument("--sense-mode", choices=["single_step", "two_step"], help="Sense classification mode")
    p.add_argument("--paraphrase-mode", choices=["single_step", "two_step"], help="Paraphrase generation mode")
    p.add_argument("--output", help="Output TSV path")
    p.add_argument("--precomputed", help="Path to precomputed LLM outputs TSV (skips API calls)")
    p.set_defaults(func=cmd_run)

    # evaluate
    p = subparsers.add_parser("evaluate", help="Compute metrics from predictions")
    p.add_argument("--language", default="EN")
    p.add_argument("--split", default="dev")
    p.add_argument("--predictions", help="Prediction TSV (optional, uses gold if omitted)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    # evaluate-sense
    p = subparsers.add_parser("evaluate-sense", help="Evaluate PIE sense classification prompts")
    p.add_argument("--language", default="EN")
    p.add_argument("--split", default="dev")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--sense-mode", default="two_step", choices=["single_step", "two_step"])
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--output", help="Output JSON path for sense evaluation summary")
    p.set_defaults(func=cmd_evaluate_sense)

    # ablation
    p = subparsers.add_parser("ablation", help="Run all ablation configs")
    p.add_argument("--language", default="EN")
    p.add_argument("--split", default="dev")
    p.add_argument("--pool", choices=sorted(POOLS), help="Use a named EN+PT pool (overrides --language/--split)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--alpha", type=float, help="α override applied to non-baseline configs (image-only=0)")
    p.add_argument("--beta", type=float, help="β override for distractor score (applied where Phase 4 runs)")
    p.add_argument("--batch-size", type=int, help="SigLIP batch size override")
    p.add_argument("--sense-mode", choices=["single_step", "two_step"], help="Sense classification mode")
    p.add_argument("--paraphrase-mode", choices=["single_step", "two_step"], help="Paraphrase generation mode")
    p.add_argument("--precomputed", help="Path to precomputed LLM outputs TSV")
    p.set_defaults(func=cmd_ablation)

    # precompute
    p = subparsers.add_parser("precompute", help="Precompute LLM outputs (Phases 1-2) to TSV")
    p.add_argument("--language", default="EN")
    p.add_argument("--split", default="dev")
    p.add_argument("--pool", choices=sorted(POOLS), help="Use a named EN+PT pool (overrides --language/--split)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--sense-mode", choices=["single_step", "two_step"], help="Sense classification mode")
    p.add_argument("--paraphrase-mode", choices=["single_step", "two_step"], help="Paraphrase generation mode")
    p.add_argument("--output", default="llm_outputs/EN_dev.tsv", help="Output TSV path")
    p.set_defaults(func=cmd_precompute)

    # cache-embeddings
    p = subparsers.add_parser("cache-embeddings", help="Precompute and persist SigLIP embeddings")
    p.add_argument("--language", default="EN", help="Language code, test language, or ALL")
    p.add_argument("--split", default="dev", help="Data split (train/dev/test/xeval)")
    p.add_argument("--all", action="store_true", help="Cache all EN/PT splits and all zero-shot test languages")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--batch-size", type=int, help="SigLIP batch size override")
    p.set_defaults(func=cmd_cache_embeddings)

    # cache-paraphrase-embeddings
    p = subparsers.add_parser(
        "cache-paraphrase-embeddings",
        help="Precompute and persist paraphrase-query SigLIP embeddings",
    )
    p.add_argument("--language", default="EN")
    p.add_argument("--split", default="dev")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--batch-size", type=int, help="SigLIP batch size override")
    p.add_argument("--sense-mode", choices=["single_step", "two_step"], help="Sense classification mode")
    p.add_argument("--paraphrase-mode", choices=["single_step", "two_step"], help="Paraphrase generation mode")
    p.add_argument("--precomputed", help="Path to precomputed LLM outputs TSV")
    p.set_defaults(func=cmd_cache_paraphrase_embeddings)

    # submit
    p = subparsers.add_parser("submit", help="Generate submission TSVs for test languages")
    p.add_argument("--ablation", default="full", choices=list(ABLATION_CONFIGS))
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--batch-size", type=int, help="SigLIP batch size override")
    p.add_argument("--sense-mode", choices=["single_step", "two_step"], help="Sense classification mode")
    p.add_argument("--paraphrase-mode", choices=["single_step", "two_step"], help="Paraphrase generation mode")
    p.add_argument("--output-dir", default="submissions")
    p.set_defaults(func=cmd_submit)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
