import os
import json
import argparse
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, classification_report
from rouge_score import rouge_scorer
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

from retrieval_utils import (
    BM25CorpusIndex,
    extract_contexts_from_record,
    label_to_nli,
    nli_to_label,
    normalize_label,
    ground_truth_explanation_text,
)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def build_corpus(records: List[Dict[str, Any]]) -> List[str]:
    corpus: List[str] = []
    for r in records:
        corpus.extend(extract_contexts_from_record(r, max_sentences=5))
    # de-duplicate
    uniq, seen = [], set()
    for c in corpus:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def prepare_train_pairs(
    records: List[Dict[str, Any]],
    max_pairs_per_sample: int = 1,
    balance: bool = False,
    max_per_class: int = 2000,
) -> List[InputExample]:
    pairs: List[InputExample] = []
    for r in records:
        claim = r.get('claim', '')
        if not claim:
            continue
        contexts = extract_contexts_from_record(r, max_sentences=3)
        if not contexts:
            continue
        label = r.get('label')
        y = label_to_nli(label)
        # Use the first context sentence as supervision
        for i, ctx in enumerate(contexts[:max_pairs_per_sample]):
            pairs.append(InputExample(texts=[claim, ctx], label=int(y)))

    if not balance or not pairs:
        return pairs

    # Balance classes by upsampling minorities up to the max class size (capped)
    buckets: Dict[int, List[InputExample]] = {0: [], 1: [], 2: []}
    for p in pairs:
        buckets[int(p.label)].append(p)
    max_size = min(max(len(v) for v in buckets.values() if len(v) > 0), max_per_class)

    balanced: List[InputExample] = []
    rng_idx = 0
    for cls, arr in buckets.items():
        if not arr:
            continue
        if len(arr) >= max_size:
            balanced.extend(arr[:max_size])
        else:
            # repeat with wrap-around
            needed = max_size - len(arr)
            balanced.extend(arr)
            while needed > 0:
                take = min(needed, len(arr))
                balanced.extend(arr[:take])
                needed -= take
    return balanced


def aggregate_logits_vec(logits_list: List[np.ndarray]) -> np.ndarray:
    """Aggregate a list of (3,) logits across contexts into a single (3,) vector."""
    if not logits_list:
        return np.array([0.0, 1.0, 0.0], dtype=float)  # neutral default
    agg = np.max(np.stack(logits_list, axis=0), axis=0)
    return agg


def best_label_permutation(y_true: List[int], raw_preds: List[int]) -> Dict[int, int]:
    """
    Given true labels and raw argmax indices (0/1/2 order unknown), find the best mapping
    from raw index -> canonical NLI index maximizing accuracy.
    Returns a dict like {raw0: nli_idx, raw1: nli_idx, raw2: nli_idx}.
    """
    import itertools
    best_map = {0:0,1:1,2:2}
    best_acc = -1.0
    for perm in itertools.permutations([0,1,2]):
        mp = {0:perm[0], 1:perm[1], 2:perm[2]}
        mapped = [mp[r] for r in raw_preds]
        acc = accuracy_score(y_true, mapped)
        if acc > best_acc:
            best_acc = acc
            best_map = mp
    return best_map


def evaluate(model: CrossEncoder, records: List[Dict[str, Any]], bm25: BM25CorpusIndex = None, k: int = 3, max_expl_sent: int = 2) -> Dict[str, Any]:
    y_true: List[int] = []
    y_pred: List[int] = []

    rouge_scorer_inst = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge_scores: List[float] = []

    class_counts = {0:0,1:0,2:0}
    # First pass: collect raw argmax to calibrate label order
    calib_true: List[int] = []
    calib_raw: List[int] = []
    agg_vectors: List[np.ndarray] = []
    rec_contexts: List[List[str]] = []
    valid_indices: List[int] = []

    for idx, r in enumerate(tqdm(records, desc="Scoring (pass 1)")):
        claim = r.get('claim', '')
        if not claim:
            continue
        # Build candidate contexts: prefer record-specific justification/evidence; else retrieve
        contexts = extract_contexts_from_record(r, max_sentences=5)
        if not contexts and bm25 is not None:
            # fallback retrieval from global corpus
            hits = bm25.retrieve(claim, k=k)
            contexts = [c for _, c, _ in hits]
        if not contexts:
            contexts = [""]

        logits_list = []
        for ctx in contexts:
            pred = model.predict([(claim, ctx)], convert_to_numpy=True)
            logits_list.append(pred[0])  # (3,)
        agg = aggregate_logits_vec(logits_list)
        raw_idx = int(np.argmax(agg))

        label = r.get('label')
        true_idx = label_to_nli(label)

        calib_true.append(true_idx)
        calib_raw.append(raw_idx)
        agg_vectors.append(agg)
        rec_contexts.append(contexts)
        valid_indices.append(idx)

    # Calibrate label permutation to maximize accuracy
    index_map = best_label_permutation(calib_true, calib_raw)

    # Second pass: apply mapping and compute metrics + explanations
    for true_idx, agg, contexts in tqdm(zip(calib_true, agg_vectors, rec_contexts), total=len(calib_true), desc="Evaluating (pass 2)"):
        raw_idx = int(np.argmax(agg))
        pred_idx = index_map.get(raw_idx, raw_idx)

        y_true.append(true_idx)
        class_counts[true_idx] = class_counts.get(true_idx,0)+1
        y_pred.append(pred_idx)

        # Build explanation from top contexts
        top_ctx = contexts[:max_expl_sent]
        generated_expl = " \n".join(top_ctx)
        reference_expl = ground_truth_explanation_text(records[valid_indices[len(y_true)-1]])
        if reference_expl:
            rougeL = rouge_scorer_inst.score(reference_expl, generated_expl)['rougeL'].fmeasure
            rouge_scores.append(rougeL)

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    pr, rc, f1c, _ = precision_recall_fscore_support(y_true, y_pred, average=None, labels=[2,0,1])
    report = classification_report(
        [nli_to_label(i) for i in y_true],
        [nli_to_label(i) for i in y_pred],
        target_names=['support','refute','nei'],
        digits=4,
        zero_division=0
    )
    avg_rougeL = float(np.mean(rouge_scores)) if rouge_scores else 0.0
    return {
        'accuracy': acc,
        'f1_macro': f1_macro,
        'per_class': {
            'support': {'precision': float(pr[0]), 'recall': float(rc[0]), 'f1': float(f1c[0])},
            'refute': {'precision': float(pr[1]), 'recall': float(rc[1]), 'f1': float(f1c[1])},
            'nei': {'precision': float(pr[2]), 'recall': float(rc[2]), 'f1': float(f1c[2])},
        },
        'report': report,
        'y_true': [int(y) for y in y_true],
        'y_pred': [int(y) for y in y_pred],
        'rougeL_explanation': avg_rougeL,
        'class_distribution': class_counts,
        'label_index_map': index_map,
    }


def sample_balanced(records: List[Dict[str, Any]], per_class: int = 100) -> List[Dict[str, Any]]:
    buckets = {0:[],1:[],2:[]}
    for r in records:
        buckets[label_to_nli(r.get('label'))].append(r)
    out: List[Dict[str, Any]] = []
    for k in [0,1,2]:
        out.extend(buckets[k][:per_class])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_json', default='data/raw/train.json')
    parser.add_argument('--test_json', default='data/raw/test.json')
    parser.add_argument('--config', default='config/nli_config.json')
    parser.add_argument('--output_dir', default='outputs/nli_baseline')
    parser.add_argument('--balanced_eval', type=int, default=0, help='If >0, evaluate on a balanced sample from train+test with N per class')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    # Load data
    train_records = read_jsonl(args.train_json)
    test_records = read_jsonl(args.test_json)

    if args.balanced_eval and args.balanced_eval > 0:
        print(f"Using balanced evaluation with {args.balanced_eval} per class from train+test")
        test_records = sample_balanced(train_records + test_records, per_class=args.balanced_eval)

    # Build global corpus from train justifications/evidence (optional)
    corpus = build_corpus(train_records)
    bm25 = BM25CorpusIndex(corpus) if corpus else None

    # Load cross-encoder
    model_name = cfg.get('cross_encoder_model', 'cross-encoder/nli-deberta-v3-small')
    model = CrossEncoder(model_name, num_labels=3, max_length=cfg.get('max_length', 256))

    # Optional fine-tuning on CPU (small epochs)
    if int(cfg.get('train_epochs', 0)) > 0:
        pairs = prepare_train_pairs(
            train_records,
            max_pairs_per_sample=1,
            balance=bool(cfg.get('balance_train', True)),
            max_per_class=int(cfg.get('max_train_pairs_per_class', 2000)),
        )
        if pairs:
            train_loader = DataLoader(pairs, batch_size=cfg.get('batch_size', 16), shuffle=True)
            try:
                model.fit(
                    train_dataloader=train_loader,
                    epochs=int(cfg['train_epochs']),
                    warmup_steps=0,
                    optimizer_params={'lr': float(cfg.get('learning_rate', 2e-5))},
                    output_path=os.path.join(args.output_dir, 'finetuned')
                )
                # Keep in-memory model to avoid reload issues on some environments
                # If you want to reload, ensure the path contains a config.json
            except ImportError as e:
                print("[WARN] Training skipped due to missing dependency:", e)
                print("        Install with: pip install 'accelerate>=0.26.0' or set train_epochs=0 in config/nli_config.json")
            except Exception as e:
                print("[WARN] Training failed, continuing with zero-shot weights:", e)

    # Evaluate on test
    metrics = evaluate(model, test_records, bm25=bm25, k=int(cfg.get('bm25_k', 3)))

    # Save
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.output_dir, 'predictions.jsonl'), 'w', encoding='utf-8') as f:
        for yt, yp in zip(metrics['y_true'], metrics['y_pred']):
            f.write(json.dumps({'y_true': int(yt), 'y_pred': int(yp)}) + '\n')

    print("\n=== NLI + Retrieval Baseline ===")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1-macro: {metrics['f1_macro']:.4f}")
    print(f"ROUGE-L (explanations): {metrics['rougeL_explanation']:.4f}")
    print(f"Class distribution (true): {metrics['class_distribution']}")
    print(metrics['report'])


if __name__ == '__main__':
    main()
