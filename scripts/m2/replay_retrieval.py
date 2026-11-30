"""Replay flat ranking on archived candidates without encoding or generation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from fit_locked_svm import dump_csv, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    sys.path.insert(0, str(root / "src"))
    from persona_memory_selector.config import MODEL, MODEL_REVISION
    from persona_memory_selector.encoder import Encoder, stable_hash
    from persona_memory_selector.experiment import Selector
    from persona_memory_selector.features import pooled
    from persona_memory_selector.ranking import memory_block, pack, rank_candidates

    class CacheOnlyEncoder(Encoder):
        def __init__(self):
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, local_files_only=True)
            self.cache_dir = root / "data/cache/selector"
            self.used = {}

        def encode(self, texts, namespace):
            path = self.cache_dir / f"{namespace}-{stable_hash([MODEL, MODEL_REVISION, texts])}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"Frozen query vector unavailable: {path}")
            matrix = np.load(path, allow_pickle=False)
            assert matrix.shape == (len(texts), 384) and np.isfinite(matrix).all()
            self.used[path.name] = sha(path)
            return matrix

    def count(text):
        return len(text.encode("utf-8"))

    data = root / "artifacts/selector"
    scenario_meta = json.loads((data / "features_situation.json").read_text(encoding="utf-8"))
    selector = Selector(root, "test")
    assert scenario_meta["row_ids"] == [r["row_id"] for r in selector.rows]
    encoder = CacheOnlyEncoder()
    weight = json.loads((data / "weights.json").read_text(encoding="utf-8"))["weights"]["C"]
    assert weight == .75
    scores = {}
    test_index = {}
    if args.predictions:
        with np.load(args.predictions, allow_pickle=False) as prediction:
            ids = prediction["row_ids"].tolist()
            assert len(ids) == len(set(ids)) == 14577
            test_index = {row_id: i for i, row_id in enumerate(ids)}
            assert prediction["classes"].tolist() == list(selector.scorer.classes)
            assert all(selector.rows[selector.lookup[i]]["split"] == "test" for i in ids)
            scores = {name: prediction[key] for name, key in [
                ("logistic", "prob_logistic"), ("ensemble", "prob_ensemble"), ("svm_calibrated", "prob_svm")
            ]}
        for name, prob in scores.items():
            assert prob.shape == (len(ids), 10) and np.isfinite(prob).all(), name
            assert (prob >= 0).all() and (prob <= 1).all()
            assert np.allclose(prob.sum(1), 1, rtol=0, atol=1e-8)
        portable = selector.probs[[selector.lookup[i] for i in ids]]
        max_logistic_error = float(np.max(np.abs(portable - scores["logistic"])))
        assert max_logistic_error < 1e-8, max_logistic_error

    cases, groups, archive_hashes = set(), set(), {}
    max_similarity_error = max_trait_error = 0.0
    candidate_recompute_differences = []
    per_query = []
    selection = []
    for path in sorted((data / "responses/test").glob("test-*.json")):
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        case = snapshot["case"]
        if case["kind"] != "persona":
            continue
        case_id, group, trait = case["case_id"], case["group_id"], case["trait"]
        assert case_id not in cases and group not in groups
        cases.add(case_id)
        groups.add(group)
        archive_hashes[path.name] = sha(path)
        query = selector.rows[selector.lookup[case["row_id"]]]
        assert query["model_context"] == case["query"] and query["group_id"] == group
        assert query["split"] == "test" and query["role"] == "query"
        vec = pooled(encoder, [case["query"]], "selector-query")[0]
        # The original roster is the controlled input. BLAS rounding can
        # reorder tied cosine scores when the top 50 are recomputed.
        candidate_ids = snapshot["candidate_ids"]
        assert len(candidate_ids) == len(set(candidate_ids)) == 50
        eligible = np.array([i for i in selector.bank if selector.rows[i]["group_id"] != group], dtype=int)
        similarities = selector.situations[eligible] @ vec
        by_id = {selector.rows[i]["row_id"]: (i, float(sim)) for i, sim in zip(eligible, similarities)}
        rebuilt = [selector.rows[eligible[i]]["row_id"] for i in np.argsort(-similarities, kind="stable")[:50]]
        if rebuilt != candidate_ids:
            new_only, old_only = set(rebuilt) - set(candidate_ids), set(candidate_ids) - set(rebuilt)
            cutoff_gap = max((by_id[i][1] for i in new_only), default=0.) - min(
                (by_id[i][1] for i in old_only), default=0.
            )
            original_sims = np.array([by_id[i][1] for i in candidate_ids])
            order_inversion = float(np.maximum(np.diff(original_sims), 0.).max())
            assert cutoff_gap <= 1e-6 and order_inversion <= 1e-6, case_id
            candidate_recompute_differences.append(dict(case_id=case_id, roster_swaps=len(new_only),
                                                        cutoff_gap=cutoff_gap, order_inversion=order_inversion))
        expected = snapshot["responses"]["C"]
        expected_ids = [r["memory_id"] for r in expected["selected"]]
        trait_col = selector.scorer.classes.index(trait)
        candidates = []
        for memory_id in candidate_ids:
            index, similarity = by_id[memory_id]
            row = selector.rows[index]
            candidates.append(dict(memory_id=memory_id, text=row["context"] + "\nTARGET: " + row["response"],
                                   source_ref=row["source_ref"], memory_type="behavioral_exemplar",
                                   similarity=similarity, trait_score=float(selector.probs[index, trait_col]),
                                   cluster_id=int(selector.clusters[index])))
        methods = list(scores) if scores else ["logistic"]
        for name in methods:
            # Original C consumed the portable scorer. Reproduce its exact
            # probability source; the archived R output is the test baseline
            # and one component of the pre-specified ensemble.
            probs = None if name == "logistic" else scores[name]
            rows = candidates if probs is None else [
                dict(row, trait_score=float(probs[test_index[row["memory_id"]], trait_col]))
                for row in candidates
            ]
            selected = pack(rank_candidates(rows, "C", weight), count)
            selected_ids = [r["memory_id"] for r in selected]
            used_bytes = count(memory_block(selected))
            assert len(selected_ids) <= 5 and used_bytes <= 2000
            if name == "logistic":
                assert selected_ids == expected_ids, f"Original C selection changed for {case_id}"
                assert used_bytes == expected["memory_budget_upper_bound"]
                for item, original in zip(selected, expected["selected"]):
                    assert item["text"] == original["text"] and item["source_ref"] == original["source_ref"]
                    max_similarity_error = max(max_similarity_error, abs(item["similarity"] - original["similarity"]))
                    max_trait_error = max(max_trait_error, abs(item["trait_score"] - original["trait_score"]))
            # Generation labels are only used to score a completed selection.
            labels = [selector.rows[selector.lookup[i]]["label"] for i in selected_ids]
            hits = sum(label == trait for label in labels)
            per_query.append(dict(case_id=case_id, group_id=group, model=name, trait=trait,
                                  target_match=hits / len(selected) if selected else 0.,
                                  any_match=int(hits > 0), hits=hits, examples=len(selected), bytes=used_bytes,
                                  mean_cosine=float(np.mean([r["similarity"] for r in selected])) if selected else 0.))
            selection.extend(dict(case_id=case_id, model=name, rank=rank, memory_id=item["memory_id"],
                                  source_ref=item["source_ref"], generation_label=label,
                                  similarity=item["similarity"], trait_score=item["trait_score"],
                                  rank_score=item["rank_score"])
                             for rank, (item, label) in enumerate(zip(selected, labels), 1))
    assert len(cases) == len(groups) == 80 and max_similarity_error < 1e-6 and max_trait_error < 1e-10
    print(f"Archived C replay passed: {len(cases)} frozen candidate lists, ordered selections, and byte counts.",
          flush=True)
    print(f"Cosine recomputation ties: {len(candidate_recompute_differences)} cases; archived rosters used.",
          flush=True)
    columns = ("target_match", "any_match", "mean_cosine", "examples", "bytes")
    tables = {name: [row for row in per_query if row["model"] == name] for name in methods}
    values = {name: np.asarray([[row[col] for col in columns] for row in table])
              for name, table in tables.items()}
    metrics = [dict(model=name, queries=len(table), hits=sum(r["hits"] for r in table),
                    total_examples=sum(r["examples"] for r in table),
                    queries_with_match=sum(r["any_match"] for r in table),
                    **{f"mean_{col}": float(value) for col, value in zip(columns, values[name].mean(0))})
               for name, table in tables.items()]
    assert abs(metrics[0]["mean_target_match"] - .71875) < 1e-12
    out.mkdir(parents=True, exist_ok=False)
    dump_csv(out / "metrics.csv", metrics)
    dump_csv(out / "per_query.csv", per_query)
    dump_csv(out / "selected_examples.csv", selection)
    if scores:
        boot = np.random.default_rng(310).integers(0, 80, size=(2000, 80))
        intervals = []
        for comparator in ("logistic", "ensemble"):
            assert [r["case_id"] for r in tables[comparator]] == [r["case_id"] for r in tables["svm_calibrated"]]
            diff = values["svm_calibrated"] - values[comparator]
            bounds = np.quantile(diff[boot].mean(1), [.025, .975], axis=0)
            intervals.extend(dict(model="svm_calibrated", comparator=comparator, metric=col,
                                  delta=float(diff.mean(0)[i]), ci_low=float(bounds[0, i]),
                                  ci_high=float(bounds[1, i]), draws=2000)
                             for i, col in enumerate(columns))
        dump_csv(out / "paired_intervals.csv", intervals)
    inputs = [
        "data/processed/selector/rows.csv", "artifacts/selector/weights.json",
        "artifacts/selector/features_situation.npy", "artifacts/selector/features_situation.json",
        "artifacts/selector/features_response.npy", "models/selector/logistic.json",
        "src/persona_memory_selector/experiment.py", "src/persona_memory_selector/ranking.py",
    ]
    verification = dict(
        cases=len(cases), independent_groups=len(groups), candidates_per_query=50,
        exact_logistic_replay=len(cases), weight=weight, max_bytes=2000, max_examples=5,
        max_similarity_difference=max_similarity_error, max_archived_trait_difference=max_trait_error,
        candidate_recompute_differences=candidate_recompute_differences,
        max_portable_vs_r_difference=max_logistic_error if scores else None,
        predictions_sha256=sha(args.predictions) if args.predictions else None,
        input_sha256={rel: sha(root / rel) for rel in inputs}, archived_cases_sha256=archive_hashes,
        cache_sha256=encoder.used, output_sha256={p.name: sha(p) for p in sorted(out.iterdir())},
    )
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
