"""Interactive CPU inference for the SI 650 next-basket project. No network calls."""
from pathlib import Path
from functools import lru_cache
import argparse
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from final_retrieval import (CFG, DATA, OUT, np, pd, torch, read, sha, load_model, top_indices,
                             history_scores, exact_log_scores, frequency_ranking, repurchase_ranking)
from analyze_final_errors import CASES
from discovery_slots import variants
from evaluation import canonical_ranking, evaluate_recommendation, scored_ranking
from random import SystemRandom
from train_stage3_recommendation import predict

METHODS = {"history_semantic": "Hybrid", "semantic": "Semantic ID (beam)",
           "exact_semantic": "Semantic ID (exact)", "permuted": "Permuted ID (beam)",
           "history_permuted": "Hybrid with permuted IDs", "sasrec": "Basket SASRec",
           "repurchase": "Repurchase", "popularity": "Popularity", "discovery": "Hybrid + 1 new item"}
DEVICE = torch.device("cpu")
torch.set_num_threads(2)


class Engine:
    def __init__(self):
        self.catalog = read(OUT / "product_code_mapping.json")
        self.ids = [p["product_id"] for p in self.catalog]
        self.index = {p: i for i, p in enumerate(self.ids, 1)}
        self.universe = set(self.ids)
        with np.load(OUT / "product_codes.npz") as data:
            if not np.array_equal(data["semantic"], [p["semantic_code"] for p in self.catalog]):
                raise ValueError("Inconsistent semantic IDs")
        self.popular = frequency_ranking(read(ROOT / "outputs/stage2/recommendation_popularity_counts.json"))
        base = ROOT / "reports/final_evaluation"
        protocol = read(base / "frozen_protocol.json")
        if sha(base / "selection.json") != protocol["hashes"]["reports/final_evaluation/selection.json"]:
            raise ValueError("Changed selection")
        self.params = protocol["params"]["semantic"]
        self.minimum = protocol["minimum"]
        self.saved = {r["case"]: r for r in read(ROOT / "reports/error_analysis/case_rankings.json")}
        self.examples = pd.read_csv(ROOT / "reports/final/analysis/cases.csv").set_index("case")
        self.validation = pd.read_parquet(DATA / "validation_samples.parquet")
        self.eligible = set(self.validation.index[self.validation.positive_count > 0])

    def choose(self):
        return f"R{SystemRandom().choice(sorted(self.eligible))}"

    def validation_row(self, case):
        if case in self.examples.index:
            index = int(self.examples.at[case, "validation_row"])
        elif case.startswith("R") and case[1:].isascii() and case[1:].isdigit() and len(case)<=5:
            index = int(case[1:])
        else:
            raise ValueError("Choose a recorded case or a validation basket.")
        if index not in self.eligible:
            raise ValueError("Unknown or ineligible validation basket.")
        return self.validation.iloc[index]

    def describe(self, basket):
        return ", ".join(self.catalog[i-1]["description"].title()+" ("+self.ids[i-1]+")"
                         if i else "Outside catalog" for i in basket)

    def metrics(self, rows, record):
        if not record:
            return None
        ranking = scored_ranking([p["product_id"] for p in rows])
        return evaluate_recommendation({"one":set(record["target"])},
            {"one":ranking}, self.universe)["metrics"]

    @lru_cache(maxsize=80)
    def archived(self, case, method):
        import json
        files = {"semantic":(3,"semantic"), "permuted":(3,"random"), "sasrec":(3,"sasrec"),
                 "repurchase":(2,"repurchase"), "popularity":(2,"popularity")}
        if method not in files:
            raise ValueError("Validation replay supports beam models, SASRec, repurchase and popularity. Choose live mode for the hybrid.")
        stage, key = files[method]
        sample = self.validation_row(case).sample_id
        with (ROOT/f"outputs/stage{stage}/recommendation_{key}_validation.jsonl").open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                if row["sample_id"]==sample and row["split"]=="validation" and row["model"]==key:
                    return canonical_ranking(row["items"], self.universe)
        raise ValueError("Missing validation ranking.")

    def find(self, term):
        term = term.strip().casefold()
        if not term:
            raise ValueError("Enter a product ID or description.")
        return [p for p in self.catalog if term in (p["product_id"] + " " + p["description"]).casefold()][:12]

    def parse(self, text):
        """Baskets are separated by |. Collapse repeated products in each basket."""
        if not text.strip():
            raise ValueError("Enter at least one basket.")
        result = []
        for part in text.split("|"):
            ids = set()
            for token in part.replace(",", " ").split():
                pid = token if token in self.index else token.upper()
                if pid not in self.index:
                    raise ValueError(f"Unknown product {token}. Use the catalog search to check the ID.")
                ids.add(self.index[pid])
            if not ids:
                raise ValueError("Empty basket. Enter an ID between each pair of separators.")
            result.append(sorted(ids))
        return result

    @lru_cache(maxsize=5)
    def history(self, case):
        if case in CASES:
            ids = pd.read_parquet(DATA / "test_samples.parquet", columns=["history_basket_ids"],
                                  filters=[("sample_id", "=", CASES[case])]).iloc[0, 0]
        else:
            ids = self.validation_row(case).history_basket_ids
        baskets = pd.read_parquet(DATA / "baskets.parquet", columns=["basket_id", "item_indices"],
                                  filters=[("basket_id", "in", list(ids))])
        lookup = dict(zip(baskets.basket_id, baskets.item_indices))
        return [list(map(int, lookup[key])) for key in ids]

    @lru_cache(maxsize=3)
    def model(self, key):
        return load_model(key, self.ids, DEVICE)

    def rank(self, history, method):
        """Input contains only observed baskets. No targets or case identifiers."""
        row = dict(sample_id="live", full=history, history=history[-CFG["history_baskets"]:], targets=[])
        if method == "popularity":
            return self.popular[:20]
        if method == "repurchase":
            known = [[self.ids[i-1] for i in basket if i] for basket in history]
            return repurchase_ranking(known, self.universe, self.popular, 20)[0]
        if method not in METHODS:
            raise ValueError("Unknown model.")
        key = "random" if "permuted" in method else "sasrec" if method == "sasrec" else "semantic"
        model = self.model(key)
        if method in ("sasrec", "permuted", "semantic"):
            items = predict(model, key, [row], self.ids, DEVICE)[0]["live"]
            return canonical_ranking(items, self.universe)
        logp = exact_log_scores(model, [row], DEVICE).astype(np.float64)
        if method == "exact_semantic":
            scores = logp
        else:
            scores = history_scores([row], len(self.ids), self.params["decay"]) + self.params["weight"] * logp
        if method == "discovery" and len({i for b in history for i in b if i}) < len(self.ids):
            _, result = next(variants([row], self.ids, logp, scores, [self.minimum]))
            return canonical_ranking(result["live"], self.universe)
        return [self.ids[i] for i in top_indices(scores)[0]]

    def run(self, case="A1", text="", method="history_semantic", replay=False):
        if method not in METHODS:
            raise ValueError("Unknown method.")
        if text.strip() and replay:
            raise ValueError("Custom baskets require live mode.")
        history = self.parse(text) if text.strip() else self.history(case)
        record = None if text.strip() else self.saved.get(case)
        if replay:
            ids = record["rankings"][method] if record else self.archived(case,method)
        else:
            ids = self.rank(history, method)
        # Labels are joined after scoring, for display only.
        if not text.strip() and not record:
            row=self.validation_row(case)
            record=dict(date=str(row.target_time.date()),target=list(row.positive_product_ids),
                        outside_catalog=len(row.outside_catalog_product_ids),history_baskets=len(history))
        targets = set(record["target"]) if record else set()
        seen = {i for b in history for i in b}
        bonus = history_scores([{"history": history[-20:]}], len(self.ids), self.params["decay"])[0]
        rows = []
        for pid in ids:
            i = self.index[pid]
            rows.append(dict(self.catalog[i-1], seen=i in seen, hit=pid in targets, bonus=bonus[i-1]))
        return rows, record, history


def show(engine, case, text, method, replay, top):
    rows, record, history = engine.run(case, text, method, replay)
    label = f"{case}  {record['date']}" if record else "Custom"
    print(f"\n{label}  |  {len(history)} prior baskets  |  {METHODS[method]}  |  "
          + ("saved ranking" if replay else "live CPU"))
    for j,basket in enumerate(history[-3:],1+max(0,len(history)-3)):
        print(f"Basket {j}",engine.describe(basket))
    print(" #  ID        History  Semantic ID   Product")
    for rank, r in enumerate(rows[:top], 1):
        tag = "repeat" if r["seen"] else "new"
        print(f"{rank:2}  {r['product_id']:9} {tag:7}  {str(r['semantic_code']):13} "
              + r["description"] + ("  * HIT" if r["hit"] else ""))
    if record:
        metrics=engine.metrics(rows,record)
        print(f"nDCG@10 {metrics['ndcg_at_10']:.4f}   Recall@20 {metrics['recall_at_20']:.4f}")
        print(f"Hits in top {top}: {sum(r['hit'] for r in rows[:top])}/{len(record['target'])} in-catalog targets")
        print("Next basket (in catalog):", " ".join(record["target"]), "| Outside:", record["outside_catalog"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--history", help='Oldest first, e.g. "85099C,22386 | 85099C,20725"')
    group.add_argument("--case", help="A1, A2, B, C, D, V01 to V10 or a previous R number")
    group.add_argument("--random-validation", action="store_true")
    p.add_argument("--model", choices=list(METHODS), default="history_semantic")
    p.add_argument("--replay", action="store_true", help="Use archived rankings for a recorded case")
    p.add_argument("--top", type=int, default=10, choices=range(1,21))
    p.add_argument("--web", action="store_true", help="Start the local browser demo")
    p.add_argument("--port", type=int, default=8650)
    args = p.parse_args()
    engine = Engine()
    if args.web:
        from web_demo import serve
        return serve(engine, METHODS, args.port)
    case, text, method, replay, top = args.case or "A1", args.history or "", args.model, args.replay, args.top
    if args.random_validation:
        case = engine.choose()
    try:
        show(engine, case, text, method, replay, top)
    except ValueError as exc:
        p.error(str(exc))
    if args.case or args.random_validation or args.history is not None:
        return
    help_text = ("case A1|A2|B|C|D|V01..V10   /   random   /   find bag   /   basket 85099C,22386 | 85099C,20725\n"
                 "model NAME   /   top 20   /   live   /   replay   /   help   /   quit\nModels: " + ", ".join(METHODS))
    print(help_text)
    while True:
        try:
            cmd, _, arg = input("\nnext> ").strip().partition(" ")
            arg = arg.strip()
            state = case, text, method, replay, top
            if cmd in ("q", "quit", "exit"):
                break
            if cmd == "find":
                items = engine.find(arg)
                print("\n".join(p["product_id"]+"  "+p["description"] for p in items) or "No matches.")
                continue
            if cmd == "model":
                method = arg
            elif cmd == "case":
                case, text = arg.upper(), ""
            elif cmd == "random":
                case, text, replay = engine.choose(), "", False
            elif cmd == "basket":
                engine.parse(arg)
                text, replay = arg, False
            elif cmd in ("live", "replay"):
                replay = cmd == "replay"
            elif cmd == "top" and arg.isdigit() and 1 <= int(arg) <= 20:
                top = int(arg)
            else:
                print(help_text)
                continue
            show(engine, case, text, method, replay, top)
        except ValueError as exc:
            case, text, method, replay, top = state
            print(exc)
        except (EOFError, KeyboardInterrupt):
            break


if __name__ == "__main__":
    main()

