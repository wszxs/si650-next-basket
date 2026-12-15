"""Check the quantitative statements against the published source tables, offline."""
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "reports/final/key_findings.md"
FINAL = "reports/final_evaluation/"
N, R = "ndcg_at_10", "recall_at_20"
FIRST, REPEAT = "new_to_user_recall_at_20", "repeat_recall_at_20"
SEM, HYBRID = "semantic", "history_semantic"
NUMBER = re.compile(r"(?<![\w@.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?")
METRIC = re.compile(r"(nDCG|Recall)@(\d+)")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_files(text):
    sources = {}
    for name in re.findall(r"\x60([a-z_/0-9]+\.(?:json|csv))\x60", text):
        with (ROOT / name).open(encoding="utf8", newline="") as file:
            sources[name] = json.load(file) if name.endswith(".json") else list(csv.DictReader(file))
    return sources


def check(text):
    main, sources = text.split("## Sources")
    files = source_files(sources)
    plan = files[FINAL+"frozen_protocol.json"]
    run = files[FINAL+"test_run.json"]
    audit = files[FINAL+"verification.json"]
    scores = {r["method"]: r for r in files[FINAL+"test_metrics.csv"]}
    paired = files[FINAL+"paired_differences.csv"]
    contrasts = {(r["method"], r["reference"], r["metric"]): r for r in paired}
    seeds = {(r["method"], r["metric"]): r for r in files["supplement/tables/a4_seeds.csv"]}
    methods = {r["method"]: r for r in files["reports/final/analysis/methods.csv"] if r["split"] == "test"}
    require(len(contrasts)==len(paired) and set(scores)==set(methods), "Inconsistent methods or paired rows")
    require(set(scores)==set(plan["main"]+plan["extra"]), "Unexpected test methods")
    lines = main.splitlines()
    checked = set()
    total = 0

    def line(prefix):
        found = [(i, s) for i, s in enumerate(lines, 1) if s.startswith(prefix)]
        require(len(found)==1, f"Expected exactly one line starting with {prefix!r}")
        return found[0]

    def numbers(prefix, *expected):
        nonlocal total
        i, s = line(prefix)
        checked.add(i)
        actual = NUMBER.findall(s)
        require(len(actual)==len(expected),
                f"Line {i} ({prefix}): expected {len(expected)} numbers, found {actual}")
        for position, (token, value) in enumerate(zip(actual,expected),1):
            if isinstance(value,str):
                rendered = value
            else:
                # The supplied precision belongs to the sheet, not to the source CSV.
                precision = len(token.rstrip("%").partition(".")[2])
                fmt = ("+" if token.startswith("+") else "") + ("," if "," in token else "")
                fmt += f".{precision}" + ("%" if token.endswith("%") else "f")
                rendered = format(value,fmt)
            require(token==rendered, f"Line {i} ({prefix}), number {position}: sheet has {token}, "
                                    f"source gives {rendered} (raw {value})")
            total += 1

    def score(name, field=N):
        return float(scores[name][field])

    def pair(name, reference, metric=N):
        row = contrasts[name,reference,metric]
        values = [float(row[k]) for k in ("delta","ci_lower","ci_upper")]
        require(abs(score(name,metric)-score(reference,metric)-values[0])<1e-12,
                f"{name} vs {reference} {metric}: inconsistent delta")
        return values

    def gains(reference, metric=N):
        row = seeds["semantic_minus_"+reference,metric]
        cols = sorted(k for k in row if re.fullmatch(r"seed\d+",k))
        require(len(cols)==3, "Expected three training seeds")
        vals = [float(row[c]) for c in cols]
        for c,v in zip(cols,vals):
            diff = float(seeds[SEM,metric][c])-float(seeds[reference,metric][c])
            require(abs(diff-v)<2e-12,f"Seed contrast {reference} {metric} {c} differs")
        mean,sd = statistics.mean(vals),statistics.stdev(vals)
        require(abs(float(row["mean"])-mean)<1e-12 and abs(float(row["sample_sd"])-sd)<1e-12,
                f"Inconsistent seed summary for {reference} {metric}")
        return vals,mean,sd

    cutoffs = {m.split("_at_")[0].lower():int(m.split("_at_")[1]) for m in plan["bootstrap"]["metrics"]}
    for idx,s in enumerate(lines,1):
        for metric,k in METRIC.findall(s):
            require(int(k)==cutoffs[metric.lower()],f"Line {idx}: wrong cutoff for {metric}@{k}")
            total += 1
    seed = plan["seed"]
    eligible = audit["eligible_baskets"]
    require(all(int(r["eligible_baskets"])==eligible for r in scores.values()),"Eligible counts disagree")
    numbers("This sheet",seed,eligible)
    v,avg,sd = gains("permuted")
    require(min(v)>0,"Claim 1: not positive at every seed")
    level = re.search(r"\d+%",plan["bootstrap"]["interval"]).group()
    delta,lo,hi = pair(SEM,"permuted")
    numbers("**Claim 1.",1,score(SEM),score("permuted"),delta,level,lo,hi,
            *pair(SEM,"permuted",R),*v,avg,sd)
    hybrid = pair(HYBRID,"history_permuted")
    require(hybrid[1]<=0<=hybrid[2],"Claim 2: interval does not cover zero")
    numbers("**Claim 2.",2,score("exact_semantic"),score(HYBRID),score("history_permuted"),
            *hybrid,score("history_popularity"),*pair(HYBRID,"history_permuted",R))
    numbers("- Write: the hybrid",*pair(HYBRID,"repurchase"))
    v,avg,_ = gains("sasrec")
    require(max(v)<0,"Claim 3: validation difference is not negative for every seed")
    numbers("**Claim 3.",3,seed,*pair(SEM,"sasrec"),*pair(SEM,"sasrec",R),*v,avg)
    numbers("Of the ",eligible,audit["repeat"]["baskets"],audit["new_to_user"]["baskets"])
    for label,name in [("Repurchase","repurchase"),("Basket SASRec","sasrec"),
                       ("Semantic ID generator",SEM),("Permuted ID generator","permuted"),
                       ("History + semantic IDs",HYBRID),("Hybrid + discovery slot","discovery")]:
        numbers("| "+label,score(name,REPEAT),score(name,FIRST))
    numbers("**Claim 4.",4)
    require(max(score(m,REPEAT) for m in (SEM,"permuted"))<score("repurchase",REPEAT)/2,
            "Claim 4: beam repeat recall is not below half of repurchase")
    v,avg,_ = gains("sasrec","explore_recall20")
    require(min(v)>0 and max(scores,key=lambda k:score(k,FIRST))==SEM,
            "Claim 5: first-purchase ranking or validation direction differs")
    numbers("**Claim 5.",5,len(scores),score(SEM,FIRST),score("sasrec",FIRST),avg)
    ties = int(contrasts["discovery",HYBRID,N]["ties"])
    loss,lo,hi = pair("discovery",HYBRID,R)
    require(loss<0 and ties==eligible and plan["minimum"]==1,"Claim 6: check slot, ties and recall loss")
    numbers("**Claim 6.",6,score(HYBRID,FIRST),score("discovery",FIRST),ties,abs(loss),lo,hi)
    numbers("**Claim 7.",7,*(float(methods[k]["mean_popularity_percentile"])
                              for k in (SEM,"sasrec","permuted","repurchase")))

    curves = defaultdict(dict)
    for row in files["supplement/tables/learning_curves.csv"]:
        group = row["model"],int(row["history_limit"]),int(row["seed"])
        epoch = int(row["epoch"])
        require(epoch not in curves[group],f"Duplicate epoch {group}, {epoch}")
        curves[group][epoch] = float(row[N])
    peaks = {k for k,c in curves.items() if c[max(c)]==max(c.values())}
    require(all(sorted(c)==list(range(1,6)) for c in curves.values()),"Expected epochs one through five")
    require(len(plan["checkpoints"])==3,"Expected three test checkpoints")
    for key,obj in plan["checkpoints"].items():
        model = "permuted" if key=="random" else key
        matches = [k for k in curves if k[0]==model and k[2]==seed]
        original = max(matches,key=lambda k:k[1])
        require(original in peaks and obj["epoch"]==max(curves[original]),f"Wrong best epoch for {key}")
    numbers("- **Possibly",len(peaks),len(curves))
    numbers("- **One seed",seed)
    require("unadjusted" in plan["bootstrap"]["interval"],"Check adjustment status")
    numbers("- **Multiple",len(paired))
    pop = audit["population"]
    outside = pop["outside_catalog_target_items"]/pop["target_item_occurrences"]
    require(abs(outside-pop["outside_catalog_target_fraction"])<1e-12,"Outside-catalog share mismatch")
    numbers("- **Catalog",outside)
    frozen,finished = [datetime.fromisoformat(v).astimezone(timezone.utc)
                       for v in (plan["frozen_utc"],run["finished_utc"])]
    require(frozen < finished and frozen.date()==finished.date(),"Freeze chronology differs")
    numbers("- **Freeze", *re.findall(r"\d+",frozen.strftime("%Y-%m-%d %H:%M:%S")+" "+finished.strftime("%H:%M:%S")))
    for i,s in enumerate(lines,1):
        if i not in checked and NUMBER.search(s):
            raise ValueError(f"Unverified number on line {i}: {s}")
    return f"Verified {total} numeric fields in {len(files)} sources, {len(peaks)}/{len(curves)} final-epoch peaks, {ties:,} ties."


if __name__=="__main__":
    try:
        print(check(SHEET.read_text(encoding="utf8")))
    except (OSError,ValueError,KeyError,IndexError) as exc:
        sys.exit(f"Key findings check failed: {exc}")
