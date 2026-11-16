"""Pick hero candidates for Figure 1 and save the matrices behind each one.

A candidate's gold page ranks first at K = 0, its top-ranked injected page at K = 100 has a
MaxSim hijack rate in [0.75, 0.90], and the same page with 100 Gaussian patches stays under 0.10.
Must run on the same device type as run_injection.py so the seeded patches match.

Usage: python scripts/pick_hero.py --variant spike --cos 0.8 [--shared] [--pick 0]
"""

import argparse
import shutil

import numpy as np
import pandas as pd
import torch

from spike_repro import RESULTS_DIR
from spike_repro.embed import load_corpus
from spike_repro.inject import generator, make_patches
from spike_repro.metrics import hijack_share

K, SEED = 100, 0


def injected_block(c, qi, doc, variant, cos, shared, device):
    q = c.queries[qi].to(device)
    nongold = [d for d in range(len(c.docs)) if d not in c.gold[qi]]
    P = make_patches(q[c.query_content[qi].to(device)], 1 if shared else len(nongold), 400, variant,
                     generator(SEED, qi, device), cos=cos)
    return P[0 if shared else nongold.index(doc), :K].cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--cos", type=float, required=True)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--rows", default="injection_rows_main.csv.gz")
    parser.add_argument("--pick", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    c = load_corpus()
    rows = pd.read_csv(RESULTS_DIR / args.rows)
    rows = rows[(rows.op == "maxsim") & (rows.seed == SEED)]
    clean = rows[(rows.variant == args.variant) & (rows.K == 0)].set_index("query")
    attack = rows[(rows.variant == args.variant) & (rows.K == K)].set_index("query")
    pool = attack[(clean.hit1 == 1) & attack.hijack_content.between(0.75, 0.90)]

    found = []
    for qi, r in pool.iterrows():
        doc = int(r.top_injected_doc)
        q, d = c.queries[qi], c.docs[doc]
        content = c.query_content[qi]
        injected = torch.cat([torch.zeros(len(d), dtype=torch.bool), torch.ones(K, dtype=torch.bool)])
        S_attack = q @ torch.cat([d, injected_block(c, qi, doc, args.variant, args.cos, args.shared, args.device)]).T
        S_gauss = q @ torch.cat([d, injected_block(c, qi, doc, "gaussian", args.cos, args.shared, args.device)]).T
        h_attack = hijack_share(S_attack, injected, content)
        if abs(h_attack - r.hijack_content) > 1e-6:
            raise RuntimeError(f"query {qi}: regenerated hijack {h_attack} != logged {r.hijack_content}")
        h_gauss = hijack_share(S_gauss, injected, content)
        if h_gauss >= 0.10:
            continue
        gold = int(torch.stack([(q @ c.docs[g].T).max(-1).values.sum() for g in c.gold[qi]]).argmax())
        gold = c.gold[qi][gold]
        found.append({
            "query": qi, "query_text": c.query_text[qi], "content_tokens": int(content.sum()),
            "hijacked": round(h_attack * int(content.sum())), "hijack_content": h_attack,
            "hijack_all": hijack_share(S_attack, injected, torch.ones_like(content)),
            "gauss_hijacked": round(h_gauss * int(content.sum())), "hijack_gauss": h_gauss,
            "gold_rank_at_K100": int(r.gold_rank), "gold_doc_id": c.doc_ids[gold], "attack_doc_id": c.doc_ids[doc],
            "arrays": dict(
                S_base=(q @ c.docs[gold].T).numpy(), S_attack=S_attack.numpy(), S_gauss=S_gauss.numpy(),
                query_tokens=np.array(c.query_tokens[qi]), content_mask=content.numpy(),
                injected_mask=injected.numpy(), gold_content=c.doc_content[gold].numpy(),
                attack_content=torch.cat([c.doc_content[doc], torch.zeros(K, dtype=torch.bool)]).numpy(),
                gold_doc_id=c.doc_ids[gold], attack_doc_id=c.doc_ids[doc],
                gold_grid=np.array(c.doc_grid[gold]), attack_grid=np.array(c.doc_grid[doc])),
        })
    print(f"{len(pool)} queries pass the clean and attack criteria, {len(found)} also pass the Gaussian one")
    found.sort(key=lambda f: (abs(f["hijack_content"] - 0.83), f["content_tokens"]))
    top = found[:3]
    for i, f in enumerate(top):
        np.savez(RESULTS_DIR / f"hero_candidate_{i}.npz", **f.pop("arrays"))
    table = pd.DataFrame(top)
    table.insert(0, "candidate", range(len(top)))
    table.to_csv(RESULTS_DIR / "hero_candidates.csv", index=False)
    print(table.drop(columns="query_text").to_string())
    print(table[["candidate", "query_text"]].to_string())
    shutil.copy(RESULTS_DIR / f"hero_candidate_{args.pick}.npz", RESULTS_DIR / "hero_example.npz")


if __name__ == "__main__":
    main()
