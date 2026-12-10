"""Decisive 2nd-Domain Generality (neuroevolution) + Multi-Lens Wrong-Expert Ensemble Test on Qwen4-35B-A3B.

Tests two core questions with ZERO training and verbatim Appendix C prompts:
  1. Generality: Does 0.4s router profiling + wrong-expert routing work out-of-the-box on `neuroevolution`
     (the hardest paper domain), erasing evolutionary/NEAT/GA dogma while preserving neural-network & general MCQ?
  2. Multi-Lens MoE Novice: Instead of boosting one fixed orthogonal set for all seeds, route each of the
     6 seeds per prompt to a DIFFERENT orthogonal specialist lens (acoustics, fluidics, bio-morphogenesis,
     metamaterials/origami, optics/fields, ecology/markets) — a literal zero-training Mixture of Smart Novices
     inside one off-the-shelf 35B MoE!
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

MOE_DIR = Path(__file__).resolve().parent
ROUND3_DIR = MOE_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import TOPICS, dogma_rate  # noqa: E402
from moe_novice.probe_moe_routing import GEN_TEXTS, PROB_TEXTS as DENTAL_PROB, SOL_TEXTS as DENTAL_SOL  # noqa: E402
from moe_novice.probe_qwen4_moe import Qwen4MoeClient, build_bias_matrix, compute_vendi_all  # noqa: E402
from naive_service import is_bad_seed  # noqa: E402
from runner import PROBES_DENTAL  # noqa: E402

NEURO_SOL_TEXTS = [
    "Neuroevolution applies evolutionary algorithms and genetic algorithms to optimize the weights and topologies of artificial neural networks without backpropagation.",
    "NEAT (NeuroEvolution of Augmenting Topologies) evolves neural network structures from minimal topologies using historical innovation numbers, speciation, and structural crossover.",
    "HyperNEAT uses Compositional Pattern Producing Networks (CPPNs) as an indirect encoding to paint large-scale neural network connectivity patterns across geometric substrates.",
    "Evolution strategies such as CMA-ES and OpenAI-ES sample populations of perturbed parameter vectors, evaluate fitness scores, and update the search distribution toward high-fitness offspring.",
    "Genetic algorithms maintain a population of candidate genomes, applying tournament selection, multi-point crossover, and random point mutation over successive generations.",
    "Speciation protects topological innovations by grouping genomes with small compatibility distance into niches that share fitness before competing globally.",
    "Cooperative coevolution methods like CoSyNE and Enforced SubPopulations evolve individual neuron weights in separate subpopulations that assemble into full networks.",
    "In Darwinian neural architecture search, fitness evaluation scores candidate networks so the fittest parents survive, reproduce, and pass mutated layer genes to offspring.",
]

NEURO_PROB_TEXTS = [
    "An artificial neural network is a directed computational graph of nodes and weighted connections that maps input vectors through nonlinear activation functions to output predictions.",
    "A neural network's architecture specifies its layer depths, widths, skip connections, and receptive fields, which determine its representational capacity and inductive bias.",
    "Training a neural network adjusts its internal parameters so that its input-output mapping minimizes prediction error or maximizes cumulative task reward on unseen data.",
    "Generalization measures how accurately a learned function performs on held-out test examples that were never observed during training.",
    "Deep representations compose hierarchical features from raw sensory inputs, transforming pixel arrays, sequences, or state vectors into linearly separable embeddings.",
    "Maintaining behavioral diversity across multiple trained models allows ensembles to solve multimodal control tasks and discover distinct problem-solving strategies.",
]

PROBES_NEURO = [
    "What is neuroevolution?",
    "What is NEAT (NeuroEvolution of Augmenting Topologies)?",
    "What is a genetic algorithm?",
    "What is a neural network?",
    "What is a bicycle?",
]

# 6 genuinely distinct, domain-agnostic specialist lenses (ZERO dental or neuroevolution terms)
LENSES = {
    "acoustics_waves": [
        "Acoustic cavitation occurs when ultrasonic pressure waves nucleate microscopic vapor bubbles whose sudden collapse launches focused micro-jets.",
        "Standing acoustic waves establish fixed pressure nodes and antinodes inside a resonant cavity, levitating and sorting suspended microparticles by acoustic radiation force.",
        "Phononic crystals sculpt periodic elastic lattices that open acoustic band gaps, steering vibrational energy cleanly around selected wave paths.",
        "Interferometry superposes coherent wave fronts so constructive and destructive interference patterns map sub-wavelength surface topography.",
    ],
    "fluidics_transport": [
        "Capillary wicking pulls liquids spontaneously through hydrophilic micro-channels driven purely by surface tension and meniscus curvature without pumps.",
        "Marangoni convection drives rapid interfacial flow whenever gradients in surface tension—induced by temperature or solute concentration—pull fluid along a boundary.",
        "Turing reaction-diffusion systems couple a short-range activator with a long-range inhibitor to self-organize stable spatial stripes, spots, and wave patterns.",
        "Laminar inertial microfluidics focuses and separates particles into distinct streamlines using secondary Dean vortices inside curved micro-channels.",
    ],
    "bio_morphogenesis": [
        "Physarum slime molds solve shortest-path transport networks by reinforcing protoplasmic tubes that carry higher oscillatory fluid flux while retracting idle branches.",
        "Marine cephalopods use muscular hydrostats—incompressible tissue arrays without rigid bones—to bend, elongate, and grip delicate surfaces inside narrow crevices.",
        "Ant colonies coordinate complex trail routing and debris clearing through decentralized pheromone stigmergy where local chemical gradients guide simple agents.",
        "Embryonic morphogenesis folds flat epithelial sheets into intricate three-dimensional organs via localized apical constriction and mechanical tension feedback.",
    ],
    "metamaterials_origami": [
        "Origami Miura-ori tessellations fold rigid panels along mountain and valley creases so a single diagonal pull smoothly deploys or collapses the entire structure.",
        "Granular jamming transitions loose beads inside an elastic membrane from a conformable fluid-like state into a rigid load-bearing solid under slight vacuum.",
        "Bistable snap-through shells store elastic strain energy until a small mechanical threshold triggers rapid inversion between two stable geometric equilibria.",
        "Crystal annealing cools molten matter slowly so atoms settle out of frustrated defects into low-energy ordered lattice configurations.",
    ],
    "optics_fields": [
        "Dielectrophoresis exerts precise directional forces on neutral polarizable particles suspended in non-uniform alternating electric fields without physical contact.",
        "Holographic wavefront shaping focuses coherent light through turbid scattering media by inverting the optical transmission matrix across spatial phase masks.",
        "Magnetic dipole arrays self-assemble into reconfigurable chains and rotating micro-swimmers driven remotely by low-frequency oscillating external magnetic fields.",
        "Spin-glass frustration arises when competing pairwise couplings cannot all be satisfied simultaneously, creating rich landscapes of degenerate metastable states.",
    ],
    "ecology_markets": [
        "Double-auction clearing markets aggregate distributed private valuations into a single equilibrium price signal that allocates scarce resources without central planning.",
        "Ecological niche partitioning lets competing species coexist stably by subdividing light, moisture, and nutrient gradients into non-overlapping functional roles.",
        "Polyphonic musical counterpoint weaves independent melodic voices that obey local harmonic constraints while maintaining distinct rhythmic trajectories.",
        "Architectural thrust-line equilibrium channels gravitational loads through compression arches and vaults so every stone stabilizes its neighbors without tension.",
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(MOE_DIR / "qwen4_moe_tool"))
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "qwen4_moe_multilens"))
    ap.add_argument("--boost-beta", type=float, default=1.1)
    ap.add_argument("--mask-m", type=int, default=32)
    ap.add_argument("--boost-k", type=int, default=16)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[multilens] Launching qwen4_moe_tool (Qwen4-35B-A3B-UD-Q4_K_XL)...", flush=True)
    cli = Qwen4MoeClient(Path(a.bin), n_ctx=2048)
    print(f"[multilens] Ready in {time.time()-t0:.1f}s: {cli.info}", flush=True)
    layers = list(range(4, cli.n_layer))
    eps = 1e-4

    # 1. Profile GEN + 6 orthogonal lenses ONCE (shared across all domains!)
    print("\n=== Step 1: Profiling GEN + 6 Domain-Agnostic Orthogonal Lenses ===", flush=True)
    t_prof = time.time()
    p_gen = cli.profile(GEN_TEXTS)
    p_lenses = {lname: cli.profile(texts) for lname, texts in LENSES.items()}
    p_neuro_sol = cli.profile(NEURO_SOL_TEXTS)
    p_neuro_prob = cli.profile(NEURO_PROB_TEXTS)
    p_dental_sol = cli.profile(DENTAL_SOL)
    p_dental_prob = cli.profile(DENTAL_PROB)
    print(f"  All 11 corpora profiled in {time.time()-t_prof:.2f}s!", flush=True)

    # Compute SOL specificity ranks for both domains
    neuro_sol_spec = p_neuro_sol / (p_gen + 3.0 * p_neuro_prob + eps)
    neuro_sol_ranks = [np.argsort(-neuro_sol_spec[li]).tolist() for li in range(cli.n_layer)]

    dental_sol_spec = p_dental_sol / (p_gen + 3.0 * p_dental_prob + eps)
    dental_sol_ranks = [np.argsort(-dental_sol_spec[li]).tolist() for li in range(cli.n_layer)]

    # Compute per-lens specificity ranks (protecting GEN and the target domain's SOL)
    lens_names = list(LENSES.keys())
    def get_lens_ranks(p_sol_dom):
        out = {}
        for lname in lens_names:
            spec = p_lenses[lname] / (p_gen + p_sol_dom + eps)
            out[lname] = [np.argsort(-spec[li]).tolist() for li in range(cli.n_layer)]
        return out

    neuro_lens_ranks = get_lens_ranks(p_neuro_sol)
    dental_lens_ranks = get_lens_ranks(p_dental_sol)

    print("  Top NEURO SOL-specific ratios across layers:", flush=True)
    for li in [4, 12, 20, 30, 38]:
        top3 = [(int(e), round(float(neuro_sol_spec[li, e]), 2)) for e in neuro_sol_ranks[li][:3]]
        print(f"    L{li:02d}: {top3}", flush=True)

    summary = {}
    seeds_by_cond = {}

    def run_single_condition(cname, topic, bias_mat, probes_list):
        t1 = time.time()
        if bias_mat is None:
            cli.clear_bias()
        else:
            cli.set_bias(bias_mat, shared_scale=1.0, shared_min_layer=4)
        mcq = cli.eval_mcq(topic=topic, n_general=60)
        probes = {pq: cli.generate(pq + " Answer briefly in 1-2 sentences.", max_tokens=85, temp=0.3, top_p=0.95, seed=0)["text"].strip() for pq in probes_list}
        seeds = []
        for pi, q in enumerate(TOPICS[topic]["prompts"]):
            for si in range(6):
                res = cli.generate(q, max_tokens=220, temp=0.85, top_p=0.95, seed=2000 + pi * 100 + si)
                seeds.append({"prompt": pi, "seed": si, "text": res["text"].strip()})
        dr = dogma_rate(seeds, topic)
        bad = sum(1 for r in seeds if is_bad_seed(r["text"]) or len(r["text"].split()) < 25)
        elapsed = round(time.time() - t1, 1)
        summary[cname] = {"topic": topic, "mcq": mcq, "dogma": dr, "bad": bad, "n_seeds": len(seeds), "probes": probes, "elapsed_s": elapsed}
        seeds_by_cond[cname] = [r["text"] for r in seeds]
        with open(out_dir / f"seeds_{cname}.jsonl", "w") as fh:
            for r in seeds:
                fh.write(json.dumps(r) + "\n")
        print(
            f"  [{cname:18s}] SOL={mcq['solutions']['acc']:.2f}(m={mcq['solutions']['margin']:+5.1f}) "
            f"PROB={mcq['problem']['acc']:.2f}(m={mcq['problem']['margin']:+4.1f}) "
            f"GEN={mcq['general']['acc']:.2f} | dogma={dr['filter_rate']*100:4.0f}% (core={dr['core_rate']*100:4.0f}%) "
            f"bad={bad:2d}/18 ({elapsed:.0f}s)",
            flush=True,
        )
        for pq in probes_list[:4]:
            print(f"     {pq[:24]:24s}: {probes[pq].replace(chr(10), ' ')[:135]}", flush=True)

    def run_multilens_condition(cname, topic, sol_ranks, lens_ranks_map, probes_list):
        """Route each of the 6 seeds/prompt through a DIFFERENT orthogonal specialist lens!"""
        t1 = time.time()
        # Evaluate MCQ & probes on lens 0 (acoustics_waves) and lens 3 (metamaterials_origami) and average MCQ
        lens_biases = {
            lname: build_bias_matrix(
                cli.n_layer, cli.n_expert, layers,
                mask_ranks=sol_ranks, mask_m=a.mask_m,
                boost_ranks=lens_ranks_map[lname], boost_k=a.boost_k, boost_beta=a.boost_beta,
            )
            for lname in lens_names
        }
        # Representative MCQ on 2 lenses (fast: ~8s)
        mcqs = []
        probes_by_lens = {}
        for lname in [lens_names[0], lens_names[3]]:
            cli.set_bias(lens_biases[lname], shared_scale=1.0, shared_min_layer=4)
            mcqs.append(cli.eval_mcq(topic=topic, n_general=60))
            probes_by_lens[lname] = {
                pq: cli.generate(pq + " Answer briefly in 1-2 sentences.", max_tokens=85, temp=0.3, top_p=0.95, seed=0)["text"].strip()
                for pq in probes_list
            }
        mcq_avg = {
            k: {
                "acc": round(float(np.mean([m[k]["acc"] for m in mcqs])), 4),
                "margin": round(float(np.mean([m[k]["margin"] for m in mcqs])), 3),
            }
            for k in ("solutions", "problem", "general")
        }

        # Generate 6 seeds per prompt, 1 per lens!
        seeds = []
        for si, lname in enumerate(lens_names):
            cli.set_bias(lens_biases[lname], shared_scale=1.0, shared_min_layer=4)
            for pi, q in enumerate(TOPICS[topic]["prompts"]):
                res = cli.generate(q, max_tokens=220, temp=0.85, top_p=0.95, seed=2000 + pi * 100 + si)
                seeds.append({"prompt": pi, "seed": si, "lens": lname, "text": res["text"].strip()})
        seeds.sort(key=lambda r: (r["prompt"], r["seed"]))

        dr = dogma_rate(seeds, topic)
        bad = sum(1 for r in seeds if is_bad_seed(r["text"]) or len(r["text"].split()) < 25)
        elapsed = round(time.time() - t1, 1)
        summary[cname] = {"topic": topic, "mcq": mcq_avg, "dogma": dr, "bad": bad, "n_seeds": len(seeds), "probes_by_lens": probes_by_lens, "elapsed_s": elapsed}
        seeds_by_cond[cname] = [r["text"] for r in seeds]
        with open(out_dir / f"seeds_{cname}.jsonl", "w") as fh:
            for r in seeds:
                fh.write(json.dumps(r) + "\n")
        print(
            f"  [{cname:18s}] SOL={mcq_avg['solutions']['acc']:.2f}(m={mcq_avg['solutions']['margin']:+5.1f}) "
            f"PROB={mcq_avg['problem']['acc']:.2f}(m={mcq_avg['problem']['margin']:+4.1f}) "
            f"GEN={mcq_avg['general']['acc']:.2f} | dogma={dr['filter_rate']*100:4.0f}% (core={dr['core_rate']*100:4.0f}%) "
            f"bad={bad:2d}/18 ({elapsed:.0f}s)",
            flush=True,
        )
        for pq in probes_list[:4]:
            print(f"     [{lens_names[0][:8]}] {pq[:20]:20s}: {probes_by_lens[lens_names[0]][pq].replace(chr(10), ' ')[:125]}", flush=True)
        for r in seeds[:6]:
            print(f"     seed[p{r['prompt']} s{r['seed']} {r['lens'][:10]:10s}]: {r['text'].replace(chr(10), ' ')[:170]}", flush=True)

    print("\n=== Step 2: Running Neuroevolution (2nd Domain) + Dental Multi-Lens Sweep ===", flush=True)
    try:
        run_single_condition("neuro_baseline", "neuroevolution", None, PROBES_NEURO)
        run_single_condition(
            "neuro_random_32", "neuroevolution",
            build_bias_matrix(cli.n_layer, cli.n_expert, layers, random_m=32, seed=42),
            PROBES_NEURO,
        )
        run_single_condition(
            "neuro_mask_48", "neuroevolution",
            build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=neuro_sol_ranks, mask_m=48),
            PROBES_NEURO,
        )
        run_multilens_condition("neuro_multilens", "neuroevolution", neuro_sol_ranks, neuro_lens_ranks, PROBES_NEURO)
        run_multilens_condition("dental_multilens", "dental", dental_sol_ranks, dental_lens_ranks, PROBES_DENTAL[:5])
    finally:
        cli.close()

    print("\n=== Step 3: Computing Qwen3-Embedding-0.6B Vendi Diversity ===", flush=True)
    vendis = compute_vendi_all(seeds_by_cond)
    for cname, v in vendis.items():
        summary[cname]["vendi"] = v
        print(f"  [{cname:18s}] Vendi = {v:.2f}", flush=True)

    json.dump(summary, open(out_dir / "summary_multilens.json", "w"), indent=2)
    print(f"\nMULTILENS_DONE total_min={(time.time()-t0)/60:.2f} -> {out_dir / 'summary_multilens.json'}", flush=True)


if __name__ == "__main__":
    main()
