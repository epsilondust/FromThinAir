# Self-generated training data: policy plus search loops, hindsight relabeling, curricula, value-guided search, and library learning

Notes on verification. Each finding carries one of two tags.

- **[fetched]** means the primary source (or its ar5iv/arXiv HTML mirror) was read during this session and the claim was checked against it.
- **[recall]** means the claim comes from prior knowledge of a well-known paper. The link points at the primary source, but the page was not re-read this session. Treat the numbers in these items as needing a check before they are quoted.

Anything published in 2024-2026 is marked **[2024]**, **[2025]**, or **[2026]**.

## 1. Expert iteration and AlphaZero-style training: when does "train on what search finds" improve the policy?

### Takeaway

The loop improves the policy only when the search output is measurably better than what the raw policy would produce, and when the training data covers states and goals the policy does not already solve. Training only on the search's own filtered successes is the weakest form of the loop. Two independent results (CodeIt on ARC, STP in theorem proving) show that form rising early and then stalling.

### Cited Findings

- **Expert Iteration (Anthony, Tian, Barber; NeurIPS 2017).** A tree search (the expert) is guided by a neural network (the apprentice). The apprentice is trained to imitate the search, and the improved apprentice then makes the next search stronger. The paper states that the rate of learning depends on the size of the performance gap between apprentice and expert, and on how closely the new apprentice matches the expert. ExIt beat REINFORCE on Hex and the final agent defeated MoHex. **[fetched, via search summary of the abstract and paper]** — [arXiv 1705.08439](https://arxiv.org/abs/1705.08439)
  - Transferable idea: the loop needs an "improvement operator". If search with the policy is not clearly better than the policy alone, there is nothing to distill.
- **ExIt target choice.** The paper trains the apprentice on the search's visit distribution over actions at each state (the "tree policy target") and reports this works better than imitating only the single chosen action. **[recall]** — [arXiv 1705.08439](https://arxiv.org/abs/1705.08439)
  - Transferable idea: distill a soft distribution over next operations from the search (for example the share of surviving beams that took each operation), not only the single winning trace.
- **AlphaGo Zero / AlphaZero (Silver et al.; Nature 2017, Science 2018).** The policy head is trained toward MCTS visit counts and the value head toward the game outcome. The value head is what lets a shallow search evaluate positions without rollouts. The AlphaGo Zero paper reports a large Elo gap between the raw network and the network plus search, which is the gap the loop keeps distilling. **[recall; the exact Elo figures were not re-checked]** — [Nature 2017](https://www.nature.com/articles/nature24270)
- **CodeIt (Butt et al.; ICML 2024) [2024].** An expert-iteration loop for ARC program synthesis with a language-model policy. The ablation that keeps only programs matching all target outputs (no relabeling) rises early and then stagnates after about 30 meta-iterations. Cumulative solved tasks fall from 59/400 to 42/400. The authors conclude that sampling and filtering alone is not sufficient. **[fetched]** — [arXiv 2402.04858](https://arxiv.org/html/2402.04858v2)
- **CodeIt, value of the loop itself.** Removing policy feedback (the "No ExIt" ablation, which trains only on mutated seed programs) drops policy-only performance from 49 to 13 solved and cumulative from 59 to 45. **[fetched]** — [arXiv 2402.04858](https://arxiv.org/html/2402.04858v2)
- **STP: Self-play LLM theorem provers (2025) [2025].** The authors state that expert iteration quickly plateaus because correct proofs are scarce, and that after a few rounds retraining becomes much less effective because few new successes arrive. Adding a conjecturer that proposes statements "barely provable" by the current prover raised LeanWorkbook results to 28.5% from a previous expert-iteration best of 13.2%. **[fetched, via search summary of the paper text]** — [arXiv 2502.00212](https://arxiv.org/html/2502.00212v4)
- **PHS Bootstrap (Orseau and Lelis; AAAI 2021).** A working version of the loop on single-agent puzzles. Training starts from a uniform policy and an uninformed heuristic. Each iteration attempts all training problems under an expansion budget, learns from the solved ones, and doubles the budget whenever an iteration solves nothing new. **[fetched]** — [arXiv 2103.11505](https://ar5iv.labs.arxiv.org/html/2103.11505)
  - Transferable idea: the budget-doubling rule guarantees that search is always given more compute than the policy alone needs, which keeps the expert ahead of the apprentice.
- **PLAD (Jones, Walke, Ritchie; CVPR 2022).** Self-training on beam-search output works for shape programs when each shape keeps the best program found across all rounds. Resetting the store every round is worse in every variant (2D CSG Chamfer 0.881 per-round against 0.841 all-time for plain self-training). **[fetched]** — [arXiv 2011.13045](https://ar5iv.labs.arxiv.org/html/2011.13045)

### Inferences

- A beam search that ranks only by policy log-probability returns the policy's own most likely traces. Training on those traces mostly sharpens what the policy already does. This matches the ExIt condition (learning rate scales with the apprentice-expert gap) and is the most likely reason one round of "train on successful builds" gave no gain.
- The conditions that recur across working loops are: (a) search selects by an external signal the policy does not have, such as executed similarity to the target or a value function; (b) the training set includes relabeled failures or fantasies, not only filtered successes; (c) the best result per target persists across rounds; (d) the search budget grows when progress stalls; (e) targets get harder as the policy improves.
- Successes are biased toward easy targets. A loop that trains only on successes shifts the training distribution toward easy targets and away from the ones that need improvement.

### Gaps

- I found no primary source that states a formal failure condition for expert iteration in single-agent, goal-conditioned settings. The statements above come from ablations and author commentary.
- The AlphaGo Zero raw-network versus search Elo numbers were not re-verified this session.
- I did not find a published negative result that isolates "policy-only beam search as the expert" as the cause of a stalled loop. This is an inference.

## 2. Hindsight relabeling for goal-conditioned policies, and its use in program synthesis and construction

### Takeaway

Relabeling turns every executed attempt into a correct training pair by treating the result actually reached as the goal. In program synthesis this is the same move as pairing a sampled program with its own executed output. It gives reliable gains (CodeIt, PLAD's LEST, DreamCoder fantasies, GIFT), but it shifts the input distribution away from real targets, and the best results mix relabeled pairs with pairs anchored on real targets.

### Cited Findings

- **Hindsight Experience Replay (Andrychowicz et al.; NeurIPS 2017).** Off-policy RL stores each transition again with the goal replaced by a state reached later in the same episode (the "future" strategy, with several relabeled goals per transition, or the "final" strategy). This made sparse binary-reward manipulation tasks learnable where the same agent without HER failed. **[recall]** — [arXiv 1707.01495](https://arxiv.org/abs/1707.01495)
- **GCSL: Learning to Reach Goals via Iterated Supervised Learning (Ghosh et al.; arXiv Dec 2019, published at ICLR 2021 per recall).** The loop is collect, relabel, imitate. Every state-action pair is relabeled with a state reached h steps later as its goal, which gives about T-choose-2 training tuples per trajectory. The policy is trained by maximum likelihood with no value function. **[fetched; venue from recall]** — [arXiv 1912.06088](https://ar5iv.labs.arxiv.org/html/1912.06088)
- **GCSL theory.** The GCSL objective lower-bounds the goal-reaching objective, minus a term that grows with the distance between the current policy and the data-collection policy. The looseness depends on how often the commanded goal is missed and on how different failed and successful trajectories are. **[fetched]** — [arXiv 1912.06088](https://ar5iv.labs.arxiv.org/html/1912.06088)
- **GCSL results and limits.** GCSL matched or beat TD3-HER and PPO on most of five simulated tasks. Limiting relabeling to nearby steps hurt, which means multi-horizon relabeling matters. Exploration relies only on policy stochasticity. The objective does not reward short paths, and roundabout trajectories are allowed by the theory. **[fetched]** — [arXiv 1912.06088](https://ar5iv.labs.arxiv.org/html/1912.06088)
- **CodeIt (ICML 2024) [2024].** When a sampled program misses the target, it is still executed, and the program is stored with its realized outputs as the new target. Every syntactically valid program becomes a usable experience. The authors describe an implicit curriculum in which short programs are collected first and more complex ones later. Relabeling accounts for 59 against 42 solved tasks. **[fetched]** — [arXiv 2402.04858](https://arxiv.org/html/2402.04858v2)
- **CodeIt prioritized replay [2024].** Buffer samples are drawn with priority proportional to the share of real demonstration outputs the program reproduces. Each meta-iteration draws 10,000 experiences from the seed and mutated sets and 90,000 from the buffer. Removing prioritization barely changes cumulative performance (58 against 59) but drops policy-only performance from 49 to 38, which the authors read as forgetting. **[fetched]** — [arXiv 2402.04858](https://arxiv.org/html/2402.04858v2)
- **PLAD (CVPR 2022): three ways to build pairs from beam-search output.** Self-training (ST) pairs the real shape with the best inferred program, which gives real inputs and imperfect labels. Latent execution self-training (LEST) pairs the best program with its own executed shape, which gives exact labels and drifted inputs. Wake-sleep (WS) fits a generative model to the found programs and samples new program and execution pairs. **[fetched]** — [arXiv 2011.13045](https://ar5iv.labs.arxiv.org/html/2011.13045)
- **PLAD numbers (test set).**

  | Method | 2D CSG Chamfer (lower is better) | 3D CSG IoU | ShapeAssembly IoU |
  |---|---|---|---|
  | Supervised pretraining on synthetic programs | 1.580 | 41.0 | 37.6 |
  | REINFORCE | 1.097 | 53.4 | 50.8 |
  | Wake-sleep | 1.118 | 67.4 | 57.2 |
  | Self-training | 0.841 | 67.3 | 61.3 |
  | LEST | 0.976 | 69.8 | 56.5 |
  | LEST + ST | 0.829 | 70.8 | 66.0 |
  | LEST + ST + WS | 0.811 | 74.3 | 66.4 |

  On 2D CSG, REINFORCE needed 36 hours to reach Chamfer 1.097. LEST matched that in 1.1 hours and LEST + ST in 0.85 hours. **[fetched]** — [arXiv 2011.13045](https://ar5iv.labs.arxiv.org/html/2011.13045)
- **DreamCoder (Ellis et al.; arXiv 2020, PLDI 2021 per recall).** The recognition model is trained on a 50/50 mix of "replays" (programs found by search on real tasks) and "fantasies" (programs sampled from the current library, paired with their own outputs). The system typically has only 100-200 real tasks, and fantasies supply the data volume. **[fetched; venue from recall]** — [arXiv 2006.08381](https://ar5iv.labs.arxiv.org/html/2006.08381)
- **GIFT (arXiv, March 2026) [2026].** For image-to-CAD, K candidate CadQuery programs are sampled per training image and scored by IoU against ground truth. Candidates with IoU in [0.9, 0.99) become extra targets for the original image. Near misses with IoU in [0.5, 0.9) are rendered, and the rendered image is paired with the ground-truth code. Mean IoU at pass@1 rises from 0.698 (SFT) to 0.732 (first band only), 0.761 (near-miss band only), and 0.782 (both). The gap between pass@10 and pass@1 falls from 15.5% to 5.2%. The paper has small inconsistencies between tables (0.777 to 0.782 for the full method). No peer-reviewed venue is named. **[fetched]** — [arXiv 2603.27448](https://arxiv.org/html/2603.27448v1)
- **PLLM (arXiv, February 2026) [2026].** Self-training of a CAD language model (CAD-Recode) on unlabeled ABC shapes. See section 7 for details. The relabeled-only baseline (program paired with its own execution, no augmentation) degraded from Chamfer 26.12 to 28.24, which the authors attribute to the training inputs drifting from the target distribution. Pairing the best program with the real input shape reached 10.28. **[fetched]** — [arXiv 2602.12561](https://arxiv.org/html/2602.12561v1)
- **Learning to Infer Graphics Programs from Hand-Drawn Images (Ellis et al.; NeurIPS 2018).** A network proposes one drawing primitive at a time, conditioned on the target image and the rendering of the primitives placed so far, with SMC over the proposals. It is trained on synthetic scenes sampled from the generator, which is a pure "fantasy" regime. **[recall]** — [arXiv 1707.09627](https://arxiv.org/abs/1707.09627)

### Inferences

- For a stepwise mesh policy, the direct analog of GCSL and CodeIt relabeling is: take every beam (successful or not), treat the mesh it actually produced as the target, and train on every prefix of that trace against that target. Intermediate meshes along the trace are also valid goals with shorter horizons.
- Random-trace imitation is already a form of this (a fantasy regime). The gain from relabeling search output would come from the changed distribution: traces are those the policy tends to produce when aiming at real targets, which is where its compounding errors live.
- The PLAD and PLLM results disagree on whether relabeled-only pairs help (LEST helped in PLAD, the comparable baseline hurt in PLLM). Both agree that keeping some pairs anchored on real targets matters. The safe design is a mix.
- GIFT's near-miss band is a hindsight variant that points the other way: the input is the wrong result and the label is the correct program. For a stepwise policy this maps to "from this near-miss state, what is the remaining edit", which is a repair signal.

### Gaps

- I found no source on LARC or ARC solvers other than CodeIt that use explicit hindsight relabeling. The LARC paper was not checked.
- HER's exact success-rate numbers were not re-verified.
- I found no work that applies hindsight relabeling to polygon-mesh modeling operations specifically.

## 3. Automatic curricula and goal generation

### Takeaway

All of these methods estimate, per goal, how well the current policy does, and then sample goals in a band that is neither solved nor hopeless. They differ in where the estimate comes from: a success-probability band (Goal GAN), an adversary paid for the solver's failure (asymmetric self-play, AMIGo), value-loss magnitude (PLR), or a pass/fail threshold on co-evolved environments (POET).

### Cited Findings

- **Goal GAN / Automatic Goal Generation (Florensa, Held, Geng, Abbeel; ICML 2018).** Goals of intermediate difficulty are defined as goals whose success probability under the current policy lies between two thresholds, P_min and P_max. A discriminator labels goals as in or out of that band and a generator is trained to produce goals in the band. The paper includes an ablation that trains the GAN on all attempted goals, to test whether the band filter matters. **[fetched, via search summary]** — [arXiv 1705.06366](https://arxiv.org/abs/1705.06366)
- **Asymmetric self-play for robotic manipulation (OpenAI; arXiv January 2021).** Alice acts in the environment and her final state becomes Bob's goal. Alice earns reward when her goal is valid and more when Bob fails. Bob earns sparse reward for matching the goal. Alice proposes up to 5 goals in sequence per episode. Goals are feasible by construction because Alice reached them. **[fetched]** — [arXiv 2101.04882](https://ar5iv.labs.arxiv.org/html/2101.04882)
- **Alice Behavioral Cloning (same paper).** When Bob fails, Alice's trajectory is relabeled with its final state as the goal and used as a demonstration for Bob. Bob's own successful episodes are not used as demonstrations. Without this term, Bob fails to solve any holdout task. Results are given only as figures. **[fetched]** — [arXiv 2101.04882](https://ar5iv.labs.arxiv.org/html/2101.04882)
- **AMIGo (Campero et al.; ICLR 2021).** A teacher proposes goals to a goal-conditioned student. The teacher is rewarded when the student reaches the goal but needs more than a threshold number of steps, and penalized when the goal is reached too fast or not at all. The threshold rises as the student improves. **[recall]** — [arXiv 2006.12122](https://arxiv.org/abs/2006.12122)
- **POET (Wang, Lehman, Clune, Stanley; 2019).** Environments and agents co-evolve. A mutated environment is admitted only if it passes a minimal criterion: not too easy and not too hard for the current agents. Agents are periodically transferred between environments. **[recall]** — [arXiv 1901.01753](https://arxiv.org/abs/1901.01753)
- **Prioritized Level Replay (Jiang, Grefenstette, Rocktäschel; ICML 2021 per recall).** Each training level is scored by the mean absolute GAE over its last trajectory, which equals the L1 value loss. Sampling mixes rank-based priority on that score with a staleness term. On Procgen (easy), test return was 128.3% of uniform sampling, and 176.4% when combined with UCB-DrAC. An implicit curriculum toward harder levels was shown on MiniGrid. **[fetched; venue from recall]** — [arXiv 2010.03934](https://ar5iv.labs.arxiv.org/html/2010.03934)
- **STP conjecturer (2025) [2025].** A second model proposes statements that are barely provable by the current prover, which roughly doubled the expert-iteration baseline. This is the same band idea applied to a search-plus-policy loop. **[fetched, via search summary]** — [arXiv 2502.00212](https://arxiv.org/html/2502.00212v4)
- **PLLM program augmentation (2026) [2026].** Found programs are expanded (operations appended, new workspaces spawned) or shortened (top-level booleans removed) before being executed into new training pairs. The maximum program length rose markedly once expanded programs entered the data. **[fetched]** — [arXiv 2602.12561](https://arxiv.org/html/2602.12561v1)
- **CodeIt mutation [2024].** Removing mutation of seed programs drops cumulative solved tasks from 59 to 20, the largest single ablation effect. **[fetched]** — [arXiv 2402.04858](https://arxiv.org/html/2402.04858v2)

### Inferences

- In a construction domain with a known generator of traces, the cheapest curriculum is over trace length and operation mix. Measure beam-search success rate per bucket (length, operation types, target complexity) and sample training targets from buckets with success between two thresholds. This is Goal GAN's band without the GAN.
- The asymmetric self-play construction maps directly: take a target the search just solved, append one to three more operations (or mutate one), and use the result as the new target. The ground-truth trace is known, which gives an Alice-style demonstration when the search fails. PLLM's expansion and CodeIt's mutation are instances of this and both report it as important.
- PLR's signal needs a value function. If a value or distance head exists, its error per target is a ready-made priority score.

### Gaps

- AMIGo and POET details come from recall and were not re-read.
- Goal GAN's quantitative gains were not extracted.
- I found no curriculum paper specific to 3D modeling sequences.

## 4. Learned value functions and distance-to-goal estimates for guiding search

### Takeaway

Where it was ablated, a learned value or cost-to-go beat policy-only search, and the gain grew with sequence length. The clearest case is Ellis et al. 2019 on CAD: value-guided SMC handled 3D programs up to 19 lines where the best ablation failed beyond 3 lines. The value input in every case is the executed state plus the goal, never the program text.

### Cited Findings

- **Write, Execute, Assess (Ellis, Nye, Pu, Sosa, Tenenbaum, Solar-Lezama; NeurIPS 2019): inputs.** Policy and value both take the spec (2D image or 3D voxels) and the REPL state, which is the rendered output of each partial program built so far. A CNN encodes the spec and each canvas, canvas encodings are summed, and a pointer network picks the next line by attending over existing partial results. The policy is not given program syntax. **[fetched]** — [arXiv 1906.04604](https://ar5iv.labs.arxiv.org/html/1906.04604)
- **Same paper: training.** The policy is pretrained by maximum likelihood on random programs sampled from the grammar. It is then fine-tuned with REINFORCE on rollouts with a binary reward (1 if the final program satisfies the spec). The value function is trained on the same rollouts as a binary classifier that predicts whether a partial state leads to success. CAD pretraining took about three days, and RL plus value training about five days on one GPU. **[fetched]** — [arXiv 1906.04604](https://ar5iv.labs.arxiv.org/html/1906.04604)
- **Same paper: search.** SMC samples next lines from the policy, executes them, and reweights particles by the value of the resulting state. Beam width or particle count is doubled until a 2-minute timeout. **[fetched]** — [arXiv 1906.04604](https://ar5iv.labs.arxiv.org/html/1906.04604)
- **Same paper: results.** The paper states that SMC achieves the highest test accuracy and that the value function is important for both beam search and SMC. Models were trained on scenes with up to 13 objects and tested on up to 30 (2D) or 20 (3D). SMC with value inferred programs up to 22 lines / 107 tokens in 2D and 19 lines / 102 tokens in 3D. The best ablations failed beyond 19 lines / 87 tokens in 2D and 3 lines / 19 tokens in 3D. On string editing, value-guided SMC solved the most tasks with about 10x fewer node expansions than prior approaches, and beam search with value beat beam search without it. Exact per-method IoU numbers appear only in plots. **[fetched]** — [arXiv 1906.04604](https://ar5iv.labs.arxiv.org/html/1906.04604)
- **DeepCubeA (Agostinelli, McAleer, Shmakov, Baldi; Nature Machine Intelligence 2019).** A deep network is trained by approximate value iteration to output the cost-to-go from a puzzle state to the fixed goal. Training states are produced by scrambling backward from the goal. The network is the heuristic in batch weighted A*. It solved 100% of 1,000 Rubik's cube test states and found a shortest path 60.3% of the time. On the 15 puzzle, 24 puzzle, and Lights Out it found a shortest path over 90% of the time. **[fetched, via search summary of the paper]** — [Nature MI 2019](https://doi.org/10.1038/s42256-019-0070-z)
  - Note: there is no policy network in DeepCubeA. The value alone guides search, with all successors expanded and evaluated in batches.
- **Policy-Guided Heuristic Search (Orseau and Lelis; AAAI 2021).** Best-first search orders nodes by φ(n) = η(n)·g(n)/π(n), where π is the policy probability of the path, g the path cost, and η a heuristic factor. With η = 1 this is LevinTS (policy only). The heuristic is learned by regression on solution depth from solved problems. **[fetched]** — [arXiv 2103.11505](https://ar5iv.labs.arxiv.org/html/2103.11505)
- **PHS results (1,000 test problems each, average expansions).**

  | Domain | PHS* (policy + heuristic) | LevinTS (policy only) | WA* w=1.5 (heuristic only) | A* |
  |---|---|---|---|---|
  | Sokoban | 1,000 solved, 1,522 | 1,000 solved, 2,640 | 1,000 solved, 3,729 | 995 solved, 8,697 |
  | The Witness | 1,000 solved, 782 (PHS_h: 408) | 1,000 solved, 520 | 999 solved, 18,345 | 878 solved, 9,022 |
  | Sliding tile | 1,000 solved, 2,867 | 9 solved | 1,000 solved, 1,990 | 3 solved |

  Policy-only search nearly failed on the sliding-tile puzzle, where a distance heuristic is easy to learn and long sequences are needed. **[fetched]** — [arXiv 2103.11505](https://ar5iv.labs.arxiv.org/html/2103.11505)
- **kSubS (Czechowski et al.; NeurIPS 2021).** A learned generator proposes subgoal states k steps ahead. Best-first search runs over subgoals with a learned value function, and a low-level policy fills in the steps. All parts are trained by imitation on offline trajectories. **[recall for the description; offline imitation training confirmed via search summary]** — [arXiv 2108.11204](https://arxiv.org/abs/2108.11204)
- **AdaSubS (Zawalski et al.; ICLR 2023 per recall).** Several subgoal generators are trained for different distances. Search tries the longest-distance generator first and a verifier network checks reachability. It beat hierarchical baselines on Sokoban and the Rubik's cube and set a state of the art on the INT prover. Rubik's cube training data was random paths of length 20 from the solved cube, reversed. **[fetched, via search summary]** — [arXiv 2206.00702](https://arxiv.org/abs/2206.00702)
- **What Matters in Hierarchical Search for Combinatorial Reasoning Problems? (ICLR 2024 workshop) [2024].** Subgoal methods beat low-level search mainly when value functions are hard to learn, action spaces are complex, the environment has dead ends, or data comes from diverse experts. Otherwise classical low-level search does at least as well. kSubS kept a 40-90% success rate with completely random values, and AdaSubS was nearly unaffected by value noise. **[fetched: abstract; noise numbers via search summary]** — [arXiv 2406.03361](https://arxiv.org/abs/2406.03361)

### Inferences

- The value function in Ellis et al. is cheap to add to an existing loop: it is a binary classifier on (target, current executed state) trained on whether rollouts from that state succeeded. Search rollouts already produce these labels, including from failures. This also makes failed search attempts useful as training data, which addresses the "successes only" weakness in section 1.
- A second cheap option follows from random-trace generation: every intermediate state in a random trace has a known upper bound on steps-to-goal (the remaining trace length). A regression head on that quantity is a DeepCubeA or PHS style distance estimate. It is an upper bound, not the true shortest distance, because random traces contain redundant operations.
- A geometric distance to the target (Chamfer, IoU) is a free heuristic but is not monotone along a correct build. A learned value can score a state as promising even when the geometric distance temporarily gets worse.
- The PHS sliding-tile result and the Ellis 3D result point the same way: policy-only search degrades sharply as sequences get long, and a value or heuristic term is what restores it.

### Gaps

- Exact IoU numbers for policy-only beam against value-guided beam in Ellis et al. 2019 are only in figures and could not be extracted.
- kSubS headline numbers were not retrieved.
- DeepCubeA's exact network input encoding and training-set details were not re-read from the paper.

## 5. Execution-guided synthesis: conditioning on the executed partial result against the target

### Takeaway

Conditioning the policy on the executed partial state together with the target is standard in this literature and is reported as a clear gain, especially for generalizing to longer programs than seen in training. Most systems feed the target and the current rendering as two separately encoded inputs. I did not find a clean ablation of explicit difference inputs.

### Cited Findings

- **Execution-Guided Neural Program Synthesis (Chen, Liu, Song; ICLR 2019).** Partial programs are executed during decoding and the synthesizer is conditioned on the resulting state in place of the original input. Together with ensembling, accuracy on Karel rose from about 77% to more than 90%. The share due to execution guidance alone was not isolated in what I retrieved. **[fetched, via search summary]** — [ICLR 2019 page](https://iclr.cc/virtual/2019/poster/760)
- **Write, Execute, Assess (NeurIPS 2019).** The policy sees only the spec and the rendered partial results, not program syntax. The paper notes that with a large enough time budget the no-REPL baseline becomes competitive with the ablated alternatives, but SMC with REPL and value is best, and the gap is largest on long 3D programs (see section 4). **[fetched]** — [arXiv 1906.04604](https://ar5iv.labs.arxiv.org/html/1906.04604)
- **Learning to Infer Graphics Programs (NeurIPS 2018).** The proposal network takes the target image and the current canvas rendering and proposes the next primitive. **[recall]** — [arXiv 1707.09627](https://arxiv.org/abs/1707.09627)
- **Synthesize, Execute and Debug (Gupta, Christensen, Chen, Song; NeurIPS 2020).** A neural debugger repairs a synthesized program using execution results, and reports a considerable reduction in the synthesizer's error rate on Karel. **[fetched, via search summary only]** — [arXiv 2007.08095](https://ar5iv.labs.arxiv.org/html/2007.08095)
- **GIFT (2026) [2026].** Training on rendered near-miss outputs paired with the correct program gave the larger of its two gains (0.698 to 0.761 mean IoU), which shows that exposure to imperfect executed states is valuable training signal. **[fetched]** — [arXiv 2603.27448](https://arxiv.org/html/2603.27448v1)

### Inferences

- A stepwise mesh policy that sees (current mesh, target shape) at every step is already execution-guided in the sense of these papers. The remaining lever is which states it sees during training. Random-trace imitation only shows states on a correct path. Search-generated states include off-path states, which is where the policy makes errors at test time.
- An explicit residual input (for example per-point or per-voxel signed difference between current and target) is plausible but I have no cited ablation for it.

### Gaps

- I found no primary-source ablation that compares difference images or residuals against separately encoded target and current state.
- The split of the Karel gain between execution guidance and ensembling was not retrieved from the paper.

## 6. Macro-actions, options, and library learning for long horizons

### Takeaway

The strongest evidence that learned macros shorten search comes from DreamCoder, where a program needing 32 primitive calls becomes 5 library calls and solve rates on text editing rise from 3.7% to 79.6%. Library learning reduces depth and the recognition model reduces breadth, and the two were shown to compound.

### Cited Findings

- **DreamCoder (Ellis et al.; arXiv 2020).** In the list-sorting example, the learned solution uses five library calls and is found in under 10 minutes. The same program in initial primitives has 32 calls, and the paper estimates over 10^72 years of brute-force search. The paper frames search cost as roughly breadth^depth, with the library cutting depth and the recognition model cutting breadth. **[fetched]** — [arXiv 2006.08381](https://ar5iv.labs.arxiv.org/html/2006.08381)
- **DreamCoder text editing.** On 108 SyGuS problems, 3.7% were solved within 10 minutes before learning (average 235 s) and 79.6% after (average 40 s). **[fetched]** — [arXiv 2006.08381](https://ar5iv.labs.arxiv.org/html/2006.08381)
- **DreamCoder ablations.** Removing either the recognition model or library formation reduces held-out solve rates. In LOGO graphics and tower building, no alternative solved more than 60% of held-out tasks while the full system came close to 100%. Library depth correlates with tasks solved (r = 0.79), and the recognition model yields deeper libraries. Training takes about a day on 20-100 CPUs. **[fetched]** — [arXiv 2006.08381](https://ar5iv.labs.arxiv.org/html/2006.08381)
- **Stitch (Bowers et al.; POPL 2023).** Corpus-guided top-down synthesis finds abstractions by branch-and-bound over a corpus of programs. It is reported as 3-4 orders of magnitude faster and 2 orders of magnitude less memory than DreamCoder's compression at comparable or better compression. **[fetched, via search summary]** — [arXiv 2211.16605](https://arxiv.org/abs/2211.16605)
- **LILO (Grand et al.; ICLR 2024) [2024].** Combines LLM-guided synthesis, Stitch compression, and auto-documentation of learned abstractions. It solves more tasks than DreamCoder on all three test domains (reported gains of +33.14 on REGEX and +20.42 on LOGO; the solve-rate table was not checked directly). The authors note DreamCoder needs more than two CPU-months per domain. **[fetched, via search summary]** — [arXiv 2310.19791](https://arxiv.org/abs/2310.19791)
- **Subgoal search as a learned alternative to macros.** kSubS and AdaSubS jump k steps at a time by generating subgoal states. The 2024 analysis found the benefit is conditional on hard-to-learn values, complex action spaces, or dead ends. **[fetched: abstract]** — [arXiv 2406.03361](https://arxiv.org/abs/2406.03361)

### Inferences

- Running a compression tool such as Stitch over the corpus of successful modeling traces would surface repeated operation patterns (for example a fixed inset-extrude-bevel sequence). Each one added as a single action shortens the depth the beam has to survive.
- Macros raise the branching factor. DreamCoder's result that the recognition model and the library must be learned together suggests a macro library helps only if the policy is retrained to predict macros well.
- Long macro-free modeling traces with continuous parameters may compress less well than symbolic programs, because exact repeats are rarer. Abstractions would need parameter holes.

### Gaps

- I found no study that measures macro learning on mesh-modeling or CAD operation sequences specifically. ShapeMOD (Jones et al., SIGGRAPH 2021) addresses macro discovery for shape programs, but it was not checked this session.
- LILO's exact solve-rate table was not verified.
- Options and skill-discovery work from RL (for example DIAYN) was not covered.

## 7. 2024-2026 results on 3D shape construction, CAD, or mesh modeling

### Takeaway

Recent work applies these loops to CAD code generation with large language or vision-language models, and both self-training and RL fine-tuning report gains. All of it targets CAD sketch-extrude programs. I found nothing from 2024-2026 that runs such a loop on stepwise polygon-mesh modeling operations with a small policy and beam search.

### Cited Findings

- **PLLM (Li et al., Brown / Toyota Research Institute; arXiv February 2026) [2026].** Starts from CAD-Recode trained on DeepCAD and adapts it to 75,000 unlabeled ABC shapes. Per shape it samples 10 programs (top-p 0.8, top-k 30, temperature 1.2), executes them, and keeps the lowest-Chamfer one, preferring the shorter program on ties. Kept programs are augmented by expansion and shortening and paired with their own executions. Six rounds of LoRA fine-tuning took about 150 hours. Final average Chamfer: 9.73 against 26.12 for the starting model. Chamfer fell for four rounds and then plateaued, which the authors attribute to the limited operation set. No venue is named. **[fetched]** — [arXiv 2602.12561](https://arxiv.org/html/2602.12561v1)
- **PLLM baselines [2026].** Best sample paired with its own execution, without augmentation: 28.24 (worse than the start). Best sample paired with the real input shape: 10.28. Training only on the top 20% of shapes per batch: 22.84, because low-performing shapes get no updates. **[fetched]** — [arXiv 2602.12561](https://arxiv.org/html/2602.12561v1)
- **GIFT (arXiv March 2026) [2026].** Offline sampling plus geometric feedback, described in section 2. Mean IoU 0.698 to 0.782 at pass@1 with no online RL. The paper cites, without re-running, higher numbers for RL-trained systems with different inputs: Cadrille-RL at 0.859 and GACO-CAD-RL at 0.864. **[fetched]** — [arXiv 2603.27448](https://arxiv.org/html/2603.27448v1)
- **CAD-RL (arXiv August 2025) [2025].** Chain-of-thought supervised cold start followed by RL post-training with three rewards covering executability, geometric accuracy, and a third criterion. **[search summary only, paper not read]** — [arXiv 2508.10118](https://arxiv.org/pdf/2508.10118)
- **ReCAD (AAAI) [2025 per search summary; year not verified].** RL framework using GRPO with parameterized code as off-policy guidance for editable parametric CAD from vision-language models. **[search summary only, paper not read]** — [AAAI proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/37544/41506)
- **Self-Training LLMs for Visual Program Synthesis with Visual Reinforcement (Khan et al.; 2024) [2024].** Reinforced self-training for visual programs using coarse reward from existing annotations. Not 3D, but it is the template several CAD papers follow. **[search summary only]** — [arXiv 2404.04627](https://arxiv.org/pdf/2404.04627)
- **CodeIt (ICML 2024) [2024]** and **STP (2025) [2025]** are the clearest recent non-3D examples of making the loop work. See sections 1 and 2.

### Inferences

- The CAD results suggest a recipe that has now been reproduced several times: sample many candidates, select by executed geometry, keep the best per target across rounds, add mutated or extended programs, and mix real-target pairs with self-consistent pairs.
- PLLM's top-20% baseline is a direct warning about training only on successes. It improves shapes that were already good and leaves the rest without signal.
- PLLM's plateau at round four, blamed on the operation set, suggests the loop converges to the limit of what the action vocabulary can express. Gains after that need new operations or macros.

### Gaps

- I found no 2024-2026 paper applying expert iteration, hindsight relabeling, or value-guided search to polygon-mesh modeling operations (extrude, inset, loop cut, and similar). This may be a real gap in the literature or a limit of the searches run.
- CAD-RL, ReCAD, Cadrille, and GACO-CAD were not read. Their numbers here come from search summaries or from GIFT's comparison table.
- GIFT and PLLM are arXiv preprints with no venue stated, and GIFT has small internal inconsistencies between tables.
