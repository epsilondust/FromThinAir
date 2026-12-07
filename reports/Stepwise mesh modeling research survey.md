# Prior research leaves stepwise quad modeling open

**Summary.** The notes found no published system that trains a policy to apply extrude, inset, and move-along-normal steps to a quad mesh, starting from a cube, and searches those steps toward a 3D target. The nearest neighbors each cover part of it. A 2025 preprint optimizes a sequence of 19 Blender-style operations from a unit cube by gradient descent, with no policy and no search ([Differentiable Operation Graph](https://arxiv.org/html/2508.17645v2)). A 2020 paper trains reinforcement learning agents that only drag existing cuboid corners and edge loops ([Lin et al.](https://ar5iv.labs.arxiv.org/html/2003.12397)). The Fusion 360 Gallery agents pair a small policy with search, on CAD solids instead of meshes ([Willis et al.](https://ar5iv.labs.arxiv.org/html/2010.02392)). The technique with the strongest evidence for transfer is a learned value function over the executed partial build, which took 3D program search from about 3 lines to 19 lines in one study ([Ellis et al. 2019](https://ar5iv.labs.arxiv.org/html/1906.04604)). The second is hindsight relabeling of every build the search produces, which accounted for 59 against 42 solved tasks in an ARC program-synthesis loop ([CodeIt](https://arxiv.org/html/2402.04858v2)). Two of the open problems have no direct answer in the literature read: scoring an inset on a flat face, and a principled stopping rule when the target cannot be matched exactly. The absence claims in this report rest on a limited number of searches and are weak evidence. Work from 2024 to 2026 carries the tag **[2024-2026]** throughout.

## Three neighbors come close, and none does the whole job

### Polygon operations and mesh-editing policies

The closest work on the action vocabulary is the Differentiable Operation Graph. It starts from a state such as a unit cube and composes operation nodes, including Extrude, Inset, LoopCut, Bevel, and Boolean. Each node has a learnable gate that blends its output with the prior state, and a gate near zero prunes the node. The only supervision is Chamfer distance to the target, plus staged length constraints and heavy penalties on invalid parameter combinations. The paper reports quad-based output with **99.9% of vertices at degree 4** across 503 test models ([arXiv 2508.17645](https://arxiv.org/html/2508.17645v2)). It is a per-target optimizer. It has no learned policy and no search over discrete builds. The useful reading for a policy-plus-beam system is that this optimizer could label real meshes with pseudo-ground-truth operation traces.

The closest work on the learning side is Lin et al. Their Prim-Agent starts from 27 cuboids in a 3x3x3 grid and drags corners or deletes cuboids over 300 steps. Their Mesh-Agent then drags edge-loop corners for 100 steps. Neither agent extrudes, insets, or cuts. Plain Double DQN without demonstrations performed worst. Training worked only after a greedy one-step-lookahead "virtual expert" and DAgger were added. The reward was the change in IoU plus a small parsimony term, and the agent learned to skip thin parts such as chair legs because their reward was too small ([Lin et al.](https://ar5iv.labs.arxiv.org/html/2003.12397)).

AutoPoly is the closest work on the search side, and it is 2D. Monte Carlo tree search picks topological actions, and differentiable rendering fits the geometry separately. One network proposes the next n topological actions, and a second predicts the resulting polygon to replace rollouts ([AutoPoly](https://arxiv.org/abs/2203.15233)). This split matters for insets, as a later section explains.

| Work | Year | What it does | Idea that could transfer |
|---|---|---|---|
| Differentiable Operation Graph **[2024-2026]** | 2025 | Gradient-optimizes a sequence of 19 polygon operations from a cube against Chamfer distance ([source](https://arxiv.org/html/2508.17645v2)) | Use it as a labeler for real meshes. Borrow its length penalty and its rule that cuts happen early. |
| Modeling 3D Shapes by Reinforcement Learning | 2020 | Two RL agents drag cuboid corners, then edge loops, toward a depth-map target ([source](https://ar5iv.labs.arxiv.org/html/2003.12397)) | A greedy lookahead expert plus DAgger. Act on loops or faces, never single vertices. |
| AutoPoly | 2022 | MCTS over topological actions, geometry fit by differentiable rendering, 2D only ([source](https://arxiv.org/abs/2203.15233)) | Search chooses the structure. An optimizer fits the amounts. Score the structure after the fit. |
| RL for mesh quality **[2024-2026]** | 2024 | Self-play RL applies local topological edits to triangle and quad meshes for element quality, with no target shape ([source](https://escholarship.org/content/qt9c52t8hp/qt9c52t8hp.pdf)) | Evidence that local topological actions can be learned. |
| VertexRegen **[2024-2026]** | 2025 | Generates a coarse triangle mesh, then vertex splits. Every prefix is a valid mesh ([source](https://arxiv.org/html/2508.09062v1)) | Evaluate quality against the fraction of steps completed. Mask invalid actions. |
| ARMesh **[2024-2026]** | 2025 | Reverses simplification down to a single point and generates splits from there ([source](https://arxiv.org/html/2509.20824v1)) | One universal start state for every shape. |

VertexRegen and ARMesh confirm two benefits of building by operations. Every intermediate state is a valid mesh, and early steps capture the global shape. They also carry a warning. VertexRegen needs its start mesh to be homeomorphic to the target ([ARMesh](https://arxiv.org/html/2509.20824v1)). A cube under extrude, inset, and move stays genus zero by the same logic, which is my inference from that limit. Targets with holes would need a bridge or delete operation.

### CAD sequence reconstruction

The Fusion 360 Gallery agents are the closest match for "small policy plus search toward a target." The state is two face-adjacency graphs, one for the current solid and one for the target. An action points at a start face and an end face of the target and names a Boolean operation. Search stops on exact match or after 100 environment steps. With a graph-network policy, random rollouts reached **67.54% exact reconstruction**, best-first search 63.48%, and beam search ranked by policy probability 61.22%. A uniform random agent with no learning reached 53.80% ([Willis et al.](https://ar5iv.labs.arxiv.org/html/2010.02392)). Two lessons follow. A beam ranked only by the policy's own probability lost to random sampling on exact recovery. A random-policy baseline under the same search is needed to separate what the policy learned from what the action space gives for free.

Zone graphs made that search space finite by deriving every candidate cut from the target, and a learned scorer ranked candidate extrusions about twice as well as a hand-built heuristic ([Xu et al.](https://ar5iv.labs.arxiv.org/html/2104.03900)). Later CAD work moved to language models that write code. The notes classify most of that line as autoregressive models that never see the geometry they have built. The stepwise mesh system belongs to the smaller family that executes each step and looks at the result.

| Work | Year | What it does | Idea that could transfer |
|---|---|---|---|
| Fusion 360 Gallery reconstruction | 2021 | Imitation-trained graph policy with random rollouts, beam, or best-first search over face-extrusion actions ([source](https://ar5iv.labs.arxiv.org/html/2010.02392)) | Point actions at features of the target. Report a random-policy baseline. |
| Zone graphs | 2021 | Partitions space by the target's faces and searches which zones to fill, with a learned scorer ([source](https://ar5iv.labs.arxiv.org/html/2104.03900)) | Derive candidate distances from the target. Label candidate steps positive, negative, or neutral from completions. |
| DeepCAD | 2021 | Decodes a fixed-length command sequence in one shot. Validity drops as sequences get longer ([source](https://ar5iv.labs.arxiv.org/html/2105.09492)) | A caution about one-shot long sequences. |
| SECAD-Net | 2023 | Self-supervised sketch-extrude cylinders with a differentiable union, fine-tuned per test shape ([source](https://ar5iv.labs.arxiv.org/html/2303.10613)) | Per-target fine-tuning as a last refinement. |
| CAD-SIGNet **[2024-2026]** | 2024 | Autoregressive design history from points. The predicted extrusion masks the points the sketch attends to ([source](https://ar5iv.labs.arxiv.org/html/2402.17678)) | Mask target points to the region an action can affect. Branch wide on the first token only. |
| CAD-Recode **[2024-2026]** | 2024 | Point cloud to CadQuery code, trained on one million procedural sequences ([source](https://arxiv.org/abs/2412.14042)) | Sample several candidates and keep the best by executed fit. |
| cadrille **[2024-2026]** | 2025 | Supervised training on synthetic programs, then RL fine-tuning on real shapes with reward 10·IoU and hard-example mining ([source](https://arxiv.org/html/2505.22914v3)) | Fine-tune on real targets that have no sequences, and mine the hard ones. |
| RLCAD **[2024-2026]** | 2025 | PPO over face-pair extrude and revolve actions with a hybrid reward of IoU, point distribution, normals, and embedding similarity ([source](https://arxiv.org/html/2503.18549v2)) | Add a normal-consistency term. Prune invalid actions by test execution. |
| CADReasoner **[2024-2026]** | 2026 | Rewrites a CadQuery program over several rounds, seeing target and current build overlaid ([source](https://arxiv.org/html/2603.29847v1)) | Feed an explicit difference signal. Train on the model's own imperfect rollouts. |

cadrille is the clearest evidence for fine-tuning on real targets. IoU on real CC3D scans rose to 67.9 against 60.5 for CAD-Recode ([cadrille](https://arxiv.org/html/2505.22914v3)).

### Shape program synthesis

"Write, Execute, Assess" matches the target system most closely in design. It executes each partial program and shows the rendered result, with the target, to both a policy and a value function. The value function is a binary classifier that predicts whether a partial state will lead to a satisfying program. Sequential Monte Carlo samples actions from the policy and reweights particles by the value. Training scenes had up to 13 objects. The full system solved 3D programs of up to **19 lines**, and the best ablation failed beyond about **3 lines** ([Ellis et al. 2019](https://ar5iv.labs.arxiv.org/html/1906.04604)).

PLAD supplies the bootstrapping recipe. It runs beam search on real shapes with no ground-truth programs, keeps the best program found per shape across all rounds, and retrains on those programs. On 3D CSG, REINFORCE reached IoU 53.4, and the best PLAD combination reached **74.3**. On 2D CSG, REINFORCE took about 36 hours to converge, and one PLAD variant matched it in about 1.1 hours ([PLAD](https://ar5iv.labs.arxiv.org/html/2011.13045)).

| Work | Year | What it does | Idea that could transfer |
|---|---|---|---|
| CSGNet | 2017 | Decodes CSG programs from an image or voxels, then tunes primitive parameters with Powell's method ([source](https://ar5iv.labs.arxiv.org/html/1712.08290)) | Hold the structure fixed and optimize the continuous amounts against the target. |
| Write, Execute, Assess | 2019 | Policy and value over executed partial programs, with value-reweighted search ([source](https://ar5iv.labs.arxiv.org/html/1906.04604)) | A success classifier on (target, partial build) that reweights the beam. |
| ShapeAssembly | 2020 | A language of cuboids attached to one another, capped at 12 leaf cuboids, with sub-programs inside bounding boxes ([source](https://ar5iv.labs.arxiv.org/html/2009.08026)) | Hierarchy keeps each sequence short. |
| PLAD | 2020 | Keeps the best program per real shape across rounds and retrains on three kinds of pairs ([source](https://ar5iv.labs.arxiv.org/html/2011.13045)) | Persist the best build per target. Mix real-target pairs with self-consistent pairs. |
| ShapeCoder | 2023 | Discovers reusable abstractions and uses e-graphs to find minimal equivalent programs ([source](https://arxiv.org/abs/2305.05661v1)) | Mine macros from successful builds. |
| Learning to Edit Visual Programs **[2024-2026]** | 2024 | An edit network proposes local edits to a population of programs, re-ranked by reconstruction ([source](https://ar5iv.labs.arxiv.org/html/2406.02383)) | A repair policy for finished builds. It helped most on out-of-distribution shapes, 60.8 to 70.9 IoU. |

## General agents write Blender code and miss exact structure

The systems that drive Blender split into two families. Trained models map a shape to a program. Training-free agents wrap a general language model in a render, critique, and edit loop. Almost all of them place and parameterize primitives or parts, and the notes found none that emits face-level polygon edits through a learned policy.

MeshCoder is the strongest trained system. It takes 16,384 points and writes a Blender Python script that rebuilds the object as named parts. Its vocabulary is primitives, sweeps, bridge loops, Booleans, and arrays. It reports voxel IoU of 86.75% against 67.62% for PLAD. It trains a part-level model first on about 10 million synthetic part programs, then labels about 1 million realistic objects with that part model, and keeps an object only when every part scores Chamfer distance below 5e-3 ([MeshCoder](https://arxiv.org/html/2508.14879v1)). That acceptance filter is a working instance of pseudo-labeling for 3D modeling code.

| Work | Year | What it does | Idea that could transfer |
|---|---|---|---|
| MeshCoder **[2024-2026]** | 2025 | Point cloud to part-based Blender Python with a 1B-parameter language model ([source](https://arxiv.org/html/2508.14879v1)) | Build each part in a normalized unit box. Train on parts first. Accept self-labeled data by a Chamfer threshold. |
| LL3M **[2024-2026]** | 2025 | Six language-model roles write and patch Blender code from text, with a render critic and a separate verifier ([source](https://arxiv.org/html/2508.08228v1)) | Split "name the defect" from "check the defect was fixed." |
| BlenderAlchemy **[2024-2026]** | 2024 | An edit generator proposes program edits, and a vision model compares renders and prunes ([source](https://arxiv.org/abs/2404.17672)) | Rank candidates pairwise instead of scoring each alone. |
| SceneCraft **[2024-2026]** | 2024 | Text to Blender scene scripts with a learned library of reusable functions ([source](https://arxiv.org/abs/2403.01248v1)) | Library learning to shorten later programs. |
| BlenderGym **[2024-2026]** | 2025 | 245 start-goal scene pairs scored by image and 3D metrics, with a study of generation against verification compute ([source](https://arxiv.org/html/2504.01786v1)) | Treat the split of compute between proposing and scoring as a tunable. |
| BlenderWorld **[2024-2026]** | 2026 | 223 tasks with 2,651 binary rubrics across 13 frontier models ([source](https://arxiv.org/abs/2610.23986)) | Evidence that general agents fail on accurate structure. |
| ViSculpt **[2024-2026]** | 2026 | Multi-agent system that edits an existing mesh in place through the Blender interface ([source](https://arxiv.org/abs/2608.24169)) | Local in-place edits as the action unit. |
| CADCodeVerify **[2024-2026]** | 2024 | A vision model questions the generated CAD object and returns corrections ([source](https://arxiv.org/html/2410.05340v2)) | Verification feedback improved point distance by 7.30%. |
| LLaMA-Mesh **[2024-2026]** | 2024 | A language model writes meshes as OBJ text. A 96-face example costs 1,280 tokens ([source](https://research.nvidia.com/labs/toronto-ai/LLaMA-Mesh)) | A counter-example. Token count grows with face count. |

The benchmark results support a specialized policy for exact shape matching. BlenderWorld's abstract reports that frontier models parse broad instructions well and struggle with fine-grained spatial coherence and accurate structural reproduction ([BlenderWorld](https://arxiv.org/abs/2610.23986)). Agents with a text goal verify with a vision critic. Systems with a geometric target verify with Chamfer distance and IoU. A target-shape builder belongs in the second group.

## Face-list generators learn artist topology at billion-parameter cost

Autoregressive mesh generators write vertices and faces directly as tokens. They are the main competing approach to producing artist-like meshes from a target point cloud, and they have grown fast. Reported face limits rose from about 800 for MeshAnything to 64K for Meshtron ([TreeMeshGPT](https://arxiv.org/html/2503.11629v1), [Meshtron](https://arxiv.org/abs/2412.09548)). The growth came from three stacked ideas: shorter serializations, hourglass transformers, and training on truncated windows with sliding-window inference.

| Work | Year | What it does | Idea that could transfer |
|---|---|---|---|
| MeshAnything V2 **[2024-2026]** | 2024 | Adjacent Mesh Tokenization halves sequence length ([source](https://arxiv.org/abs/2408.02555)) | Each new token refers to something just built. |
| BPT **[2024-2026]** | 2024 | Block indexing and patch aggregation cut length by about 75%, past 8K faces ([source](https://arxiv.org/abs/2411.07025)) | Locality in how elements are named. |
| Meshtron **[2024-2026]** | 2024 | Hourglass model with truncated training and sliding windows, up to 64K faces ([source](https://arxiv.org/abs/2412.09548)) | A local window plus a global target code. |
| Nautilus **[2024-2026]** | 2025 | Shell patches, 5,000 faces, and a local point feature from the 100 nearest points at each shell center ([source](https://arxiv.org/html/2501.14317v4)) | Give the policy the target points nearest the face it edits. |
| TreeMeshGPT **[2024-2026]** | 2025 | Tree traversal at two tokens per face. Success drops as sequences grow ([source](https://arxiv.org/html/2503.11629v1)) | A caution on length. |
| DeepMesh **[2024-2026]** | 2025 | 30K faces, with preference fine-tuning from 5,000 human-judged pairs ([source](https://arxiv.org/html/2503.15265v1)) | Preference pairs gated by a Chamfer threshold. |
| Mesh-RFT **[2024-2026]** | 2025 | Per-face masked preference optimization with a programmatic Topology Score ([source](https://arxiv.org/html/2505.16761v2)) | Local credit per face. Cheap quad-quality terms. |
| QuadGPT **[2024-2026]** | 2025 | First end-to-end quad-dominant generator, with a reward for long edge loops ([source](https://arxiv.org/html/2509.21420v2)) | Edge-loop length and quad-ring share as reward terms. |
| Mesh-Pro **[2024-2026]** | 2026 | Quad-dominant generator with online RL and a topology reward gated by Hausdorff distance ([source](https://arxiv.org/html/2603.00526)) | Zero the topology reward when the shape is wrong. |
| QuadLink **[2024-2026]** | 2026 | Predicts vertices and face centroids as anchors, then links them. Quad ratio 79.4% ([source](https://arxiv.org/html/2605.16813)) | Edge Flow Ratio as a comparison metric. |
| Q-MAGIC **[2024-2026]** | 2026 | Quad-only target, with patches ordered from singular vertices first ([source](https://arxiv.org/html/2610.19777)) | Organize the plan around where singular vertices sit. |
| MeshWeaver **[2024-2026]** | 2026 | One whole vertex per step from sparse voxel features, 16K faces, empty voxels masked ([source](https://arxiv.org/html/2606.04688v1)) | Restrict actions to positions near the target surface. |
| Dora **[2024-2026]** | 2024 | Samples half its points on edges whose dihedral angle exceeds 30 degrees ([source](https://arxiv.org/html/2412.17808v3)) | Sharp-edge sampling of the target. |
| NeurCross **[2024-2026]** | 2024 | Fits a signed distance function and a cross field per shape for quad extraction ([source](https://arxiv.org/html/2405.13745v3)) | A cross field tells which way loops should run. |
| CrossGen **[2024-2026]** | 2025 | Feed-forward cross field and signed distance in under one second ([source](https://arxiv.org/html/2506.07020v2)) | A fast field as a policy input or reward. |
| Point2Quad **[2024-2026]** | 2025 | Classifies candidate quads built from nearest neighbors ([source](https://arxiv.org/html/2504.19545v1)) | Propose candidates, then classify which to keep. |
| TopGen **[2024-2026]** | 2026 | Predicts structural lines and a cross field first, then extracts quads ([source](https://arxiv.org/html/2603.10606v1)) | Layout first, detail second. |
| Dmsh **[2024-2026]** | 2026 | Three soft actor-critic agents with hybrid discrete and continuous actions build all-quad engineering meshes ([source](https://arxiv.org/abs/2606.10601)) | Precedent for "pick a face, then pick an amount" with a curriculum. |

Three points from this line bear on the operation-based design. The first is cost. The quad generators use about 1.1B parameters, a 36,864-token window, and 1.3M quad-dominant training meshes ([QuadGPT](https://arxiv.org/html/2509.21420v2)). An operation creates several faces per step and keeps the mesh closed, which is why a small policy is plausible there. That comparison is my inference.

The second is validity. Mesh-Pro reports a broken ratio of 22% for itself, 50% for QuadGPT, and 91% for DeepMesh on dense inputs, with quad ratios between 64% and 81% ([Mesh-Pro](https://arxiv.org/html/2603.00526)). A cube edited by extrude and inset stays closed and quad-only by construction.

The third is what the direct generators have that an operation policy lacks. They learn where artists place loops and poles from over a million examples. Their reward terms are the cheapest way to import some of that prior. Mesh-RFT's Topology Score is 0.4 times quad ratio, plus 0.2 times angle quality, plus 0.3 times aspect ratio, plus 0.1 times adjacent consistency ([Mesh-RFT](https://arxiv.org/html/2505.16761v2)). Mesh-Pro's topology reward counts quad rings and quad lines and drops to zero when Hausdorff distance reaches 0.1 ([Mesh-Pro](https://arxiv.org/html/2603.00526)). The gate is the detail to copy, because it stops a policy from trading shape for neat loops. Every one of these rewards is a proxy. QuadGPT's authors say their programmatic reward cannot capture full artistic preference ([QuadGPT](https://arxiv.org/html/2509.21420v2)).

Several of these papers name the point-cloud encoder as the bottleneck for sharp features. DeepMesh says its conditioning misses fine detail, and Mesh-RFT attributes holes to encoder capacity ([DeepMesh](https://arxiv.org/html/2503.15265v1), [Mesh-RFT](https://arxiv.org/html/2505.16761v2)). The two fixes with evidence are dense sampling near sharp edges and local geometry features at the place being generated.

## Self-training loops work only when search beats the policy

Expert iteration trains a policy to imitate what search finds, and the improved policy then makes the next search stronger. The original paper states that the rate of learning depends on the gap between the policy and the search ([Anthony et al. 2017](https://arxiv.org/abs/1705.08439)). A beam ranked only by policy probability returns the policy's own most likely builds. Training on those builds mostly sharpens what the policy already does. That reading is an inference from the notes, and it is the most likely explanation when a round of training on successful builds gives no gain.

Two independent results show the weakest form of the loop stalling. In CodeIt **[2024-2026]**, the ablation that keeps only programs matching the target rose early and stagnated, with cumulative solved tasks falling from 59 to 42 out of 400 ([CodeIt](https://arxiv.org/html/2402.04858v2)). In theorem proving, the STP authors **[2024-2026]** state that expert iteration plateaus because new successes become scarce, and a model that proposes "barely provable" statements raised results to 28.5% from 13.2% ([STP](https://arxiv.org/html/2502.00212v4)).

### Hindsight relabeling

Relabeling turns every executed attempt into a correct training pair by treating the result reached as the goal. Goal-conditioned supervised learning relabels each state-action pair with states reached later in the same trajectory, and it found that limiting relabeling to nearby steps hurt ([GCSL](https://ar5iv.labs.arxiv.org/html/1912.06088)). CodeIt stores every valid program with its realized output as the new target. PLAD pairs each best program with its own executed shape. DreamCoder trains half on programs found for real tasks and half on sampled "fantasies" ([DreamCoder](https://ar5iv.labs.arxiv.org/html/2006.08381)).

The evidence disagrees on relabeled pairs used alone. PLAD's self-consistent pairs helped on 3D CSG. In PLLM **[2024-2026]**, the comparable baseline made things worse, moving Chamfer from 26.12 to 28.24, and the authors blame drift away from real target shapes. Pairing the best program with the real input reached 10.28. Training only on the top 20% of shapes reached 22.84, because weak shapes got no updates ([PLLM](https://arxiv.org/html/2602.12561v1)). Both papers agree that some pairs must stay anchored on real targets. A mix is the safe design.

GIFT **[2024-2026]** adds a repair signal. It renders near-miss outputs with IoU between 0.5 and 0.9 and pairs each with the correct program. That band alone raised mean IoU from 0.698 to 0.761 ([GIFT](https://arxiv.org/html/2603.27448v1)).

### Curricula and harder goals

Curriculum methods estimate how well the current policy does on each goal and sample goals that are neither solved nor hopeless. Goal GAN defines that band by two success-probability thresholds ([Florensa et al.](https://arxiv.org/abs/1705.06366)). Asymmetric self-play has one agent reach a state that becomes the other's goal, and when the second agent fails, the first agent's trajectory becomes a demonstration. Without that demonstration term, the solver failed every holdout task ([OpenAI 2021](https://ar5iv.labs.arxiv.org/html/2101.04882)). Prioritized Level Replay ranks levels by value-loss magnitude ([Jiang et al.](https://ar5iv.labs.arxiv.org/html/2010.03934)).

The construction-domain version is cheap. Take a target the search just solved, append or mutate one to three operations, and use the result as a new target with a known trace. PLLM's program expansion and CodeIt's mutation are instances. Removing mutation in CodeIt dropped solved tasks from 59 to 20, its largest ablation effect ([CodeIt](https://arxiv.org/html/2402.04858v2)).

### Value functions that guide search

Where a learned value was ablated, it beat policy-only search, and the gain grew with sequence length. Policy-guided heuristic search orders nodes by path cost and policy probability, scaled by a learned heuristic. On the sliding-tile puzzle, policy-only search solved **9 of 1,000** problems and the policy-plus-heuristic version solved all 1,000. The same paper doubles the search budget whenever a training round solves nothing new, which keeps search ahead of the policy ([Orseau and Lelis](https://ar5iv.labs.arxiv.org/html/2103.11505)). DeepCubeA uses a learned cost-to-go alone, trained on states scrambled backward from the goal ([DeepCubeA](https://doi.org/10.1038/s42256-019-0070-z)).

| Work | Year | What it does | Idea that could transfer |
|---|---|---|---|
| Expert Iteration | 2017 | Trains a policy on tree-search output ([source](https://arxiv.org/abs/1705.08439)) | The loop needs search to be clearly better than the policy. |
| GCSL | 2019 | Collect, relabel with reached states, imitate ([source](https://ar5iv.labs.arxiv.org/html/1912.06088)) | Relabel every prefix of every build at several horizons. |
| DeepCubeA | 2019 | Learned cost-to-go guides weighted A* ([source](https://doi.org/10.1038/s42256-019-0070-z)) | A steps-remaining head trained on generated traces. |
| DreamCoder | 2020 | Alternates search, library learning, and training on replays and fantasies ([source](https://ar5iv.labs.arxiv.org/html/2006.08381)) | A 50/50 mix of real-task and sampled pairs. Macros cut depth. |
| Policy-guided heuristic search | 2021 | Best-first search by policy probability and learned heuristic, with budget doubling ([source](https://ar5iv.labs.arxiv.org/html/2103.11505)) | Combine policy and value in the ranking. Double the budget on stalls. |
| Asymmetric self-play | 2021 | One agent sets goals by reaching them, and failures become demonstrations ([source](https://ar5iv.labs.arxiv.org/html/2101.04882)) | Extend solved targets by a few operations. |
| Prioritized Level Replay | 2020 | Samples training levels by value-loss magnitude ([source](https://ar5iv.labs.arxiv.org/html/2010.03934)) | Value error as a priority score for targets. |
| Stitch | 2022 | Fast abstraction discovery over a program corpus ([source](https://arxiv.org/abs/2211.16605)) | Mine macros from successful build traces. |
| CodeIt **[2024-2026]** | 2024 | Expert iteration with hindsight relabeling and prioritized replay on ARC ([source](https://arxiv.org/html/2402.04858v2)) | Relabel failures. Prioritize replay by closeness to real targets. |
| Hierarchical search analysis **[2024-2026]** | 2024 | Finds subgoal methods help mainly when values are hard to learn or dead ends exist ([source](https://arxiv.org/abs/2406.03361)) | Try plain value-guided search before subgoal search. |
| STP **[2024-2026]** | 2025 | A conjecturer proposes barely provable statements ([source](https://arxiv.org/html/2502.00212v4)) | Generate goals at the edge of current ability. |
| PLLM **[2024-2026]** | 2026 | Self-trains a CAD model on 75,000 unlabeled shapes over six rounds, Chamfer 26.12 to 9.73 ([source](https://arxiv.org/html/2602.12561v1)) | Best of 10 samples by executed fit, plus expanded and shortened programs. |
| GIFT **[2024-2026]** | 2026 | Offline sampling with geometric feedback and near-miss pairs ([source](https://arxiv.org/html/2603.27448v1)) | Near misses as repair training data. |

PLLM's gains stopped after four rounds, and its authors attribute the plateau to the limited operation set ([PLLM](https://arxiv.org/html/2602.12561v1)). A loop converges to what the action vocabulary can express. Gains after that point need new operations or macros.

## Five design questions and what prior work answers

### Showing the target and the partial build to the policy

Three patterns appear. The first encodes the current state and the target separately in a shared frame, as the Fusion 360 Gallery agents and the Ellis system do. The second uses one shared structure with per-element labels for target, canvas, and proposed action, as zone graphs do. The third feeds an explicit difference. CADReasoner renders the target in green and the current build in red in eight views. It also selects about 128 points per mesh that lie farthest from the other mesh and attaches to each the offset vector to the nearest point on the other surface ([CADReasoner](https://arxiv.org/html/2603.29847v1)).

The notes found no ablation that compares a difference input against two separate encodings. The difference input is plausible and untested. On the target side, the better-supported changes are sharp-edge sampling, normals, and local features. The two strongest quad generators feed normals with their points ([QuadGPT](https://arxiv.org/html/2509.21420v2)). For a small policy, the local route fits better than a large global latent: give each candidate face the target points nearest to it.

### Placing the first piece inside the target

Prior work mostly avoids a learned placement. Fusion 360 Gallery anchors the first body to faces of the target. Lin et al. start from a fixed grid that the agent shrinks. ShapeAssembly attaches every part to a bounding box at the root ([ShapeAssembly](https://ar5iv.labs.arxiv.org/html/2009.08026)). MeshCoder normalizes each part into a unit box, predicts there, and maps parameters back to world pose ([MeshCoder](https://arxiv.org/html/2508.14879v1)). The exception is CAD-SIGNet, which predicts the first plane and scale and hedges by taking the top-5 choices for the first token and top-1 after that ([CAD-SIGNet](https://ar5iv.labs.arxiv.org/html/2402.17678)). The pattern argues for a deterministic start derived from the target's bounding box, with the beam branching widely on the first step only.

### Scoring a partial build and deciding when to stop

Volumetric IoU is the usual score for solids, and Chamfer distance is used for point inputs and for choosing among candidates. Stopping is almost always exact match or budget exhausted, and the best state seen is returned. CADReasoner stops when improvement falls below a threshold. The Ellis system counts IoU at or above 0.9 as success and runs as an anytime search under a 2-minute limit. **The notes found no principled stopping rule for targets that the action language cannot match exactly.** Every system falls back to a budget.

Three refinements have support. RLCAD weights normal consistency at 0.2 alongside IoU ([RLCAD](https://arxiv.org/html/2503.18549v2)). CSGNet sharpens its Chamfer reward with an exponent of 20, which suggests raw distance gives weak signal late in a build ([CSGNet](https://ar5iv.labs.arxiv.org/html/1712.08290)). Lin et al.'s thin-part failure shows that a volume-delta reward with a parsimony term ignores small features. One caution on comparisons: the mesh-generation papers usually compute Chamfer and Hausdorff on only 1,024 points ([DeepMesh](https://arxiv.org/html/2503.15265v1)), which hides small sharp-feature errors.

### Long action sequences and large face counts

The mechanisms that recur are part decomposition, coarse-to-fine stages, semantic search state with a value function, iterative refinement, and macros. Every Blender-driving system that scales does it through parts or hierarchy. The notes found no method that scales a flat face-level operation sequence to large meshes, and no report of step counts beyond a few tens of topology-changing actions for a stepwise policy.

The length-generalization evidence favors keeping the policy's input as the executed mesh. The Ellis system trained on 13-object scenes and solved 20-object 3D scenes. Zone graphs start complex searches at width 15 and narrow by 0.5 per depth level ([Xu et al.](https://ar5iv.labs.arxiv.org/html/2104.03900)). DreamCoder shows what macros buy: a sorting program of 32 primitive calls became 5 library calls, and text-editing solve rates rose from 3.7% to 79.6% ([DreamCoder](https://ar5iv.labs.arxiv.org/html/2006.08381)). Macros also raise the branching factor, and DreamCoder's ablations show the policy must be retrained alongside the library.

One real-world number sets expectations. A MeshFlow biped of 1,012 faces took **5,759 recorded operations** ([MeshFlow slides](https://gfx.cse.taylor.edu/projects/meshflow/presentation.pdf)). Human traces run far longer than a minimal build.

### Actions that change structure and leave the shape alone

The notes found no paper that addresses this for a stepwise shape policy. Existing CAD action spaces avoid it by design, because every action is a complete shape-changing unit. An inset on a flat face changes no geometric score. A beam ranked by fit will rank it level with its parent and tend to drop it. The adjacent evidence points to four handles, and all four are inferences from that evidence.

The cheapest is a macro that binds the inset to its payoff, such as inset then extrude. The Differentiable Operation Graph result that Inset is paired with Extrude points the same way, per the notes. The second is lookahead scoring. AutoPoly judges a topological action after the geometry has been fit with the new topology. The third is a learned value. The Ellis value function scores whether a state will reach the target, and zone graphs label a candidate step negative when no completion from it succeeds. Both give credit that a current-fit score cannot. The fourth is a small per-step cost, as in Lin et al.'s 0.01 parsimony weight, to stop the policy from stacking neutral steps. Without that term or the local IoU term, their agent kept about three times as many primitives ([Lin et al.](https://ar5iv.labs.arxiv.org/html/2003.12397)).

## Real polygon modeling histories total a few recorded sessions

The notes found no large public dataset of polygon-mesh edit histories. The only recorded Blender operation traces located are from MeshFlow (2011), which instrumented Blender and captured five sequences of a few hours each ([SIGGRAPH archive](https://history.siggraph.org/learning/meshflow-interactive-visualization-of-mesh-construction-sequences-by-denning-kerr-and-pellacini/)). The authors' site links the data archives and states that source and data there are MIT licensed unless marked otherwise ([research page](https://gfx.cse.taylor.edu/research.md.html)). The Differentiable Operation Graph authors **[2024-2026]** had professional designers record 52 reference models, and the notes found no release ([arXiv 2508.17645](https://arxiv.org/html/2508.17645v2)).

Large human construction histories exist for CAD only. Fusion 360 Gallery has 8,625 sketch-and-extrude sequences ([GitHub](https://github.com/AutodeskAILab/Fusion360GalleryDataset)). DeepCAD has 178,238 command sequences ([DeepCAD](https://arxiv.org/pdf/2105.09492)). HistCAD **[2024-2026]** has 180,495 executable parametric histories ([HistCAD](https://arxiv.org/abs/2602.19171)). MeshCoder **[2024-2026]** has a dataset page for its synthetic shape-code pairs ([dataset](https://huggingface.co/datasets/InternRobotics/MeshCoderDataset)).

Three practical routes to realistic polygon traces remain. Record sessions with an instrumented Blender. Use the MeshFlow archives as a small validation set. Label existing low-poly meshes with an optimizer or with the policy's own search. Synthetic data elsewhere follows one recipe: sample programs with hand-set parameter distributions, execute them, and reject degenerate results. The notes found no work that makes synthetic sequences human-like by modeling human operation statistics. The Fusion 360 results give a measure of the gap. Training on fully synthetic data reached 48.35% exact reconstruction against 67.54% for human data ([Willis et al.](https://ar5iv.labs.arxiv.org/html/2010.02392)).

## What could not be verified from a primary source

**Absence claims.** The statements that no prior work combines extrude and inset operations with a learned policy and search, that no large polygon-history dataset exists, and that no paper handles shape-neutral actions all rest on a limited number of searches. A citation search on Lin et al. and on the Differentiable Operation Graph would be a stronger check.

**Works read only at abstract or search-summary level.** AutoPoly was verified from its abstract only, and its action list, reward, and results were not readable. The same limit applies to ViSculpt, BlenderWorld, EZBlender, CodeGen-3D, MeshRipple, MeshPad, Dmsh, the 2022 RL quad-meshing paper, ReACT, ReCAD, CAD-RL, SkexGen, Stitch, LILO, kSubS, AdaSubS, DeepCubeA, Goal GAN, and the Expert Iteration paper. ShapeCoder's objective and numbers were not read. PolyGen, MeshGPT, MeshXL, MeshAnything V1, PivotMesh, and EdgeRunner were described only through later papers that cite them.

**Claims from recall.** The notes mark these as prior knowledge that was not re-read: the AlphaGo Zero and AlphaZero training targets, Hindsight Experience Replay, AMIGo, POET, the 2018 graphics-program paper by Ellis et al., and the Expert Iteration detail about training on visit distributions. This report leaves out their numbers for that reason.

**Venues and dates.** Many venues were not confirmed on a fetched page. This applies to Fusion 360 Gallery, zone graphs, DeepCAD, Point2Cyl, SECAD-Net, CAD-SIGNet, Text2CAD, CSGNet, the Ellis 2019 paper, PLAD, and the 2024 edit paper. cadrille's ICLR 2026 listing comes from a search result. The notes give two dates for CADReasoner, February and March 2026, and its arXiv number points to March. PLLM and GIFT are preprints with no venue.

**Numbers flagged as uncertain in the notes.** CADReasoner's tables and text are not fully consistent. GIFT reports 0.777 and 0.782 for the same method in different tables. Dora's ablation table layout was ambiguous on fetch. TopGen marks scaled Jacobian as lower-is-better and should be read with care. QuadGPT and Mesh-Pro report their user-study scales inconsistently. Per-method IoU for the Ellis value ablation appears only in plots. All numbers in the mesh-generation tables are the papers' own and have not been replicated.

**Data and licenses.** The MeshFlow archives were not downloaded, and whether they replay in a current Blender is unknown. Only the MIT statement on the MeshFlow site was confirmed. Licenses for Fusion 360 Gallery, DeepCAD, ABC, HistCAD, MeshCoder, BlenderGym, and Infinigen were not confirmed. 3D-GPT, BlenderGPT, and BlenderMCP were not fetched and are left out of the tables.

## Conclusion

The literature suggests the system's design is sound and its weak point is the ranking signal. Executing every step and showing the result to the policy is the property that gave length generalization elsewhere. Ranking by the policy's own probability is the choice that lost to random rollouts in the one direct comparison. A value head and a relabeling loop reuse data the beam already produces, including its failures, and they address two of the six open problems together. The two problems without a direct published answer, insets on flat faces and a stopping rule for unmatchable targets, are where the project would be adding something new. The operation-based route also has a clear selling point against the billion-parameter generators: closed, quad-only output by construction, with a model small enough to train online.

The ranked list below orders techniques by how likely they are to help, judged by the strength of the cited evidence.

| Rank | Technique | Open problem it addresses | Main evidence |
|---|---|---|---|
| 1 | Train a success classifier on (target, executed partial build) from beam outcomes, and rank the beam by executed fit combined with that value | Ranking builds beyond the policy's own score. Also credits insets that pay off later. | 3 lines to 19 lines in 3D ([Ellis et al.](https://ar5iv.labs.arxiv.org/html/1906.04604)). 9 to 1,000 solved on sliding tile ([PHS](https://ar5iv.labs.arxiv.org/html/2103.11505)). |
| 2 | Relabel every beam output with the mesh it reached, keep the best build per real target across rounds, mix both kinds of pairs, and add targets made by extending solved builds | Making the model's own builds useful as training data | 59 against 42 solved ([CodeIt](https://arxiv.org/html/2402.04858v2)). IoU 53.4 to 74.3 ([PLAD](https://ar5iv.labs.arxiv.org/html/2011.13045)). Chamfer 26.12 to 9.73 ([PLLM](https://arxiv.org/html/2602.12561v1)). |
| 3 | Bind inset to its follow-up as a macro, or score a structural step after refitting the continuous amounts. Sample the target densely on sharp edges with normals. | Judging edge placement and insets | Topology and geometry split ([AutoPoly](https://arxiv.org/abs/2203.15233)). Post-search parameter tuning ([CSGNet](https://ar5iv.labs.arxiv.org/html/1712.08290)). Sharp-edge sampling ([Dora](https://arxiv.org/html/2412.17808v3)). Indirect evidence only. |
| 4 | Score with two-sided Chamfer plus normal consistency, accept within a tolerance, return the best state seen under a budget, and gate any topology reward on a distance threshold | A close-enough measure for targets that cannot be matched exactly | Hybrid reward ([RLCAD](https://arxiv.org/html/2503.18549v2)). Hausdorff gate ([Mesh-Pro](https://arxiv.org/html/2603.00526)). A principled rule is missing from the literature read. |
| 5 | Start from a box derived from the target's bounds in a normalized frame, and branch the beam widely on the first step only | Placing the first cube in a target | Unit-box part frames ([MeshCoder](https://arxiv.org/html/2508.14879v1)). Top-5 first token ([CAD-SIGNet](https://ar5iv.labs.arxiv.org/html/2402.17678)). |
| 6 | Build per part in normalized frames, mine macros from successful traces, narrow the beam with depth, and double the search budget when a round stalls | Long builds and large face counts | Part-wise code ([MeshCoder](https://arxiv.org/html/2508.14879v1)). 32 calls to 5 ([DreamCoder](https://ar5iv.labs.arxiv.org/html/2006.08381)). Width schedule ([zone graphs](https://ar5iv.labs.arxiv.org/html/2104.03900)). |
