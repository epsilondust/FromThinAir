# LLM and agent systems that drive 3D modeling tools, and datasets of mesh modeling histories

Notes compiled 2026-12-04. Items published in 2024-2026 carry the tag **[2024-2026]**. Each finding links to the page it came from. Where a detail came only from a search snippet or an abstract page, the entry says that.

## 1. Systems that drive Blender or write modeling code: input, output, training, verification

### Takeaway

The field splits into two families. Trained models (MeshCoder, CAD-Recode, CADReasoner) map a point cloud or images to a program, and they are trained on synthetic paired (shape, program) data. Training-free agents (LL3M, BlenderAlchemy, SceneCraft, BlenderGym systems, ViSculpt) wrap a general LLM in a render-critique-edit loop. Almost all of them place and parameterize primitives or parts, and very few emit polygon edit operations.

### Cited Findings

**MeshCoder [2024-2026]** (Dai et al., NeurIPS 2025)

- Input is a point cloud of 16,384 points at inference. Output is a Blender Python script that rebuilds the object as separate named semantic parts. The code carries no color. — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1), [NeurIPS 2025 page](https://neurips.cc/virtual/2025/poster/117054)
- The model is a triplane shape tokenizer (128 shape tokens) plus Llama-3.2-1B fine-tuned with LoRA. The loss is next-token cross-entropy on the code. Checkpoints are picked by lowest Chamfer Distance. — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1)
- Training has two stages. A part model trains first for 20 epochs on 64 A100 GPUs for about a week. The object model starts from the part model and trains for about 2 days. — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1)
- Reported averages against PLAD and Shape2Prog are Chamfer Distance 0.06 vs 1.87 vs 6.00 (times 10^-2) and voxel IoU 86.75% vs 67.62% vs 45.03%. — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1)
- Stated limits are a focus on human-made objects and weak coverage of organic forms. — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1)
- Model and dataset pages exist on Hugging Face. — [model](https://huggingface.co/InternRobotics/MeshCoder), [dataset](https://huggingface.co/datasets/InternRobotics/MeshCoderDataset)
- **Transferable idea:** train a part-level model first on cheap synthetic parts, then initialize the object-level model from it. Also the acceptance filter: keep an object for training only when every part reconstructs below a Chamfer threshold.

**LL3M [2024-2026]** (University of Chicago, arXiv August 2025)

- Input is a text prompt, optionally with a reference image. Output is commented Blender Python (`bpy`) code plus the mesh. — [arXiv 2508.08228](https://arxiv.org/html/2508.08228v1)
- Six roles share one code context: planner, retrieval, coding, critic, verification, and a user proxy. The critic renders five views and a vision-language model lists visual problems and fixes. The verification agent re-renders and checks that each critique was addressed. — [arXiv 2508.08228](https://arxiv.org/html/2508.08228v1)
- BlenderRAG is a retrieval database built from 1,729 Blender 4.4 documentation pages. With it, unique complex operations per object rose from about 1.2 to 5.9 and execution errors fell from about 3.3 to 2.4 on 17 objects. — [arXiv 2508.08228](https://arxiv.org/html/2508.08228v1)
- Runtime is about 4 minutes for initial creation, about 6 minutes for auto-refinement, and about 38 seconds per user edit. Comparisons against BlenderMCP are qualitative only. — [arXiv 2508.08228](https://arxiv.org/html/2508.08228v1)
- The vision critic can miss spatial artifacts such as a disconnected handle. — [arXiv 2508.08228](https://arxiv.org/html/2508.08228v1)
- Code is public as a Blender add-on plus a Python server. — [GitHub](https://github.com/threedle/ll3m)
- **Transferable idea:** split critique from verification. One step names defects from renders. A second step checks whether the edit fixed each named defect.

**BlenderAlchemy [2024-2026]** (Huang, Yang, Guibas; arXiv April 2024, ECCV 2024 per the ECVA link)

- Given a language or reference-image intent, it iteratively refines a Blender Python program. An edit generator proposes candidate program edits and a state evaluator (a vision-language model) compares renders and prunes them. The paper focuses on materials and lighting. — [arXiv 2404.17672](https://arxiv.org/abs/2404.17672), [ECVA paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/12578.pdf)
- **Transferable idea:** the generator plus evaluator search over program edits is the same shape as a policy plus value search. The evaluator ranks candidates pairwise from renders rather than scoring one candidate in isolation.

**SceneCraft [2024-2026]** (Hu et al., arXiv March 2024)

- It turns text into Blender Python that lays out scenes with up to a hundred assets. A vision-language model reviews renders and the script is refined. A library-learning step compiles common script functions into a reusable library. — [arXiv 2403.01248](https://arxiv.org/abs/2403.01248v1)
- **Transferable idea:** library learning. Frequent operation subsequences become named macros, which shortens later programs.

**BlenderGym [2024-2026]** (Gu, Huang, Je, Yang, Guibas; CVPR 2025 Highlight)

- 245 hand-made start-goal Blender scene pairs across five tasks: object placement, lighting, procedural material, blend shapes, and procedural geometry. Systems must reach the goal scene by editing Python code. Scoring uses image and 3D metrics against ground truth, with no human or model judge. — [CVPR 2025 open access](https://openaccess.thecvf.com/content/CVPR2025/html/Gu_BlenderGym_Benchmarking_Foundational_Model_Systems_for_Graphics_Editing_CVPR_2025_paper.html), [arXiv 2504.01786](https://arxiv.org/html/2504.01786v1)
- The paper studies inference scaling of the verifier. Scaled open-source verifiers can beat closed-source ones, and there is a best ratio for splitting compute between generation and verification. — [arXiv 2504.01786](https://arxiv.org/abs/2504.01786v1)
- **Transferable idea:** treat the generation to verification compute split as a tunable. The start-goal pair format is also the same task format as "current mesh plus target shape."

**BlenderWorld [2024-2026]** (arXiv October 2026)

- 223 tasks across architecture, products, natural environments, and scientific visualization. Inputs include text, images, video, and structured specifications. Scoring renders submitted Blender projects from multiple views against 2,651 binary rubrics plus holistic quality scores. — [arXiv 2610.23986](https://arxiv.org/abs/2610.23986)
- Thirteen frontier models were evaluated. The abstract page reports that models parse broad instructions well but struggle with fine-grained 3D spatial coherence and accurate structural reproduction. Top fused scores listed are 79.9, 73.0, and 67.7. — [arXiv 2610.23986](https://arxiv.org/abs/2610.23986)
- **Transferable idea:** evidence that general agents still fail on structural accuracy, which is the part a specialized operation policy with geometric search targets.

**ViSculpt [2024-2026]** (arXiv August 2026)

- A training-free multi-agent system that edits an existing mesh inside Blender. Multimodal agents watch the viewport and make localized edits through simulated GUI interactions. The stated goal is to preserve untouched regions, which script regeneration does not do. — [arXiv 2608.24169](https://arxiv.org/abs/2608.24169)
- **Transferable idea:** in-place local edits on an existing mesh as the action unit, instead of regenerating a script.

**EZBlender [2024-2026]** (arXiv January 2026) and **CodeGen-3D [2024-2026]** (IEEE Access 2026)

- EZBlender is a plan-and-ReAct Blender editing agent with an 85-episode benchmark and five evaluation dimensions. Its focus is natural-language scene editing. Detail comes from a search summary only. — [arXiv 2601.07143](https://arxiv.org/html/2601.07143v1)
- CodeGen-3D evaluates LLMs that write Blender Python to model objects, in zero-shot and iterative modes. Detail comes from a search summary only. — [SJSU ScholarWorks record](https://scholarworks.sjsu.edu/faculty_rsca/6835)

**CAD family (for contrast)**

- **CADCodeVerify [2024-2026]** (ICLR 2025): a vision-language model inspects the generated object through a question-generation and answering step and returns corrective feedback. With GPT-4 it reports a 7.30% reduction in point cloud distance and a 5.5% gain in compile rate. Its CADPrompt benchmark has 200 prompts paired with expert code. — [arXiv 2410.05340](https://arxiv.org/html/2410.05340v2), [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/81a934cd364e18ea6fdeaf57a93c17d4-Paper-Conference.pdf)
- **CAD-Coder [2024-2026]** (arXiv May 2025): text to CadQuery scripts, trained with chain-of-thought and a geometric reward. Executing the script checks validity. — [arXiv 2505.19713](https://arxiv.org/pdf/2505.19713)
- **CAD-Recode [2024-2026]** (ICCV 2025): point cloud to CadQuery Python. It fine-tunes Qwen2-1.5B with a light point cloud projector on one million procedurally generated CAD sequences. — [ICCV 2025 paper copy](https://orbilu.uni.lu/bitstream/10993/67036/1/CADRecode_ICCV_2025.pdf)
- **CADReasoner [2024-2026]** (arXiv, dated February 2026): one trained model rewrites the CadQuery program step by step. Each step sees multi-view images that overlay target (green) and previous render (red), a point cloud where each point carries its offset to the nearest surface of the other mesh, and the previous program text. — [arXiv 2603.29847](https://arxiv.org/html/2603.29847v1)
- CADReasoner trains on-policy. A seed model trains at step 1. Its imperfect one-step predictions on a held-out split become the refinement inputs for the next training round, then two-step rollouts, with final training on steps 1 to 3. — [arXiv 2603.29847](https://arxiv.org/html/2603.29847v1)
- CADReasoner gains from iteration, for example point cloud input on MCB: median Chamfer 1.03 to 0.52 and invalid rate 16.2% to 3.1% from step 1 to step 5. The fetched summary flagged that tables and text are not fully consistent, and the numbers should be rechecked. — [arXiv 2603.29847](https://arxiv.org/html/2603.29847v1)
- **Transferable idea (CADReasoner):** feed the policy an explicit difference signal between current and target (overlay images, per-point offsets) instead of two separate encodings. Train on the model's own imperfect intermediate states, which is a DAgger-style fix for the gap between random traces and states reached during search.

**LLaMA-Mesh [2024-2026]** (NVIDIA, arXiv November 2024)

- It writes a mesh as OBJ text and trains an LLM on it with no tokenizer change. Coordinates are quantized to integers to shorten sequences. All vertices come first, then all faces. A project-page example lists 64 vertices and 96 faces at 1,280 tokens. — [arXiv 2411.09595](https://arxiv.org/html/2411.09595v1), [project page](https://research.nvidia.com/labs/toronto-ai/LLaMA-Mesh)
- **Transferable idea:** limited. It is a counter-example: direct vertex and face emission scales token count with face count, where an operation sequence does not.

### Inferences

- Render-and-compare with a vision-language critic is the default verification for text-driven agents. Systems with a geometric target (MeshCoder, CAD-Recode, CADReasoner, BlenderGym) verify with Chamfer Distance and IoU instead. A target-shape setting belongs in the second group.
- CADReasoner is the closest published analog to an iterative "current state plus target, emit an edit" policy, though its action is a full program rewrite and its domain is CAD.
- BlenderWorld and BlenderGym both report that frontier general models remain weak on precise structure. That supports a small specialized policy plus search over a general agent for exact shape matching.

### Gaps

- 3D-GPT, BlenderGPT, BlenderMCP, L3GO, and Shap-Editor-style works were not fetched from primary sources in this session. From prior knowledge, unverified here: 3D-GPT (2023) has LLM agents choose and parameterize Infinigen procedural generator functions; BlenderGPT is an add-on that sends a prompt to an LLM and executes the returned `bpy` code with no verification loop; BlenderMCP exposes Blender scene inspection and code execution as tools to a chat model; Shap-Editor edits implicit latent representations and has no operation vocabulary.
- "MeshLLM" could not be resolved. One search result said a version of the MeshCoder paper uses the name MeshLLM for its model. A separate 2025 paper with that title may exist and was not checked.
- ViSculpt's concrete action set, benchmark size, and verification method are not on the abstract page. The PDF exceeded the fetch size limit.
- BlenderWorld's action interface and per-category geometry results are not on the abstract page. The PDF exceeded the fetch size limit. The model names in its result list were taken as returned and were not cross-checked.
- BlenderGym per-task numbers for procedural geometry were not retrieved.

## 2. Do any systems produce operation-level polygon edits, and what move vocabulary do they use?

### Takeaway

Two works found operate on polygon modeling operations directly. One 2025 preprint optimizes a sequence of 19 Blender-style operations (Extrude, Inset, LoopCut, Bevel and others) from a unit cube by gradient descent on Chamfer Distance. AutoPoly (2022) searches topological actions with MCTS and fits geometry with differentiable rendering, in 2D only. The LLM agent systems stay at primitive, modifier, and part level.

### Cited Findings

**Differentiable Operation Graph [2024-2026]** (Huang, Ni, Zhang; arXiv August 2025, no venue listed)

- It generates a design operation sequence, a step-by-step modeling history, for an arbitrary target shape. Operations are recast as differentiable units, and both continuous parameters (extrude height) and discrete ones (Boolean type) are optimized by gradients. — [arXiv 2508.17645](https://arxiv.org/abs/2508.17645)
- Named operations: Subdivision, Extrude, Bevel, Boolean, Inset, VertexDisplace, KnifeCut, LoopCut, Mirror, Twist, Stretch, Bend, SimpleDeform (Taper), Rotate, Scale, GlobalAffine, EdgeLoopAffine. The paper says 19 operations are integrated. — [arXiv 2508.17645 HTML](https://arxiv.org/html/2508.17645v2)
- The graph starts from an initial state such as a unit cube. Nodes compose in sequence. Each node has a learnable gate, a sigmoid that blends its output with the prior state, and gates near zero prune the node. Discrete choices use softmax-weighted parallel branches in training and argmax at inference. — [arXiv 2508.17645 HTML](https://arxiv.org/html/2508.17645v2)
- No ground-truth sequences are used. The only supervision is Chamfer Distance to the target, plus staged sequence-length constraints and heavily weighted penalties on invalid parameter combinations. KnifeCut and LoopCut are limited to the first 10 cycles. — [arXiv 2508.17645 HTML](https://arxiv.org/html/2508.17645v2)
- Evaluation used 503 models from BlenderKit, Free3D, and Sketchfab. Professional designers recorded 52 reference models for a step-rationality comparison. Output meshes are reported as quad-based with 99.9% of vertices at degree 4. — [arXiv 2508.17645 HTML](https://arxiv.org/html/2508.17645v2)
- The paper states that existing large operation-sequence datasets (ABC, DeepCAD, CAD-MLLM) cover mechanical parts only. — [arXiv 2508.17645](https://arxiv.org/abs/2508.17645) (statement seen in a search snippet of the PDF)
- No code or data release statement appeared in the fetched text. — [arXiv 2508.17645 HTML](https://arxiv.org/html/2508.17645v2)
- **Transferable idea:** this is the nearest prior work to cube-start operation sequences. Three pieces carry over: the operation list as a vocabulary reference, the length penalty and domain-rule penalties as search regularizers, and per-target optimization as a labeler that could turn real meshes into pseudo-ground-truth operation traces.

**AutoPoly** (Shen, Chen, van Kaick, Igarashi; arXiv March 2022, no venue listed on the arXiv page)

- Input is a silhouette image. Output is a polygonal mesh construction sequence made of topological actions and geometric actions. The work is framed in 2D. — [arXiv 2203.15233](https://arxiv.org/abs/2203.15233)
- MCTS selects topological actions and differentiable rendering sets geometric actions. The reward favors simpler shapes without self-intersection. — [arXiv 2203.15233](https://arxiv.org/abs/2203.15233)
- Two networks support the search. nFAP-Net predicts the next n topological actions and proposes candidates at MCTS expansion. WarpNet predicts the resulting polygon shape from the image and the topological actions, and it replaces costly rollouts in the simulation step. — [arXiv 2203.15233](https://arxiv.org/abs/2203.15233)
- **Transferable idea:** the discrete/continuous split. Search picks which operation and where. A continuous optimizer fits amounts such as extrude distance. A learned forward model stands in for rollouts.

**MeshCoder's vocabulary [2024-2026]**

- Custom Blender APIs: primitives (cube, cylinder, UV sphere, cone, torus), Translation (sweep a 2D section along a 3D trajectory), Bridge Loop (connect two 2D loops), Boolean (union, intersection, difference), Array (1D along a curve, 2D across a plane), Fill Grid, and dedicated Spoon and Fork generators. — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1)
- **Transferable idea:** sweep and bridge-loop are mid-level moves that sit between primitive placement and face-level edits. They cover tubes, handles, and lofted parts that take many extrudes to build.

**LL3M's vocabulary [2024-2026]**

- Generated code uses primitives, modifiers, `bmesh`, geometry nodes, shader nodes, instancing, and parenting. The paper does not name extrude or bevel as operations it relies on. — [arXiv 2508.08228](https://arxiv.org/html/2508.08228v1)

**Benchmarks**

- A search for a benchmark that tests extrude, inset, or loop cut operations returned none. BlenderWorld states that existing Blender benchmarks focus on narrower task classes. — [arXiv 2610.23986](https://arxiv.org/pdf/2610.23986)

### Inferences

- A learned policy over face-level polygon operations with search is thinly covered in the literature. The two neighbors are optimization-only (2508.17645) or 2D-only (AutoPoly).
- The 2508.17645 result that Inset is paired with Extrude, and that cuts are confined to early cycles, suggests a staged curriculum: topology-adding moves first, shaping moves later.

### Gaps

- AutoPoly's exact action list, training data source, and any data release are not on the abstract page.
- Runtime per shape for 2508.17645 was not in the readable part of the page. The last 13,000 characters were not read.
- ViSculpt may issue extrude or bevel through the GUI. This could not be confirmed.

## 3. Public datasets of modeling operation histories for polygon meshes

### Takeaway

No large public dataset of polygon-mesh edit histories was found. The only recorded Blender operation traces located are the small MeshFlow-era research sets, released under MIT. Large human construction histories exist for CAD only (Fusion 360 Gallery, DeepCAD, HistCAD).

### Cited Findings

**Polygon mesh histories**

- MeshFlow (Denning, Kerr, Pellacini; SIGGRAPH 2011) instrumented Blender to record every operation. The evaluation used five mesh sequences, each a few hours of modeling. — [SIGGRAPH history archive](https://history.siggraph.org/learning/meshflow-interactive-visualization-of-mesh-construction-sequences-by-denning-kerr-and-pellacini/)
- One MeshFlow sequence, a biped, has 1,012 faces, 3 hours 10 minutes of modeling, and 5,759 operations. — [MeshFlow slides](https://gfx.cse.taylor.edu/projects/meshflow/presentation.pdf)
- MeshFlow hierarchically clusters operations and lets viewers filter by operation type or by affected vertices. — [SIGGRAPH history archive](https://history.siggraph.org/learning/meshflow-interactive-visualization-of-mesh-construction-sequences-by-denning-kerr-and-pellacini/)
- The authors' site links `meshflow-bin-code-data.zip` and `studydata.zip` for MeshFlow and `bin-src-data.zip` for MeshGit. It states that source and data on the site are MIT licensed unless marked otherwise. — [gfx.cse.taylor.edu research page](https://gfx.cse.taylor.edu/research.md.html)
- 3DFlow (Denning, Tibaldo, Pellacini; 2015) summarizes low-poly and sculpting workflows from mesh snapshots alone. Its abstract says the datasets are released. No direct data link was found on the research page. — [SIGGRAPH history archive](https://history.siggraph.org/?p=112781), [gfx.cse.taylor.edu research page](https://gfx.cse.taylor.edu/research.md.html)
- MeshHisto encodes mesh differences as sequences of primitive editing operations for collaborative modeling. No data release was found. — [SIGGRAPH history archive](https://history.siggraph.org/?p=210393)
- The 2508.17645 authors had professional designers record 52 reference models. No release was found. **[2024-2026]** — [arXiv 2508.17645 HTML](https://arxiv.org/html/2508.17645v2)
- A community discussion notes that Blender logs every `bpy.ops` call to its Info panel and argues that a `bpy.ops` dataset is a missing counterpart to DeepCAD. This is a forum post and not a formal source. — [Hacker News mirror](https://hackernews-cn.vercel.app/item/47554130)
- Blender Studio's low-poly character course has 1.5 hours of commented video plus 12 hours of timelapse. It is a paid tutorial and not a structured dataset. — [Blender Studio](https://studio.blender.org/training/low-poly-character-creation/)
- A search for 2025 work that converts tutorial videos into mesh operation sequences returned nothing. — [AutoPoly, the nearest hit](https://arxiv.org/pdf/2203.15233)

**CAD histories (for contrast)**

- Fusion 360 Gallery: 8,625 human-designed sketch-and-extrude reconstruction sequences, 35,680 segmentation parts, and 8,251 assemblies with 154,468 parts. The repository points to a separate `LICENSE.md` for terms. — [GitHub](https://github.com/AutodeskAILab/Fusion360GalleryDataset)
- DeepCAD: 178,238 CAD designs as command sequences, extracted from ABC through Onshape's API and FeatureScript. — [arXiv 2105.09492](https://arxiv.org/pdf/2105.09492)
- ABC: about one million CAD designs collected from Onshape. — [arXiv 2105.09492](https://arxiv.org/pdf/2105.09492)
- HistCAD **[2024-2026]**: 180,495 executable parametric histories with sketch constraints, in Academic and Industrial collections. An edit counts as a success only when the rebuilt model reproduces the initial geometry, reaches the target dimension, and rebuilds through the full history. — [arXiv 2602.19171](https://arxiv.org/abs/2602.19171)

### Inferences

- MeshFlow's biped gives one concrete real-world ratio: about 5.7 operations per final face, across 5,759 steps. Human traces are far longer and more redundant than a minimal construction sequence, since they include selection, undo-like corrections, and vertex tweaks.
- The practical routes to realistic polygon traces are: record sessions with an instrumented Blender (the MeshFlow method), mine the MeshFlow zip files as a small validation set, or label existing low-poly meshes with an optimizer such as 2508.17645 or with the policy's own search (pseudo-labels, see section 4).

### Gaps

- The contents and format of the MeshFlow zip files were not downloaded or inspected. Whether they hold replayable operation logs for a current Blender version is unknown.
- No source was found for Blender telemetry datasets, SketchUp histories, Tinkercad histories, or Maya and 3ds Max session logs. Absence here reflects a limited number of searches.
- Autodesk Research work on modeling workflows and VisTrails-style provenance was not searched.
- Onshape public documents: the terms for bulk use were not checked.

## 4. Synthetic data generation for modeling sequences

### Takeaway

The standard recipe samples programs from the language with hand-set parameter distributions, executes them, and filters degenerate results. Works that close the gap to real shapes add a second stage: run the model on real or procedurally realistic shapes and keep its own verified predictions as new training pairs.

### Cited Findings

- MeshCoder's part data comes from the authors' own shape-code library with hand-defined parameter distributions. Counts are about 1.5M primitive, 3M Translation, 1.5M Bridge Loop, 1.5M Boolean, and 2.4M Array pairs, about 10M in total. **[2024-2026]** — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1)
- MeshCoder's object data comes from Infinigen-Indoor, modified to export parts and assemblies. It covers 41 categories and about 1M object-code pairs from 1.57M instances. Object code is produced by running the part model on each part and concatenating results. An object is kept only when every part scores Chamfer Distance below 5e-3. **[2024-2026]** — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1)
- MeshCoder normalizes each part into a unit box, predicts its code, then maps numeric parameters back to world pose. Parts are ordered bottom-to-top, left-to-right, front-to-back on a 32^3 grid. **[2024-2026]** — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1)
- CAD-Recode trains on one million procedurally generated CAD sequences. **[2024-2026]** — [ICCV 2025 paper copy](https://orbilu.uni.lu/bitstream/10993/67036/1/CADRecode_ICCV_2025.pdf)
- CADReasoner simulates scans for realism. It takes visible points from five orbit viewpoints, merges them, runs Screened Poisson reconstruction, and adds random holes. **[2024-2026]** — [arXiv 2603.29847](https://arxiv.org/html/2603.29847v1)
- CADReasoner builds refinement training data from its own imperfect predictions at each rollout depth, which keeps supervision on-policy. **[2024-2026]** — [arXiv 2603.29847](https://arxiv.org/html/2603.29847v1)
- PLAD (Jones, Walke, Ritchie; CVPR 2022) groups self-supervised program inference methods. Random programs sampled from the language give paired data. Self-training then runs the recognition model on real shapes and treats predicted programs as pseudo-labels. PLAD methods beat policy-gradient RL in accuracy and converge faster, and combining update types beats any single one. — [arXiv 2011.13045](https://arxiv.org/pdf/2011.13045), [project page](https://rkjones4.github.io/plad.html)
- PLAD's ShapeAssembly sampler rejects samples where any cuboid uniquely occupies fewer than 8 voxels. — [CVPR 2022 supplemental](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Jones_PLAD_Learning_To_CVPR_2022_supplemental.pdf)
- ShapeAssembly programs were extracted from PartNet shape structures, and a hierarchical sequence VAE was trained on them. — [arXiv 2009.08026](https://ar5iv.labs.arxiv.org/html/2009.08026)

### Inferences

- No surveyed work makes synthetic programs human-like by modeling human operation statistics. Realism comes from three other levers: hand-tuned parameter distributions, rejection of degenerate samples, and target shapes drawn from realistic sources (Infinigen, PartNet) that are labeled by the model itself.
- The strongest transferable recipe is PLAD-style bootstrapping. Train on random traces. Run search on real low-poly meshes. Keep the found sequences that reach the target within tolerance as new training pairs. Repeat. MeshCoder's object dataset is an instance of this with a Chamfer acceptance threshold.
- Canonical ordering (MeshCoder's spatial sort) removes label ambiguity when many operation orders build the same shape. A canonical order for operation traces would serve the same purpose.

### Gaps

- Infinigen's own generator design and license were not fetched this session.
- CAD-Recode's procedural generator rules (how sketches and extrudes are sampled and validated) were not read in detail.
- ShapeCoder was not covered by the search results.

## 5. Licensing of the datasets found

### Takeaway

Only one license was confirmed from a primary source: MIT for data hosted on the MeshFlow authors' site. The rest need a direct check of each license file.

### Cited Findings

- MeshFlow and MeshGit data: the hosting site states that all source and data directly available there is MIT licensed unless otherwise marked. — [gfx.cse.taylor.edu research page](https://gfx.cse.taylor.edu/research.md.html)
- Fusion 360 Gallery: the README says to refer to the dataset license in `LICENSE.md` and does not name it on the main page. — [GitHub](https://github.com/AutodeskAILab/Fusion360GalleryDataset)
- MeshCoder: the paper does not state a dataset license. A dataset card exists and was not read. **[2024-2026]** — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1), [dataset card](https://huggingface.co/datasets/InternRobotics/MeshCoderDataset)
- CADReasoner: code and model are linked, and the page gives no license terms for them or for DeepCAD, Fusion360, MCB, or CAD-Recode data. **[2024-2026]** — [arXiv 2603.29847](https://arxiv.org/html/2603.29847v1)
- Differentiable Operation Graph: no data or code release statement found. **[2024-2026]** — [arXiv 2508.17645 HTML](https://arxiv.org/html/2508.17645v2)

### Inferences

- The 503 evaluation meshes in 2508.17645 come from BlenderKit, Free3D, and Sketchfab, which carry mixed per-asset licenses. A similar real-mesh target set would need per-asset license tracking.

### Gaps

- Licenses for DeepCAD, ABC, HistCAD, CAD-Recode data, BlenderGym, BlenderWorld, PartNet, and Infinigen were not confirmed from primary sources. From prior knowledge, unverified here: the Fusion 360 Gallery license restricts use to non-commercial research, DeepCAD's repository is MIT, and Infinigen is BSD 3-Clause.

## 6. Coping with long sequences and many faces

### Takeaway

Every system that scales does so through part decomposition or hierarchy. None scales a flat face-level sequence to large meshes.

### Cited Findings

- MeshCoder infers each part independently in a normalized box and concatenates part code in a canonical spatial order. The paper mentions objects with more than 100 parts and gives no code-length limit or long-output method. **[2024-2026]** — [arXiv 2508.14879](https://arxiv.org/html/2508.14879v1)
- LL3M's planner splits the prompt into subtasks, and a shared code context lets the coding agent patch existing code instead of rewriting it. **[2024-2026]** — [arXiv 2508.08228](https://arxiv.org/html/2508.08228v1)
- SceneCraft compiles common functions into a reusable library and handles up to a hundred assets. **[2024-2026]** — [arXiv 2403.01248](https://arxiv.org/abs/2403.01248v1)
- The Differentiable Operation Graph prunes nodes through gates, applies staged length constraints, and confines cuts to the first 10 cycles. **[2024-2026]** — [arXiv 2508.17645 HTML](https://arxiv.org/html/2508.17645v2)
- MeshFlow clusters low-level operations hierarchically into higher-level steps, on traces of several thousand operations. — [SIGGRAPH history archive](https://history.siggraph.org/learning/meshflow-interactive-visualization-of-mesh-construction-sequences-by-denning-kerr-and-pellacini/)
- AutoPoly shortens search with an n-step action predictor that proposes several future topological actions at once. — [arXiv 2203.15233](https://arxiv.org/abs/2203.15233)
- CADReasoner bounds refinement with a step budget and an improvement threshold, and it uses a stochastic beam of 5 candidates per step. **[2024-2026]** — [arXiv 2603.29847](https://arxiv.org/html/2603.29847v1)
- LLaMA-Mesh's direct OBJ emission costs 1,280 tokens for a 96-face example, and long sequences can exceed context length. **[2024-2026]** — [project page](https://research.nvidia.com/labs/toronto-ai/LLaMA-Mesh), [arXiv 2411.09595](https://arxiv.org/html/2411.09595v1)
- ShapeAssembly uses a hierarchical sequence VAE over programs for part hierarchies. — [arXiv 2009.08026](https://ar5iv.labs.arxiv.org/html/2009.08026)

### Inferences

- For a cube-start search, the matching design is: segment the target into parts, run the search per part in a normalized frame, then place parts. This follows MeshCoder and keeps each search short.
- Macro moves reduce depth. Candidates supported by the surveyed work are learned libraries (SceneCraft), mid-level operators such as sweep and bridge loop (MeshCoder), and n-step action proposals (AutoPoly).
- MeshFlow-style clustering run in reverse could compress real human traces into the macro vocabulary a policy would train on.

### Gaps

- No source reported how success degrades with sequence length or face count for an operation-level method.
- How MeshCoder obtains the part segmentation of an unsegmented input point cloud at inference was not extracted.
