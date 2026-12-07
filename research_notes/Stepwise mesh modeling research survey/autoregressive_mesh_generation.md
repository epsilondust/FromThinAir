# Autoregressive and learned polygon mesh generation, learned quad meshing and retopology (as of December 2026)

Reading notes for the writer. Every work published in 2024, 2025, or 2026 carries a **[2024]**, **[2025]**, or **[2026]** tag. "Transfer" lines name the idea that could carry over to an operation-based builder (a policy that starts from a cube and applies extrude, inset, and move operations toward target surface points). Those lines are my inferences and are placed under Inferences. Numbers come from the papers' own tables and have not been independently replicated.

## 1. Tokenization, conditioning, face counts, and training scale of the face-by-face generators

### Takeaway
The field moved from 9 coordinate tokens per triangle (about 800 faces) to compressed, locality-preserving serializations at roughly 0.18 to 0.28 of that length, and from there to hourglass models with truncated training that reach 16K to 64K faces. Almost every model conditions on a point cloud through a Michelangelo-style or Hunyuan3D-style perceiver encoder with cross-attention, using between 4,096 and 49,152 points, and trains on 0.3M to 2M Objaverse-family meshes at around 0.5B to 1.1B parameters.

### Cited Findings

**Per-work summary table (figures as reported by each paper)**

| Work | Year, venue | Serialization | Condition | Reported face limit | Training data and scale |
|---|---|---|---|---|---|
| MeshAnything | 2024 | 9 tokens per face, VQ-VAE | point cloud | about 800 | not verified |
| MeshAnything V2 | 2024 arXiv | Adjacent Mesh Tokenization, about half the length | point cloud | "doubles" the prior limit | not verified |
| EdgeRunner | 2025 (cited as such) | half-edge adjacency traversal, about 0.47 ratio | point cloud, image | up to 4,000 | not verified |
| BPT | 2024 arXiv | block-wise indexing plus patch aggregation, about 0.26 ratio | point cloud, image | over 8K | "scaled mesh data" |
| Meshtron | 2024 arXiv | plain coordinates, 1024 levels, hourglass | point cloud | up to 64K | not verified |
| Nautilus | 2025 arXiv | shell patches, 0.275 ratio | point cloud (global plus local), image | 5,000 | 311K meshes, 500M params |
| TreeMeshGPT | 2025 arXiv | tree traversal, 2 tokens per face, about 0.22 | 8,192 points | 5,500 (7-bit), about 11,000 (9-bit) | about 75K Objaverse meshes |
| DeepMesh | 2025 arXiv | patches plus 3-level blocks, 0.28 ratio, 512 levels | 16,384 points | 30K | about 500K meshes, 0.5B and 1.1B params |
| Mesh Silksong | ICLR 2026 | each vertex tokenized once, about 0.22 | point cloud | not verified | not verified |
| Mesh-RFT | NeurIPS 2025 spotlight | uncompressed 9 tokens per face, 1024 levels, hourglass | 16,384 points | not stated; fine-tune set averages 5K | 2M meshes pretrain, 1.1B params |
| QuadGPT | ICLR 2026 | fixed 12 tokens per face, padded triangles | 40,960 points with normals | not stated; trains on 500 to 20,000 faces | 1.3M quad-dominant meshes, 1.1B params |
| Mesh-Pro | CVPR 2026 | 12-token faces with diagonal flag | 40,960 points | not visible | 1.3M quad-dominant meshes, 1.1B params |
| MeshWeaver | 2026 arXiv | one whole vertex per step, 0.18 ratio | sparse voxel features | 16K | about 800K meshes, 600M params |
| QuadLink | 2026 arXiv | vertices and face centroids as points | 49,152 points | not visible | about 400K quad-dominant meshes |
| Q-MAGIC | 2026 arXiv | singularity-first patches, relative offsets | 4,096 points | under 4,700 | 2,100 Thingi10K quad meshes |

**Individual findings**

- **[2024] MeshAnything** uses 9 tokens per face and is limited to about 800 faces, as described by a later paper. — [TreeMeshGPT](https://arxiv.org/html/2503.11629v1)
- **[2024] MeshAnything V2** introduces Adjacent Mesh Tokenization, which represents a face with a single new vertex wherever possible instead of three. The abstract says this halves the average sequence length and doubles the face limit of earlier models. — [MeshAnything V2 abstract](https://arxiv.org/abs/2408.02555)
- **[2024] MeshGPT** tokenizes meshes through face sorting and a VQ-VAE, then predicts the tokens with an autoregressive transformer. — [TreeMeshGPT](https://arxiv.org/html/2503.11629v1). It is credited with pioneering decoder-only autoregressive mesh generation. — [Nautilus](https://arxiv.org/html/2501.14317v4)
- **PolyGen (2020)** is described as an early autoregressive mesh model whose applications were limited to single-category datasets. — [Nautilus](https://arxiv.org/html/2501.14317v4)
- **[2024] PivotMesh** uses a VQ-VAE whose sequence length is 6 tokens per face in a controlled comparison. — [TreeMeshGPT](https://arxiv.org/html/2503.11629v1)
- **[2024] MeshXL** uses the plain scheme of discretized xyz tokens, 9 per face, with sorted vertices. Later work treats it as the "naive tokenization" baseline. — [VertexRegen](https://arxiv.org/html/2508.09062v1); [TreeMeshGPT](https://arxiv.org/html/2503.11629v1)
- **[2024/2025] EdgeRunner** uses adjacency-based tokenization and reaches up to 4,000 faces. — [TreeMeshGPT](https://arxiv.org/html/2503.11629v1). Its length ratio against 9 tokens per face is 0.47, against 0.46 for MeshAnything V2. — [VertexRegen](https://arxiv.org/html/2508.09062v1)
- **[2024] BPT (Blocked and Patchified Tokenization)** compresses sequences by about 75% through block-wise coordinate indexing and patch aggregation, and generates meshes exceeding 8K faces with point-cloud and image control. — [BPT abstract](https://arxiv.org/abs/2411.07025). DeepMesh reports BPT's ratio as 0.26 with a vocabulary of 40,960. — [DeepMesh](https://arxiv.org/html/2503.15265v1)
- **[2024] Meshtron** generates up to 64K faces at 1024-level coordinate resolution. It says earlier artist-like generators were limited to about 1.6K faces. It uses an hourglass architecture, truncated sequence training, sliding window inference, and a sampling strategy that enforces the order of mesh sequences. It reports over 50% less training memory and 2.5 times faster throughput. — [Meshtron abstract](https://arxiv.org/abs/2412.09548)
- **[2025] Nautilus** groups faces into "shells" around a center vertex, so that N faces need N+2 vertices instead of 3N. The ratio is 0.275, and 5,000 faces fit in about 12,000 tokens. It trains a 24-layer, roughly 500M-parameter decoder on 311K artist meshes with 4,096 input points, on 8 L40 GPUs for 2 weeks. — [Nautilus](https://arxiv.org/html/2501.14317v4)
- **[2025] TreeMeshGPT** builds a tree from triangle adjacency and traverses it depth-first. Each face costs two tokens, a ratio of about 22%. The 7-bit model handles 5,500 faces and the 9-bit model about 11,000. It conditions on 8,192 surface points encoded into 2,048 latent tokens, and trains on about 75,000 filtered Objaverse meshes. Its sequencing enforces consistent normal orientation. — [TreeMeshGPT](https://arxiv.org/html/2503.11629v1)
- **[2025] DeepMesh** quantizes to 512 levels, groups faces into local patches around a center vertex, and stores coordinates as offsets in three block levels. The ratio is 0.28 with a vocabulary of 4,736. It reaches 30K faces. It has a 500M and a 1.1B model, trained on about 500K meshes (filtered from about 800K, average 8K faces) on 128 A800 GPUs for 4 days. — [DeepMesh](https://arxiv.org/html/2503.15265v1)
- **[2025/2026] Mesh Silksong** (ICLR 2026, retitled "Topology-Preserved Auto-regressive Mesh Generation in the Manner of Weaving Silk") tokenizes each vertex only once by layering the vertices of each connected component and sorting them layer by layer. The ratio is about 0.22 against 0.26 for BPT. It claims manifold topology, watertight detection, and consistent face normals, and marks connected components with special tokens. — [Mesh Silksong](https://arxiv.org/html/2507.02477v3); [ICLR 2026 listing](https://iclr.cc/virtual/2026/poster/10007983)
- **[2025] Mesh-RFT** (NeurIPS 2025) uses uncompressed MeshXL-style sequences with a vocabulary of 1024, a 24-layer 1.1B-parameter hourglass (2-4-12-4-2), and a 36,864-token context window. A 5K-face mesh needs about 45K tokens. Pretraining used 2M meshes, filtered to about 800K for fine-tuning. — [Mesh-RFT](https://arxiv.org/html/2505.16761v2); [NeurIPS listing](https://neurips.cc/virtual/2025/poster/115575)
- **[2025] MeshRipple** introduces a topology-aligned face traversal with an explicit frontier, which concentrates the relevant tokens in the tail of the sequence, and conditions on point clouds through cross-attention. — [MeshRipple](https://arxiv.org/pdf/2512.07514v1) (seen only in a search summary)
- **[2026] MeshWeaver** (Tencent ARC Lab, June 2026) predicts one whole vertex per decoding step. A vertex is a tuple of multi-level voxel indices decoded coarse to fine. The ratio is 18%, against about 22% for coordinate-level methods. It trains a 600M LLaMA-style transformer on about 800K meshes filtered to 1K to 16K faces, with 7-bit quantization, on 8 GPUs for about 2 weeks. It reports Chamfer 0.116 against 0.140 for Mesh Silksong and 0.172 for BPT on Toys4K. Throughput is 30.7 tokens per second. — [MeshWeaver](https://arxiv.org/html/2606.04688v1)
- Other recent names seen as baselines in 2026 papers: FastMesh, MeshMosaic, and iFlame (interleaved full and linear attention). — [QuadLink](https://arxiv.org/html/2605.16813); [MeshWeaver](https://arxiv.org/html/2606.04688v1)

### Inferences
- **Transfer, locality.** Every successful compression scheme orders faces so that each new token refers to something generated moments ago (a shared edge, a patch center, a frontier). An operation sequence has the same property for free, because an extrude or inset always refers to an existing face. The equivalent design choice for a policy is how it names the face it acts on.
- **Transfer, canonical order.** The z-y-x sort gives these models a single target sequence per mesh. An operation-based dataset has many valid construction orders per shape, and the direct-generation line suggests that fixing one canonical order matters for stable training.
- **Difference, sequence length.** A face-list model spends 2 to 12 tokens per face and needs hundreds of millions of parameters to hold a 36K-token context. A modeling operation can create several faces at once and keep the mesh valid by construction, which is why a small policy is plausible there.
- **Difference, validity.** Direct generators can emit holes, flipped normals, and non-manifold edges. Several papers add special machinery to prevent this (Silksong's topology-preserving order, TreeMeshGPT's normal enforcement, Mesh-Pro's ray reward). Operations on a closed quad cube preserve manifoldness and quad-only structure without any of that.

### Gaps
- PolyGen, MeshGPT, MeshXL, MeshAnything V1, PivotMesh, and EdgeRunner were not read from their primary sources in this session. The facts above come from later papers that cite them. From background knowledge, not verified here: PolyGen (ICML 2020) generates vertices first and then faces with a pointer network and can output n-gons; MeshGPT appeared at CVPR 2024; MeshXL at NeurIPS 2024; EdgeRunner at ICLR 2025.
- Venues for MeshAnything V2, BPT, Meshtron, Nautilus, TreeMeshGPT, and DeepMesh were not stated on the pages read. Only the arXiv listing is confirmed.
- MeshAnything V2's exact face limit (commonly quoted as 1,600) and its point count were not on the abstract page.
- Mesh Silksong's face limit, data size, and point count were not retrieved.
- Mesh-Pro's face-count distribution and limitations sit in an appendix that was not read.

## 2. Native quad output and how topology quality is evaluated

### Takeaway
Native quad-dominant generation started with QuadGPT in late 2025 and now includes Mesh-Pro, QuadLink, and the quad-only Q-MAGIC. Evaluation of topology is still weak: the common numbers are quad ratio, broken or boundary-edge ratio, a small expert user study, and a few programmatic edge-flow counts (quad rings, quad lines, edge flow ratio, scaled Jacobian, singularity rate).

### Cited Findings
- **[2025/2026] QuadGPT** (Tencent Hunyuan and HKUST, ICLR 2026) is presented as the first autoregressive model to generate quad-dominant meshes end to end. Each face is a fixed 12-token block. A quad is 4 vertices times 3 coordinates. A triangle is three padding tokens followed by 9 coordinate tokens, and the model infers the face type from the padding. Quantization is 1024 levels. — [QuadGPT](https://arxiv.org/html/2509.21420v2); [ICLR 2026 listing](https://iclr.cc/virtual/2026/poster/10007410)
- QuadGPT trains on about 1.3M quad-dominant models, obtained partly by triangle-to-quad conversion with multi-stage filtering, with meshes of 500 to 20,000 faces. A learnable embedding of a quad-dominance parameter r in [0, 1] drives a triangle-to-quad curriculum. Its metrics are Chamfer, Hausdorff, Quad Ratio, and an expert-ranked user study. Baselines are triangle generators with PyMeshLab tri-to-quad conversion and QuadriFlow. — [QuadGPT](https://arxiv.org/html/2509.21420v2)
- QuadGPT's stated limitations: failures on noisy point clouds from AI-generated shapes (fractures, especially at sharp features), no working polygon-count control, and a programmatic reward that cannot capture full artistic preference. — [QuadGPT](https://arxiv.org/html/2509.21420v2)
- **[2026] Mesh-Pro** (Tencent Hunyuan, CVPR 2026) uses a diagonal-aware tokenization: triangles are padded with three special tokens, and quads encode their internal diagonal as a flag offset on the fourth vertex. Its metrics add Broken Ratio (BR) to CD, HD, QR, and a user study. On dense inputs it reports BR 22% and QR 81%, against 50% and 78% for QuadGPT, 40% and 65% for Mesh-RFT, and 91% and 64% for DeepMesh. — [Mesh-Pro](https://arxiv.org/html/2603.00526); [CVPR 2026 listing](https://cvpr.thecvf.com/virtual/2026/poster/39044)
- **[2026] QuadLink** (arXiv 2605.16813) is a two-stage autoregressive method for quad-dominant meshes. Stage one predicts anchor points, which are mesh vertices and face centroids, each as three axis-aware coordinate tokens. Faces are not serialized, and length is about 3(V + F) tokens. It reports Quad Ratio 79.4% and an Edge Flow Ratio of 0.714, plus a 26-participant user study scoring neatness, artistry, shape fidelity, and topology. Field-aligned remeshers score 100% quad ratio, which the paper calls saturated. — [QuadLink](https://arxiv.org/html/2605.16813)
- QuadLink trains on about 400K quad-dominant models, produced from artist triangle meshes by a "Tri-to-Quad Operator" with geometry prefiltering and global merge selection. It reimplemented QuadGPT and Mesh-Pro because no public code was available. — [QuadLink](https://arxiv.org/html/2605.16813)
- **[2026] Q-MAGIC** (arXiv 2610.19777, October 2026) targets quad-only output. It notes that QuadGPT and Mesh-Pro are quad-dominant, not quad-only. Patch centers are chosen from singular vertices (valence other than 4) first. Consecutive faces that share a vertex append only two new vertices. Geometry is encoded as circular relative offsets. Average length is 12,655 tokens, a ratio of 0.29 against QuadGPT. — [Q-MAGIC](https://arxiv.org/html/2610.19777)
- Q-MAGIC trains on only 2,100 all-quad Thingi10K meshes simplified to under 4,700 faces. Its metrics are scaled Jacobian, watertightness, manifoldness, singularity rate, CD, HD, and a 50-tester user study. Starting patches at singularities instead of random vertices changes scaled Jacobian from 0.8862 to 0.9829 and Chamfer from 0.2202 to 0.0684. Quad-only output is not formally guaranteed. — [Q-MAGIC](https://arxiv.org/html/2610.19777)
- **[2025] Mesh-RFT** scores topology on triangle output by first merging triangles to quads, then computing a Topology Score from quad ratio (weight 0.4), angle quality (0.2), aspect ratio (0.3), and adjacent consistency (0.1). — [Mesh-RFT](https://arxiv.org/html/2505.16761v2)
- **[2025] DeepMesh** states that no existing model scores mesh visual quality, and relies on volunteers who judge wireframe regularity and surface detail. — [DeepMesh](https://arxiv.org/html/2503.15265v1)
- **[2025] Nautilus** reports a user study with 20 questions and 38 respondents. — [Nautilus](https://arxiv.org/html/2501.14317v4)
- User-study reporting is inconsistent inside several papers. QuadGPT gives the scale as 0 to 5, 0 to 4, and 0 to 2 in different tables. Mesh-Pro describes the study as rankings in one section and 1 to 5 scores in another. — [QuadGPT](https://arxiv.org/html/2509.21420v2); [Mesh-Pro](https://arxiv.org/html/2603.00526)

### Inferences
- **Strength of the direct line.** These models learn where artists place loops, poles, and density from over a million examples. That prior is the thing an operation-based policy would have to get from somewhere else, such as a reward or a set of recorded modeling sessions.
- **Transfer, metrics.** The programmatic edge-flow measures (quad rings, quad lines, fracture count, Edge Flow Ratio, singularity rate, scaled Jacobian, the four Topology Score terms) are all cheap to compute on a quad mesh. They can serve as evaluation metrics or as reward terms for a policy, and they allow a like-for-like comparison with QuadGPT-class results.
- **Transfer, singularities first.** Q-MAGIC's ablation says that organizing the sequence around singular vertices matters a great deal. Extrude and inset are exactly the operations that create singular vertices, which suggests that a target's singularity layout is a natural description of the operation plan.
- **Difference.** A cube modified by extrude and inset is quad-only by construction. The direct generators reach 76% to 81% quads and still report 22% to 50% broken outputs on hard inputs.

### Gaps
- The exact definition of Edge Flow Ratio (QuadLink) and of singularity rate (Q-MAGIC) was not captured.
- No paper was found that validates any automatic topology metric against professional artist judgment at scale.
- Whether PolyGen's n-gon output was ever evaluated for quad quality is unverified.

## 3. Scaling to large face counts and the reported limits

### Takeaway
Scale came from three stacked ideas: shorter sequences (compression to about 0.2 to 0.3), hourglass transformers that pool tokens per vertex and per face, and truncated-window training with sliding-window inference. The highest verified claim is Meshtron's 64K faces. Truly coarse-to-fine generation exists only in the progressive-mesh line (section 7) and is far behind on face count.

### Cited Findings
- Reported face limits: MeshAnything about 800; EdgeRunner 4,000; Nautilus 5,000; TreeMeshGPT 5,500 (7-bit) and about 11,000 (9-bit); BPT over 8K; MeshWeaver 16K; DeepMesh 30K; Meshtron 64K. — [TreeMeshGPT](https://arxiv.org/html/2503.11629v1); [Nautilus](https://arxiv.org/html/2501.14317v4); [BPT](https://arxiv.org/abs/2411.07025); [MeshWeaver](https://arxiv.org/html/2606.04688v1); [DeepMesh](https://arxiv.org/html/2503.15265v1); [Meshtron](https://arxiv.org/abs/2412.09548)
- **[2024] Meshtron** combines an hourglass architecture, truncated sequence training, and sliding window inference. — [Meshtron](https://arxiv.org/abs/2412.09548)
- **[2025] DeepMesh** uses an hourglass transformer with shortening factor 3 and says it saves 50% memory. It trains on truncated context windows of 9K tokens, and groups meshes by face count so each batch has similar lengths. A mesh over 30K faces takes at least 10 minutes to generate. — [DeepMesh](https://arxiv.org/html/2503.15265v1)
- **[2025] Mesh-RFT** trains on fixed-length truncated segments with a 36,864-token window. At inference the sliding window starts once 40% of the window is filled and keeps the most recent 30% of tokens. It runs at about 40 tokens per second, and generating 80K meshes took about 2 days on 64 GPUs. — [Mesh-RFT](https://arxiv.org/html/2505.16761v2)
- **[2025/2026] QuadGPT** uses a three-stage hourglass with downsampling factors 3 and then 4, 36,864-token truncated segments, and about 230 tokens per second on one A100. Pretraining took 64 A100 GPUs for 7 days. — [QuadGPT](https://arxiv.org/html/2509.21420v2)
- **[2026] Mesh-Pro** uses the same 36,864-token window with hourglass factors 4 and 3, and reaches about 310 tokens per second with KV caching and CUDA graphs. — [Mesh-Pro](https://arxiv.org/html/2603.00526)
- **[2025] TreeMeshGPT** reports that success rate drops as sequence length grows. — [TreeMeshGPT](https://arxiv.org/html/2503.11629v1)
- **[2026] MeshWeaver** masks empty voxels at inference so that predicted vertices stay near the input surface. — [MeshWeaver](https://arxiv.org/html/2606.04688v1)
- **[2026] Q-MAGIC** lists cost growing with sequence length and missing global connectivity across locally generated regions as limitations. — [Q-MAGIC](https://arxiv.org/html/2610.19777)

### Inferences
- **Weakness of the direct line.** A sliding window means the model no longer sees the start of the mesh while it writes the end. Global structure such as symmetry and long edge loops then depends on the condition encoder alone. Q-MAGIC and Mesh-RFT both list global or long-range defects as open problems.
- **Transfer, local observation.** The window idea maps to a policy that observes only the neighborhood of the face it is editing plus a global target embedding. The direct line shows this works for local detail and is weak for global coherence.
- **Difference, coarse to fine.** Starting from a cube is coarse-to-fine by nature. The global layout is fixed early in few steps, and a stopped run still leaves a valid mesh. Face-list models have no valid intermediate state.
- **Transfer, surface masking.** MeshWeaver's masking of empty voxels is a cheap way to restrict the action space to positions near the target surface. A move-face action can be constrained the same way.

### Gaps
- Meshtron's detailed numbers (window size, parameter count, training data, point count) were not read from the full paper.
- No verified claim above 64K faces was found for a face-by-face generator.

## 4. Conditioning on the target shape

### Takeaway
The standard recipe is a perceiver-style point-cloud encoder (Michelangelo or the Hunyuan3D encoder) injected by cross-attention, with 4K to 49K points and often normals. Several papers name the encoder as the bottleneck for sharp features and thin parts, and the fixes that worked are dense sampling near sharp edges (Dora) and local geometry features next to the place being generated (Nautilus, MeshWeaver).

### Cited Findings
- Point counts and encoders by work:
  - TreeMeshGPT: 8,192 points, cross-attention encoder to 2,048 latent tokens, normals not mentioned. — [TreeMeshGPT](https://arxiv.org/html/2503.11629v1)
  - Nautilus: 4,096 points, Michelangelo global encoder plus a local encoder. — [Nautilus](https://arxiv.org/html/2501.14317v4)
  - DeepMesh: 20K sampled, 16,384 selected, jointly trained Michelangelo-based perceiver. — [DeepMesh](https://arxiv.org/html/2503.15265v1)
  - Mesh-RFT: 50K subsampled to 16,384, Hunyuan3D 2.0 encoder. — [Mesh-RFT](https://arxiv.org/html/2505.16761v2)
  - QuadGPT: 40,960 points with normals (6 values per point), pretrained Michelangelo encoder, random perturbation augmentation. — [QuadGPT](https://arxiv.org/html/2509.21420v2)
  - Mesh-Pro: 40,960 points, Michelangelo-based encoder. — [Mesh-Pro](https://arxiv.org/html/2603.00526)
  - QuadLink: 49,152 points into 4,096 latent tokens of width 768. — [QuadLink](https://arxiv.org/html/2605.16813)
  - Q-MAGIC: 16,384 sampled, 4,096 used, frozen Michelangelo encoder. — [Q-MAGIC](https://arxiv.org/html/2610.19777)
  - VertexRegen: 4,096 points with normals, Michelangelo encoder, tokens prepended as a prefix. — [VertexRegen](https://arxiv.org/html/2508.09062v1)
- **[2025] Nautilus** adds a local stream: PointConv features from the 100 nearest points around each shell center are added to the token embeddings, alongside the global Michelangelo features in cross-attention. — [Nautilus](https://arxiv.org/html/2501.14317v4)
- **[2026] MeshWeaver** replaces the global latent with a multi-level sparse-voxel encoder. Points with normals go through a PointNet per voxel, then sparse attention. The voxel features act as vertex embeddings, guide prediction through per-level cross-attention, and mask empty space. The authors argue that earlier point-conditioned methods treat the task as conditional shape generation instead of retopology under known geometry. — [MeshWeaver](https://arxiv.org/html/2606.04688v1)
- **[2024/2025] Dora** (CVPR 2025) defines Sharp Edge Sampling. Salient edges are edges whose dihedral angle exceeds a threshold of 30 degrees. Salient points come from those edges' vertices, with extra points sampled along the edges when there are too few. The dense cloud is 32,768 points, of which 16,384 are salient. Uniform and salient points are attended separately (dual cross-attention). — [Dora](https://arxiv.org/html/2412.17808v3); [CVPR listing](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Dora_Sampling_and_Benchmarking_for_3D_Shape_Variational_Auto-Encoders_CVPR_2025_paper.html)
- Dora reports that sharp-edge sampling beats uniform sampling in F-score at all sampling rates. On its hardest shapes at 1,280 latent codes, the full model scores F-score 87.473 against 79.240 without sharp sampling and dual attention, and sharp normal error 1.579 against 2.207. The fetch tool flagged the table layout as ambiguous, and this pairing should be rechecked. — [Dora](https://arxiv.org/html/2412.17808v3)
- **[2026] TopGen** reuses the Dora recipe for retopology: 16,384 sharp-edge points plus 16,384 uniform points, 30 degree threshold, encoder initialized from Dora-VAE weights. — [TopGen](https://arxiv.org/html/2603.10606v1)
- Encoder limits named by the authors: DeepMesh says point-cloud conditioning uses low-level features and misses fine details, and proposes salient point sampling as future work. Mesh-RFT attributes holes in complex geometry to the point-cloud encoder's capacity. QuadGPT reports fractures at sharp features on noisy inputs and does not use sharp-edge sampling. — [DeepMesh](https://arxiv.org/html/2503.15265v1); [Mesh-RFT](https://arxiv.org/html/2505.16761v2); [QuadGPT](https://arxiv.org/html/2509.21420v2)
- Evaluation usually samples only 1,024 points for Chamfer and Hausdorff distance. — [DeepMesh](https://arxiv.org/html/2503.15265v1); [Nautilus](https://arxiv.org/html/2501.14317v4); [Q-MAGIC](https://arxiv.org/html/2610.19777)

### Inferences
- **Transfer, sharp-edge sampling.** Dense sampling near creases is the best-supported conditioning improvement and is cheap to adopt: half the points uniform, half on edges above a 30 degree dihedral angle. It needs a mesh or normals to detect creases, which is available when targets are sampled from known surfaces.
- **Transfer, local plus global.** Nautilus and MeshWeaver both gained from giving the decoder local geometry at the place it is working. For a policy, that means a per-face observation built from the target points nearest the face being edited, in addition to a global shape code.
- **Transfer, normals.** The two strongest quad generators feed normals. Normals are a low-cost addition to a surface-point target.
- **Difference.** A small policy cannot afford a billion-parameter decoder attending over thousands of latent tokens. The local-feature route (nearest target points per face) fits a small model better than the global-latent route.
- **Caution.** Evaluation at 1,024 points is coarse and will hide small sharp-feature errors. Comparisons with these papers should use the same protocol, with a denser metric reported alongside.

### Gaps
- The number of points MeshWeaver samples is not stated.
- No ablation was found inside an autoregressive mesh generator that isolates sharp-edge sampling. The evidence is from the Dora VAE and from TopGen's design choice.
- BPT's and Meshtron's encoder details were not retrieved.

## 5. Learned retopology and quad meshing

### Takeaway
Learned quad meshing splits into three camps: learned cross fields that feed a classical extractor (NeurCross, CrossGen, TopGen), direct face prediction from points (Point2Quad), and the autoregressive quad generators of section 2. Instant Meshes, QuadriFlow, and QuadWild remain the standard baselines. They win on quad ratio and lose on feature alignment and artist-like layout.

### Cited Findings
- **[2024/2025] NeurCross** (SIGGRAPH 2025, arXiv 2405.13745) jointly fits a neural signed distance function and a cross field per shape, self-supervised. The SDF's Hessian aligns the field with principal curvature directions. It uses a SIREN for the SDF and a U-Net for the field. It reports better singular point placement than Instant Meshes, QuadriFlow, QuadWild, and MIQ. Quads are extracted afterward by global parametrization. Its cost is per-shape optimization. — [NeurCross](https://arxiv.org/html/2405.13745v3)
- **[2025] CrossGen** (ACM TOG 44(6), arXiv 2506.07020) is feed-forward. An encoder maps point clouds into a sparse-grid latent, decoded into an SDF and a cross field in under one second. It also offers latent diffusion over the joint geometry and field space. — [CrossGen](https://arxiv.org/html/2506.07020v2)
- **[2025] Point2Quad** (arXiv 2504.19545) is described as the first learning-based quad-only method from point clouds. It generates candidate quads by k-nearest neighbors, encodes points and candidate faces, classifies which faces to keep, and then applies quad-specific post-processing. — [Point2Quad](https://arxiv.org/html/2504.19545v1). On Q-MAGIC's benchmark it scores scaled Jacobian 0.9726 and a user score of 6.95 out of 10. — [Q-MAGIC](https://arxiv.org/html/2610.19777)
- **[2026] TopGen** (arXiv 2603.10606) follows a "layout first, generation second" workflow. A Dora-based encoder takes sharp-edge and uniform points. Edge queries at edge midpoints classify each edge as a structural line. Face queries at barycenters regress a cross field. Local context uses coordinates and normals of adjacent faces. The outputs constrain a QuadWild-style extractor. The network does not output a quad mesh directly. — [TopGen](https://arxiv.org/html/2603.10606v1)
- TopGen's dataset, TopGen-220K, starts from about 1.3M meshes. Labels come from earlier tools (FlowRep for structure lines, QuadWild for quads) and are filtered by professional modelers into five tiers, with the top three kept. Its metrics are singularity count, Chamfer distance, scaled Jacobian, and a visual corruption flag. The main quantitative table covers four models. It reports that NeurCross diverged to NaN on AI-generated models. — [TopGen](https://arxiv.org/html/2603.10606v1)
- Baseline behavior: field-aligned remeshers (Instant Meshes, QuadriFlow, QuadWild) reach 100% quad ratio. QuadWild matches QuadLink on Chamfer distance (0.022 against 0.021) and trails on the other measures in QuadLink's table. — [QuadLink](https://arxiv.org/html/2605.16813)
- QuadGPT reports beating QuadriFlow and tri-to-quad pipelines on both geometry and topology. — [QuadGPT](https://arxiv.org/html/2509.21420v2)
- **Reinforcement learning for quad meshing exists in the engineering literature.** A 2022 paper formulates quad mesh generation as a Markov decision process solved with soft actor-critic. — [arXiv 2203.11203](https://arxiv.org/abs/2203.11203v2) (seen only in a search summary)
- **[2026] Dmsh** (arXiv 2606.10601) uses three coordinated agents for topology simplification, geometric regularization, and mesh generation, with a soft actor-critic over a hybrid discrete and continuous action space and a curriculum from simple to complex domains. It produces all-quad meshes for engineering geometry. The abstract gives no numbers. — [Dmsh](https://arxiv.org/abs/2606.10601)

### Inferences
- **Input features.** The learned retopology methods use points, normals, an implicit surface (SDF), principal curvature directions (through the SDF Hessian), and sharp-edge flags from dihedral angles. Curvature direction and sharp-edge flags are the two features that the autoregressive generators mostly lack.
- **Transfer, layout first.** TopGen's split into structural lines first and quads second mirrors box modeling, where the first few extrudes set the layout. A policy could be supervised or rewarded on structural-line agreement in its early steps.
- **Transfer, cross field as guidance.** A fast feed-forward cross field (CrossGen runs in under a second) could be an input feature or a reward signal that tells a policy which way edge loops should run at each target point.
- **Transfer, RL precedent.** The engineering meshing work shows that hybrid discrete-continuous actions with soft actor-critic and a shape curriculum can train. That is the closest published analog to a small policy that picks a face (discrete) and a move amount (continuous).
- **Difference.** Field-based methods keep the input geometry and only re-tile it at uniform density. They do not produce low-poly artist layouts with deliberate density changes. An operation-based builder targets that low-poly regime.

### Gaps
- Dmsh and the 2022 RL meshing paper were not read in full. Their domain (planar or surface), reward, and state are unverified, and they may be 2D only.
- "Neural quad remeshing" as a single named work was not identified. Dielen et al. (learned direction fields for quad meshing) is cited inside TopGen and was not read.
- TopGen marks scaled Jacobian as lower-is-better and gives a placeholder-like runtime. Its numbers should be treated with care.
- Commercial tools (Quad Remesher and similar) appear as baselines in Q-MAGIC and have no published method.

## 6. Reinforcement-learning fine-tuning and the topology reward

### Takeaway
RL fine-tuning of mesh generators is preference optimization on sampled outputs. The signal moved from human votes (DeepMesh) to fully programmatic rewards: boundary-edge ratio and a weighted quad-quality score (Mesh-RFT), edge-loop length and fracture count (QuadGPT), and quad ring and quad line counts gated by Hausdorff distance and a ray-cast broken-face check (Mesh-Pro).

### Cited Findings
- **[2025] DeepMesh** builds 5,000 preference pairs. Two meshes are generated per point cloud. Pairs where both fail a Chamfer threshold are dropped. If only one passes, it wins. If both pass, volunteers pick the better one on wireframe regularity and surface detail. DPO fine-tuning improves Chamfer from 0.1001 to 0.0884 and the user-study share from 34% to 37%. — [DeepMesh](https://arxiv.org/html/2503.15265v1)
- **[2025] Mesh-RFT** defines Boundary Edge Ratio as boundary edges divided by total edges. Its Topology Score is computed after merging triangles to quads: 0.4 times quad ratio, plus 0.2 times angle quality (one minus mean deviation from 90 degrees over 360), plus 0.3 times aspect ratio, plus 0.1 times adjacent consistency. — [Mesh-RFT](https://arxiv.org/html/2505.16761v2)
- Mesh-RFT samples eight candidates per input (28 pairs) and prefers a candidate only if it wins on all three of lower boundary-edge ratio, higher Topology Score, and lower Hausdorff distance. The preference set has 10,000 inputs and 80,000 generated meshes, with no human annotation. — [Mesh-RFT](https://arxiv.org/html/2505.16761v2)
- Mesh-RFT's Masked DPO scores each face. Tokens of good faces in the preferred mesh and of bad faces in the rejected mesh carry the loss, which localizes the signal to flawed regions. On dense inputs it lowers Hausdorff distance by 24.6% and raises Topology Score by 3.8% over the pretrained model. — [Mesh-RFT](https://arxiv.org/html/2505.16761v2)
- **[2025/2026] QuadGPT** uses truncated DPO. The reward favors long continuous edge loops (average line length, and the share of faces in closed quad rings) and penalizes fractures. A winning sequence needs higher average line length and lower fracture ratio. It uses 500 dense meshes and about 2,000 pairs, fine-tunes for 4 hours at learning rate 1e-7, and gives no single weighted formula. — [QuadGPT](https://arxiv.org/html/2509.21420v2)
- **[2026] Mesh-Pro** defines a topological reward R_topo = 0.1 times the number of quad rings (closed loops) plus the square of the number of quad lines (open strips), found by edge traversal. The reward is zero if Hausdorff distance is at least 0.1. A ray-based reward casts rays from several directions, compares hit normals with ray directions to flag bad faces, and is zero if any bad face is found. — [Mesh-Pro](https://arxiv.org/html/2603.00526)
- Mesh-Pro replaces offline DPO with asynchronous online RL: rollout workers and trainer workers run continuously with a replay buffer and periodic weight sync, which it reports as 3.75 times faster than synchronous RL. Its ARPO loss ranks groups of four candidates with a Plackett-Luce model and weights each by a group-normalized advantage. It uses 64 GPUs for rollout and 32 for updates. In its ablation, ARPO scores a user rating of 2.4 against 1.9 for DPO and 1.3 for GRPO. — [Mesh-Pro](https://arxiv.org/html/2603.00526)
- Authors' own caveats: QuadGPT says its programmatic reward cannot capture full artistic preference and that DPO is off-policy. Mesh-RFT calls its reward function basic. — [QuadGPT](https://arxiv.org/html/2509.21420v2); [Mesh-RFT](https://arxiv.org/html/2505.16761v2)

### Inferences
- **Transfer, reward terms.** These rewards are directly usable by an operation-based policy trained with RL: quad ring count, quad line length, per-quad angle and aspect quality, neighbor consistency, and a Hausdorff gate that zeroes the topology reward when the shape is wrong. The gate is the important design detail, because it stops the policy from trading shape for neat loops.
- **Transfer, per-face credit.** Mesh-RFT's result that localized credit beats a global score suggests per-face or per-operation reward shaping over a single end-of-episode score.
- **Difference, reward relevance.** Boundary-edge ratio, fracture count, and the ray-based broken-face check exist because face-list generators break meshes. A cube under extrude and inset stays closed, and those terms would be constant. The reward budget can go to shape fit and loop quality instead.
- **Difference, cost.** These fine-tunes start from a 1.1B-parameter pretrained model and use dozens of GPUs for rollouts because each sample is tens of thousands of tokens. A policy whose episode is tens to hundreds of operations can afford true online RL from scratch.
- **Caution.** Every one of these rewards is a proxy. Gains in user ratings are modest (34% to 37% in DeepMesh), and reported user-study numbers are inconsistent across tables in two of the papers.

### Gaps
- QuadGPT's fracture-counting and ring-discovery algorithms are in its appendix and were not extracted in detail.
- Mesh-Pro's full ray-reward definition and limitations are in a truncated part of the page.
- The DPO beta values and DeepMesh's Chamfer threshold and annotator count are not reported.
- No work was found that trains a learned critic of topology quality from artist labels and uses it as the reward.

## 7. Meshes as sequences of edit operations

### Takeaway
A small 2025 line reverses mesh simplification and generates vertex splits (VertexRegen, ARMesh), and MeshPad frames editing as triangle addition and deletion. These give valid intermediate meshes and coarse-to-fine order, but they work on triangles, stay under about 800 faces in evaluation, and use decimation orders with no modeling meaning. I found no published generator whose sequence is made of modeling operations such as extrude and inset on a quad mesh.

### Cited Findings
- **[2025] VertexRegen** (UC San Diego and Meta Reality Labs, arXiv 2508.09062) generates a coarse mesh and then a sequence of vertex splits, the inverse of Hoppe's edge collapse. Generation can halt at any step and still give a valid mesh. — [VertexRegen](https://arxiv.org/html/2508.09062v1)
- Each split is 12 tokens (10 on a boundary): the vertex to split, its left and right neighbors, and the new vertex, each as three coordinate tokens. A half-edge structure resolves the rest of the connectivity. The coarse start mesh averages 18 faces against 457 for full meshes and is written MeshXL-style. — [VertexRegen](https://arxiv.org/html/2508.09062v1)
- VertexRegen's length ratio is 0.73 against 9 tokens per face (theoretical limit 0.67), worse than MeshAnything V2 (0.46) and EdgeRunner (0.47). It trains an OPT-350M model on about 1.5M meshes under 8,000 faces on 64 H100 GPUs for about four days. Evaluation is on meshes under 800 faces. Quality is comparable to MeshXL, MeshAnything V2, and EdgeRunner, and it is clearly better when generation is cut short. Point-cloud conditioning (4,096 points with normals) is shown only qualitatively. — [VertexRegen](https://arxiv.org/html/2508.09062v1)
- An invalid predicted split can end generation early. Guided decoding raises average output from 211 to 320 faces. — [VertexRegen](https://arxiv.org/html/2508.09062v1)
- **[2025] ARMesh** (arXiv 2509.20824) reverses a generalized quadric simplification on simplicial complexes, which allows isolated points and line segments. Any mesh then reduces to a single point, and generation starts from one point. Each split stores a vertex index, a midpoint flag, a relative position offset, and topology labels for adjacent simplices. Splits are byte-packed and compressed with Byte Pair Encoding to a 16,384-token vocabulary, which shortens sequences 2 to 3 times. A hand-coded validity function constrains decoding. — [ARMesh](https://arxiv.org/html/2509.20824v1)
- ARMesh is unconditional in its main experiments, uses ShapeNet meshes under 800 faces, and beats EdgeRunner and BPT at 10% to 50% of generation steps while being comparable at 100%. It notes that VertexRegen needs the initial mesh to be homeomorphic to the target. Its stated limits are weaker generalization, topological flexibility that may need constraining, and time linear in the number of steps. — [ARMesh](https://arxiv.org/html/2509.20824v1)
- **[2025] MeshPad** (arXiv 2503.01425) treats mesh creation and editing as triangle addition and deletion handled by one transformer, aimed at interactive sketch-based editing. — [MeshPad](https://arxiv.org/pdf/2503.01425v3.pdf) (seen only in a search summary)
- Progressive meshes and progressive simplicial complexes are not generative. Neural progressive meshes encode and decode existing meshes and are also not generative. Most autoregressive generators follow a partial-to-complete pattern, where stopping early leaves an incomplete mesh. — [VertexRegen](https://arxiv.org/html/2508.09062v1)

### Inferences
- **Closest relatives.** VertexRegen and ARMesh are the nearest published work to building a mesh by operations. They confirm the two expected benefits: every intermediate state is a valid mesh, and early steps capture global shape.
- **What they show is hard.** The operation sequence costs more tokens per face than a good face-list encoding, and invalid operations must be masked or guided. An operation-based policy needs an explicit validity mask over actions for the same reason.
- **Open space.** Both works take their sequence from a decimation algorithm. The order reflects quadric error and carries no modeling intent, and the meshes are triangles. A sequence of extrude, inset, and move steps on quads is different in kind: each step is a meaningful modeling move, and the result is quad-only. I did not find this combination in the literature searched.
- **Transfer, start state.** ARMesh's trick of generalizing the representation so everything reduces to one point is the same idea as starting every shape from a cube. VertexRegen's homeomorphism limit is a warning: a cube with only extrude, inset, and move stays genus zero, and shapes with holes need a bridge or delete operation.
- **Transfer, anytime evaluation.** Both papers evaluate quality as a function of the fraction of steps completed. That protocol suits an operation-based builder and gives a comparison where it should look good.

### Gaps
- Subdivision-based generation and "mesh as construction sequence" for polygon modeling (as opposed to CAD sketch-and-extrude sequences) were not covered by any source retrieved. CAD construction-sequence models were out of scope for this note and were not searched.
- MeshPad was not read from the primary source.
- Neural progressive meshes and neural subdivision were not read directly. The statements about them come from VertexRegen's related work.
- The absence of extrude and inset based quad generation is a search result from a limited number of queries. It is not proof that no such work exists.
