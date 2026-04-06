Here's your prompt, cleaned up and structured:

---

# Hyperbolic Video-Text Retrieval with Hierarchical Entailment

## Phase 1: Codebase Understanding

### 1.1 — Retrieval Pipeline (Existing Codebase)
- Study how the retrieval setting works end-to-end.
- Understand the Qwen-VL requirements for both **coarse-grained** and **fine-grained** retrieval.
- Pay specific attention to how the codebase produces a **single video embedding** and a **single text embedding** for retrieval in both granularity settings.

### 1.2 — MERU Codebase (Attached)
- Read and understand the Lorentz model implementation: operations, losses, and evaluation.
- Study how distance-based classification works and reason about how it can be **adapted to retrieval**.

---

## Phase 2: Hyperbolic Retrieval Implementation

### 2.1 — Embedding Pipeline
1. Use the **existing mechanism** in the codebase to extract video embeddings.
2. Project video embeddings into the latent space.
3. Embed coarse-grained captions into the same latent space.
4. Embed fine-grained captions into the same latent space.

### 2.2 — Hierarchical Entailment Structure
Using MERU's logic, implement a hyperbolic embedding space with the following entailment hierarchy:

**Coarse-grained captions → Fine-grained captions → Video**

This structure should naturally support both video-to-text and text-to-video retrieval.

### 2.3 — Projection Architecture
- Use an **MLP** to project both text and video embeddings into hyperbolic space.
- **Freeze all layers** before the projection MLP.
- Use **exponential map** and **logarithmic map** to move between Euclidean and hyperbolic space.
- Adopt hyperparameters from the MERU codebase.

---

## Phase 3: Code Quality & Engineering Requirements

### 3.1 — General Principles
- Maximize use of existing imports and libraries — avoid reimplementing what already exists.
- Dump all new code into its own directory.
- The codebase must support running on a **small sample** for testing. Add a `--max_samples` argument to the argument parser if needed.

### 3.2 — WandB Logging
- Track **step-wise and epoch-wise** metrics.
- **Euclidean baseline (CareBench):** Log existing metrics as-is.
- **Hyperbolic setting:** Log all existing metrics plus the following additional ones:
  - Entailment violations
  - Embedding norms at each entailment level
  - Learnable hyperbolic parameters (curvature, etc.)
  - Aggressive violation tracking: classification violations, class-wise violations, contrastive violations
- **For verbose metrics** (e.g., class-wise accuracy) that would clutter WandB dashboards: do **not** log to WandB. Instead, save them as JSON files — always save both `best` and `latest` versions.

### 3.3 — Checkpointing & Resumption
- Save **best** and **latest** model checkpoints (trainable layers only).
- Support **resuming from a checkpoint** with a single flag. When a checkpoint path is provided, the code should automatically resume both training and WandB logging on the same run.

### 3.4 — Testing
- Write **unit tests** for every function and model:
  - Verify gradient flow direction.
  - Emulate models and confirm which layers are trainable.
  - Run a backward pass and verify that the correct weights update.
- Write **bash scripts** to test the full training and evaluation flow.

### 3.5 — Bash Scripts
- All scripts should use **string-based placeholders** for paths, hyperparameters, and configuration.
- Keep them modular — one concern per script where possible.

### 3.6 — Documentation for Future Iterations
- Create a `claude.md` file in the project root as a **high-level context summary**:
  - Codebase structure
  - How key functions work
  - Recent fixes and modifications
  - Anything needed to preserve context across future sessions (keep it concise and token-efficient)
- Create a separate directory for detailed learnings and dump everything there in markdown.

---