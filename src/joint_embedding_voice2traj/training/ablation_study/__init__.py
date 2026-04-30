"""
ablation_study — Three-way architecture comparison.

Arch 0 (baseline): FFNN contrastive alignment → RealNVP bijective mapping
Arch 1:            RealNVP projectors trained end-to-end with InfoNCE
Arch 2:            Single RealNVP directly mapping traj ↔ voice

Usage:
    uv run python -m joint_embedding_voice2traj.training.ablation_study.run_all
    uv run python -m joint_embedding_voice2traj.training.ablation_study.training_arch1
    uv run python -m joint_embedding_voice2traj.training.ablation_study.training_arch2
    uv run python -m joint_embedding_voice2traj.training.ablation_study.evaluate
"""
