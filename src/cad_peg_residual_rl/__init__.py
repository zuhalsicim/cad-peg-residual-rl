"""Parameterized CAD-to-simulation peg insertion with residual RL and a Lean 4 verified shield."""

from cad_peg_residual_rl.benchmark import (
    BenchmarkConfig,
    BenchmarkReport,
    ControllerMetrics,
    format_markdown_table,
    run_four_controller_benchmark,
)
from cad_peg_residual_rl.cad_spec import (
    CadMatingSpec,
    CodeAsPolicyCompiler,
    ImpedancePhase,
    ImpedancePlan,
    default_tight_peg_spec,
)
from cad_peg_residual_rl.contact_sim import (
    DomainRandomizationConfig,
    EpisodeBatchSummary,
    VectorizedContactPegEnv,
)
from cad_peg_residual_rl.residual_rl import (
    GrpoConfig,
    ResidualActorPolicy,
    TrainingHistory,
    train_policy_grpo,
)
from cad_peg_residual_rl.shield import (
    ShieldParams,
    ShieldParamsExact,
    WrenchExact,
    is_safe_wrench_array,
    is_safe_wrench_exact,
    project_shield_array,
    project_shield_exact,
    project_shield_tensor,
)

__version__ = "1.0.0"

__all__ = [
    "BenchmarkConfig",
    "BenchmarkReport",
    "CadMatingSpec",
    "CodeAsPolicyCompiler",
    "ControllerMetrics",
    "DomainRandomizationConfig",
    "EpisodeBatchSummary",
    "GrpoConfig",
    "ImpedancePhase",
    "ImpedancePlan",
    "ResidualActorPolicy",
    "ShieldParams",
    "ShieldParamsExact",
    "TrainingHistory",
    "VectorizedContactPegEnv",
    "WrenchExact",
    "__version__",
    "default_tight_peg_spec",
    "format_markdown_table",
    "is_safe_wrench_array",
    "is_safe_wrench_exact",
    "project_shield_array",
    "project_shield_exact",
    "project_shield_tensor",
    "run_four_controller_benchmark",
    "train_policy_grpo",
]
