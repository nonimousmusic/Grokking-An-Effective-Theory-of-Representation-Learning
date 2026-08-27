# Analytics package initialization
from .effective_theory import (
    generate_addition_dataset,
    build_parallelogram_matrix,
    analyze_representation_geometry,
    calculate_rqi,
    compute_effective_gradient_flow,
)
from .toy_experiments import run_addition_experiment
from .phase_diagram_engine import classify_phase, generate_lr_phase_diagram, generate_weight_decay_phase_diagram
