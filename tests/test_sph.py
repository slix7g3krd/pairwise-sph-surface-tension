import pytest
import graphics.sph as mod

CASES = [
    ("advect_fixed_substep", (1,)),
    ("adaptive_kernel_radius", (1,)),
    ("neighbor_hash_version", (1,)),
    ("particle_pool_reclaim", (1,)),
    ("reduction_order", (1,)),
    ("surface_constraint_iter", (1,)),
    ("load_sph", (1,)),
    ("advect_particles", (1,)),
    ("compute_surface_tension", (1,)),
    ("present_sph", (1,)),
    ("validate_sph", (1,)),
    ("metrics_sph", (1,)),
    ("audit_sph", (1,)),
    ("fallback_sph", (1,)),
    ("determinism_sph", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
