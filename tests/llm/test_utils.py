from edgar.llm.utils import translate_to_jax


def test_translate_to_jax_preserves_existing_jax_numpy_references():
    source = "import jax.numpy as jnp\nx = jnp.minimum(a, b)"
    assert translate_to_jax(source) == source


def test_translate_to_jax_converts_numpy_import_and_references():
    source = "import numpy as np\nx = np.maximum(a, b)"
    assert translate_to_jax(source) == (
        "import jax.numpy as jnp\nx = jnp.maximum(a, b)"
    )
