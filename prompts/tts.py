"""Describe the Python APIs exposed by the Basic TTS renderers."""


def python_api(numpy_names, object_members, *, math_names=()):
    lines = [
        "Use these NumPy names through np: " + ", ".join(sorted(numpy_names)) + ".",
        "Use these object methods and attributes: " + ", ".join(sorted(object_members)) + ".",
    ]
    if math_names:
        lines.append("Use these math names through math: " + ", ".join(sorted(math_names)) + ".")
    return "\n".join(lines)


def spectrogram_python_api():
    from llm_ttsbench import draw

    return python_api(
        draw.NUMPY_NAMES | draw.NUMPY_ALIASES.keys(),
        draw.ARRAY_MEMBERS - draw.BENCHMARK_RANDOM_ATTRIBUTES,
    )
