"""Keep fresh numerical output separate from distributed source and records."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def fresh_path(path, inputs=()):
    """Resolve an output, rejecting distributed trees and explicit input files."""
    path = Path(path).resolve()
    protected = ('scientific_code', 'endpoint_controls', 'figure_scripts',
                 'provenance', 'tests', 'validation')
    inside_controls = path.is_relative_to(HERE)
    if (path == ROOT or path == HERE
            or (inside_controls and not path.is_relative_to(HERE / 'results'))
            or any(path.is_relative_to(ROOT / name) for name in protected)
            or path in [Path(p).resolve() for p in inputs]
            or (path.parent == ROOT and path.is_file())):
        raise ValueError('Choose a fresh output under results/ or outside the '
                         'repository; supplied code and reference records are protected.')
    return path
