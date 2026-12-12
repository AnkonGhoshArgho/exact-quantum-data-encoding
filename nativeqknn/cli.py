from .memory import MemorySpec
from .system import build_point, build_knn, build_raw_reencode
from .controls import raw_coordinate_control, raw_reencode_control
from .residual_query import build_residual_knn
from .pair_query import build_polynomial_knn

def _construct(spec, method, operation, window_length, k):
    if method == 'RAW_REENCODE':
        return build_raw_reencode(spec, operation, window_length, k)
    if operation == 'point':
        program = build_point(spec, decompress=method == 'GF2_DECOMPRESS')
    elif method in ('PREFIX_RESIDUAL', 'RAW_PREFIX_RESIDUAL', 'RAW_PREFIX_RESIDUAL_REENCODE'):
        program = build_residual_knn(spec, window_length, k)
    elif method in ('PAIR_GROUPED', 'RAW_PAIR_GROUPED', 'RAW_PAIR_GROUPED_REENCODE'):
        program = build_polynomial_knn(spec, window_length, k, grouped_pairs=True)
    elif method in ('RAW_NORM_DOT', 'PREFIX_NORM_DOT', 'RAW_PREFIX_NORM_DOT', 'PAIR_NORM_DOT'):
        program = build_polynomial_knn(spec, window_length, k, grouped_pairs=False)
    else:
        program = build_knn(spec, window_length, k, decompress=method == 'GF2_DECOMPRESS')
    if method in ('RAW_PREFIX_RESIDUAL_REENCODE', 'RAW_PAIR_GROUPED_REENCODE'):
        return raw_reencode_control(program)
    if method in ('RAW_PREFIX_FULL', 'RAW_PREFIX_NORM_DOT', 'RAW_PREFIX_RESIDUAL', 'RAW_PAIR_FULL', 'RAW_PAIR_GROUPED'):
        return raw_coordinate_control(program)
    return program
