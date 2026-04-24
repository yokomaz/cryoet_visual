import numpy as np


def extract_cube(
    data: np.ndarray,
    center: tuple[int, int, int],
    size: int,
    pad_value: float = 0.0,
) -> np.ndarray:
    """从 3D 数据中根据坐标和边长截取一个 cube 块。

    坐标指定 cube 的中心位置。若 cube 超出数据边界，则用 ``pad_value``
    填充，确保返回的 cube 尺寸严格为 ``(size, size, size)``。

    Args:
        data: 输入三维数组，shape ``(x, y, z)``。
        center: cube 中心坐标 ``(cx, cy, cz)``，整数索引。
        size: cube 边长（正整数）。
        pad_value: 越界填充值，默认为 0.0。

    Returns:
        截取的 cube 块，shape ``(size, size, size)``。
    """
    if data.ndim != 3:
        raise ValueError(f"Expected 3D data, got {data.ndim}D")

    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    half = size // 2
    cx, cy, cz = center

    # 计算每个维度的起始和结束索引（不包含）
    starts = [cx - half, cy - half, cz - half]
    ends = [s + size for s in starts]

    pads = []
    slices = []
    for i, (s, e) in enumerate(zip(starts, ends)):
        dim_size = data.shape[i]
        pad_before = max(0, -s)
        pad_after = max(0, e - dim_size)
        pads.append((pad_before, pad_after))
        slices.append(slice(max(0, s), min(dim_size, e)))

    # 截取有效区域
    cube = data[tuple(slices)]

    # 如果存在越界，进行填充
    if any(p[0] > 0 or p[1] > 0 for p in pads):
        cube = np.pad(cube, pad_width=pads, mode="constant", constant_values=pad_value)

    return cube
