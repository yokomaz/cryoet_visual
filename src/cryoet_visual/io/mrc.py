import mrcfile
import numpy as np

# MRC mode 到 numpy dtype 的映射
MODE_TO_DTYPE = {
    0: np.int8,
    1: np.int16,
    2: np.float32,
    3: np.int16,          # complex number from 2 shorts，暂按 int16 处理
    4: np.complex64,
    6: np.uint16,
    12: np.float16,
    16: np.uint8,         # RGB values，按 uint8 处理
}

DTYPE_TO_MODE = {v: k for k, v in MODE_TO_DTYPE.items()}


def read_mrc_header(path: str) -> dict:
    """读取 MRC 文件的 header 信息。

    Args:
        path: MRC 文件路径。

    Returns:
        包含 header 字段的字典，关键字段包括：
        - nx, ny, nz: 数据维度
        - mode: 数据类型 mode
        - dtype: 对应的 numpy dtype
        - cella, cellb: 晶胞参数
        - mapc, mapr, maps: 轴映射
        - dmin, dmax, dmean: 数据统计值
        - origin: 原点偏移
    """
    with mrcfile.open(path) as mrc:
        h = mrc.header
        mode = int(h.mode)
        dtype = MODE_TO_DTYPE.get(mode, np.float32)

        return {
            "nx": int(h.nx),
            "ny": int(h.ny),
            "nz": int(h.nz),
            "mode": mode,
            "dtype": dtype,
            "cella": (float(h.cella.x), float(h.cella.y), float(h.cella.z)),
            "cellb": (float(h.cellb.alpha), float(h.cellb.beta), float(h.cellb.gamma)),
            "mapc": int(h.mapc),
            "mapr": int(h.mapr),
            "maps": int(h.maps),
            "dmin": float(h.dmin),
            "dmax": float(h.dmax),
            "dmean": float(h.dmean),
            "origin": (float(h.origin.x), float(h.origin.y), float(h.origin.z)),
            "shape": (int(h.nz), int(h.ny), int(h.nx)),  # MRC 原始排布 (z, y, x)
        }


def load_mrc(path: str) -> np.ndarray:
    """从系统中读取标准 MRC 格式的 tomogram 文件。

    读取时会根据 header 中的 mode 信息确定数据类型，并将数据从
    MRC 原始排布 (z, y, x) 转置为 (x, y, z) 格式。

    Args:
        path: MRC 文件路径。

    Returns:
        numpy ndarray, shape (x, y, z)。
    """
    header = read_mrc_header(path)
    dtype = header["dtype"]
    nz, ny, nx = header["shape"]  # MRC 原始排布

    with mrcfile.open(path) as mrc:
        data = mrc.data

    # mrcfile 在 nz=1 时会返回 2D array，需要 reshape 为 3D
    if data.ndim == 2:
        data = data.reshape((1, ny, nx))

    # 转置为 (x, y, z)，并按 header 指示的 dtype 转换
    tomogram = np.transpose(data, (2, 1, 0)).astype(dtype)
    return tomogram


def compute_center_stats(tomogram: np.ndarray) -> tuple[float, float]:
    """根据 3D tomogram 的 z 轴中心 slice 计算 mean 和 std。

    Args:
        tomogram: 三维数组，shape (x, y, z)。

    Returns:
        tuple: (mean, std)
            - mean: 中心 slice 的均值
            - std:  中心 slice 的标准差
    """
    if tomogram.ndim != 3:
        raise ValueError(f"Expected 3D tomogram, got {tomogram.ndim}D")

    z_center = tomogram.shape[2] // 2
    center_slice = tomogram[:, :, z_center]

    mean = float(center_slice.mean())
    std = float(center_slice.std())

    return mean, std


def load_tomogram(path: str) -> tuple[np.ndarray, float, float]:
    """根据路径读取标准 MRC 格式的 tomogram 文件，并计算中心 slice 统计信息。

    此函数为 ``load_mrc`` 和 ``compute_center_stats`` 的便利组合。

    Args:
        path: MRC 文件路径。

    Returns:
        tuple: (tomogram, mean, std)
            - tomogram: numpy ndarray, shape (x, y, z)
            - mean: 中心 slice 的均值
            - std:  中心 slice 的标准差
    """
    tomogram = load_mrc(path)
    mean, std = compute_center_stats(tomogram)
    return tomogram, mean, std
