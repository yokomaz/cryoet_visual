import numpy as np
import torch
import numpy.typing as npt


def fft3d(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """计算三维快速傅里叶变换 (3D FFT)。

    Args:
        x: 输入三维数组，numpy ndarray 或 torch Tensor。

    Returns:
        三维傅里叶变换结果，类型与输入一致。
    """
    if isinstance(x, torch.Tensor):
        return torch.fft.fftn(x, dim=(-3, -2, -1))
    return np.fft.fftn(x)


def ifft3d(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """计算三维逆快速傅里叶变换 (3D IFFT)。

    Args:
        x: 输入三维频域数组，numpy ndarray 或 torch Tensor。

    Returns:
        三维逆傅里叶变换结果，类型与输入一致。
    """
    if isinstance(x, torch.Tensor):
        return torch.fft.ifftn(x, dim=(-3, -2, -1))
    return np.fft.ifftn(x)


def fftshift3d(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """将三维傅里叶变换的零频分量移到数组中心。

    Args:
        x: 输入三维数组，numpy ndarray 或 torch Tensor。

    Returns:
        Shift 后的数组，类型与输入一致。
    """
    if isinstance(x, torch.Tensor):
        return torch.fft.fftshift(x, dim=(-3, -2, -1))
    return np.fft.fftshift(x)


def ifftshift3d(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """将三维数组中心的零频分量移回数组角点（fftshift 的逆操作）。

    Args:
        x: 输入三维数组，numpy ndarray 或 torch Tensor。

    Returns:
        Inverse shift 后的数组，类型与输入一致。
    """
    if isinstance(x, torch.Tensor):
        return torch.fft.ifftshift(x, dim=(-3, -2, -1))
    return np.fft.ifftshift(x)


def fft2d(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """计算二维快速傅里叶变换 (2D FFT)。

    Args:
        x: 输入二维数组，numpy ndarray 或 torch Tensor。

    Returns:
        二维傅里叶变换结果，类型与输入一致。
    """
    if isinstance(x, torch.Tensor):
        return torch.fft.fftn(x, dim=(-2, -1))
    return np.fft.fftn(x)


def ifft2d(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """计算二维逆快速傅里叶变换 (2D IFFT)。

    Args:
        x: 输入二维频域数组，numpy ndarray 或 torch Tensor。

    Returns:
        二维逆傅里叶变换结果，类型与输入一致。
    """
    if isinstance(x, torch.Tensor):
        return torch.fft.ifftn(x, dim=(-2, -1))
    return np.fft.ifftn(x)


def fftshift2d(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """将二维傅里叶变换的零频分量移到数组中心。

    Args:
        x: 输入二维数组，numpy ndarray 或 torch Tensor。

    Returns:
        Shift 后的数组，类型与输入一致。
    """
    if isinstance(x, torch.Tensor):
        return torch.fft.fftshift(x, dim=(-2, -1))
    return np.fft.fftshift(x)


def ifftshift2d(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """将二维数组中心的零频分量移回数组角点（fftshift 的逆操作）。

    Args:
        x: 输入二维数组，numpy ndarray 或 torch Tensor。

    Returns:
        Inverse shift 后的数组，类型与输入一致。
    """
    if isinstance(x, torch.Tensor):
        return torch.fft.ifftshift(x, dim=(-2, -1))
    return np.fft.ifftshift(x)


def magnitude_spectrum2d(x: np.ndarray | torch.Tensor) -> np.ndarray:
    """计算二维幅度谱（实数，零频在中心）。

    对输入做 2D FFT → 取绝对值 → fftshift 到中心。

    Args:
        x: 输入二维数组，numpy ndarray 或 torch Tensor。

    Returns:
        二维幅度谱，numpy ndarray，dtype float32。
    """
    x_fft = fft2d(x)
    if isinstance(x_fft, torch.Tensor):
        x_fft = x_fft.detach().cpu().numpy()
    mag = np.abs(x_fft).astype(np.float32)
    return np.fft.fftshift(mag)


def magnitude_spectrum3d(x: np.ndarray | torch.Tensor) -> np.ndarray:
    """计算三维幅度谱（实数，零频在中心）。

    对输入做 3D FFT → 取绝对值 → fftshift 到中心。

    Args:
        x: 输入三维数组，numpy ndarray 或 torch Tensor。

    Returns:
        三维幅度谱，numpy ndarray，dtype float32。
    """
    x_fft = fft3d(x)
    if isinstance(x_fft, torch.Tensor):
        x_fft = x_fft.detach().cpu().numpy()
    mag = np.abs(x_fft).astype(np.float32)
    return np.fft.fftshift(mag)
