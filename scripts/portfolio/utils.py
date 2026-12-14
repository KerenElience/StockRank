import numpy as np
from numba import njit

MIN_COVERAGE = 0.7
@njit(cache=True, inline="always")
def partition_select(a, n, k):
    """a[:n] 中第 k 小的值（0-based），原地分区。"""
    lo = 0
    hi = n - 1
    while lo < hi:
        pivot = a[(lo + hi) >> 1]
        i = lo
        j = hi
        while i <= j:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i <= j:
                tmp = a[i]
                a[i] = a[j]
                a[j] = tmp
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            return a[k]
    return a[k]


@njit(cache=True, inline="always")
def median_value(a, n):
    """a[:n] 的中位数，原地分区。"""
    k = n // 2
    if n % 2:
        return partition_select(a, n, k)
    partition_select(a, n, k)
    top = a[0]
    for i in range(1, k):
        if a[i] > top:
            top = a[i]
    return 0.5 * (top + a[k])


@njit(cache=True, boundscheck=False)
def standardize_rows(x, code, cap, ok, rows, out, ind_mean, n_ind,
                      winsor, min_stocks, demean_industry):
    """逐行缩尾、去均值并标准化的 numba 内核。

    去均值按行业（``demean_industry``）或全市场，均值用市值权重；标准差按
    CNE5 用等权（不是市值加权），避免大市值股票主导尺度。
    """
    n = x.shape[1]
    vals = np.empty(n, dtype=np.float64)
    dev = np.empty(n, dtype=np.float64)
    wsum = np.zeros(n_ind, dtype=np.float64)
    ssum = np.zeros(n_ind, dtype=np.float64)
    isum = np.zeros(n_ind, dtype=np.float64)
    for r in range(rows.size):
        t = rows[r]
        n_ok = 0
        for j in range(n):
            if ok[t, j]:
                vals[n_ok] = x[t, j]
                n_ok += 1
        if n_ok < min_stocks:
            continue
        med = median_value(vals, n_ok)
        for j in range(n_ok):
            dev[j] = abs(vals[j] - med)
        mad = median_value(dev, n_ok) * 1.4826
        lo = med - winsor * mad
        hi = med + winsor * mad
        clipped = mad > 1e-12

        for i in range(n_ind):
            wsum[i] = 0.0
            ssum[i] = 0.0
        for j in range(n):
            if ok[t, j]:
                c = int(code[t, j])
                xv = x[t, j]
                if clipped:
                    if xv < lo:
                        xv = lo
                    elif xv > hi:
                        xv = hi
                wsum[c] += cap[t, j]
                ssum[c] += cap[t, j] * xv

        if demean_industry:
            mean_all = 0.0
        else:
            tot_w = 0.0
            tot_s = 0.0
            for i in range(n_ind):
                tot_w += wsum[i]
                tot_s += ssum[i]
            mean_all = tot_s / tot_w

        var_sum = 0.0
        n_sum = 0
        for i in range(n_ind):
            isum[i] = 0.0
        for j in range(n):
            if ok[t, j]:
                c = int(code[t, j])
                xv = x[t, j]
                if clipped:
                    if xv < lo:
                        xv = lo
                    elif xv > hi:
                        xv = hi
                if demean_industry and wsum[c] > 0:
                    z = xv - ssum[c] / wsum[c]
                else:
                    z = xv - mean_all
                var_sum += z * z
                n_sum += 1
                isum[c] += cap[t, j] * z

        std = np.sqrt(var_sum / n_sum) if n_sum > 0 else 0.0
        inv = 1.0 / std if std > 1e-12 else 1.0

        for j in range(n):
            c = int(code[t, j])
            # 只写回有效观测；缺失值留给 design() 用行业内均值填充
            if c < 0 or not ok[t, j]:
                out[t, j] = np.nan
                continue
            xv = x[t, j]
            if clipped:
                if xv < lo:
                    xv = lo
                elif xv > hi:
                    xv = hi
            if demean_industry and wsum[c] > 0:
                out[t, j] = (xv - ssum[c] / wsum[c]) * inv
            else:
                out[t, j] = (xv - mean_all) * inv
        for i in range(n_ind):
            ind_mean[t, i] = isum[i] * inv / wsum[i] if wsum[i] > 0 else 0.0


@njit(cache=True, boundscheck=False)
def beta_kernel(y, x, beta_out, hsigma_out, window, halflife, min_obs):
    """252 日 EWMA 加权市场模型回归，写 Beta 与残差波动 HSIGMA。"""
    total, n = y.shape
    weights = np.empty(window, dtype=np.float64)
    lam = np.log(2.0) / halflife
    for k in range(window):
        weights[k] = np.exp(-lam * k)
    for t in range(window - 1, total):
        for j in range(n):
            sw = 0.0
            sx = 0.0
            sy = 0.0
            sxx = 0.0
            sxy = 0.0
            syy = 0.0
            cnt = 0
            for k in range(window):
                r = t - k
                yv = y[r, j]
                xv = x[r]
                if np.isfinite(yv) and np.isfinite(xv):
                    w = weights[k]
                    sw += w
                    sx += w * xv
                    sy += w * yv
                    sxx += w * xv * xv
                    sxy += w * xv * yv
                    syy += w * yv * yv
                    cnt += 1
            if cnt < min_obs or sw <= 0.0:
                continue
            mx = sx / sw
            my = sy / sw
            vx = sxx / sw - mx * mx
            if vx <= 1e-16:
                continue
            cov = sxy / sw - mx * my
            b = cov / vx
            beta_out[t, j] = b
            vy = syy / sw - my * my
            rv = vy - b * cov
            hsigma_out[t, j] = np.sqrt(rv) if rv > 0.0 else 0.0


@njit(cache=True, boundscheck=False)
def ewma_std_kernel(values, out, window, halflife, min_obs):
    """252 日 EWMA 加权标准差（DASTD）。"""
    total, n = values.shape
    weights = np.empty(window, dtype=np.float64)
    lam = np.log(2.0) / halflife
    for k in range(window):
        weights[k] = np.exp(-lam * k)
    for t in range(window - 1, total):
        for j in range(n):
            sw = 0.0
            s = 0.0
            s2 = 0.0
            cnt = 0
            for k in range(window):
                v = values[t - k, j]
                if np.isfinite(v):
                    w = weights[k]
                    sw += w
                    s += w * v
                    s2 += w * v * v
                    cnt += 1
            if cnt < min_obs or sw <= 0.0:
                continue
            mean = s / sw
            var = s2 / sw - mean * mean
            out[t, j] = np.sqrt(var) if var > 0.0 else 0.0


@njit(cache=True, boundscheck=False)
def cmra_kernel(values, out, months, month_len, min_frac):
    """12 个 21 日月的累计超额对数收益极差（CMRA）。"""
    total, n = values.shape
    width = months * month_len
    for t in range(width - 1, total):
        for j in range(n):
            cs = 0.0
            zmax = -1e300
            zmin = 1e300
            cnt = 0
            for k in range(width):
                v = values[t - k, j]
                if np.isfinite(v):
                    cs += v
                    cnt += 1
                if (k + 1) % month_len == 0:
                    if cs > zmax:
                        zmax = cs
                    if cs < zmin:
                        zmin = cs
            if cnt >= min_frac * width:
                out[t, j] = zmax - zmin


@njit(cache=True, boundscheck=False)
def momentum_kernel(ret, rf, out, window, lag, halflife, min_frac):
    """504 日、滞后 21 日、半衰期 126 的 EWMA 超额对数收益（RSTR）。"""
    total, n = ret.shape
    weights = np.empty(window, dtype=np.float64)
    lam = np.log(2.0) / halflife
    for k in range(window):
        weights[k] = np.exp(-lam * k)
    start = window + lag
    for t in range(start, total):
        for j in range(n):
            sw = 0.0
            s = 0.0
            cnt = 0
            for k in range(window):
                idx = t - lag - 1 - k
                r = ret[idx, j]
                if np.isfinite(r) and r > -1.0:
                    w = weights[k]
                    s += w * (np.log1p(r) - np.log1p(rf[idx]))
                    sw += w
                    cnt += 1
            if cnt >= min_frac * window and sw > 0.0:
                out[t, j] = s / sw


def cumulative_sum(array: np.ndarray) -> np.ndarray:
    """返回长度 T+1 的前缀和，首行为零。"""
    out = np.zeros((array.shape[0] + 1,) + array.shape[1:], dtype=np.float64)
    np.cumsum(array, axis=0, out=out[1:])
    return out


def rolling_window(cs: np.ndarray, window: int) -> np.ndarray:
    """前缀和转成 t 日窗口 [max(0, t-window+1), t] 的和。

    窗口不满时返回已有观测的部分和，由调用方的 ``min_obs`` 控制有效性；
    这样 ``MIN_BETA_OBS`` 等参数才真正生效，而不是被迫等满整个 window。
    """
    total = cs.shape[0] - 1
    if total <= 0:
        return np.empty((0,) + cs.shape[1:], dtype=np.float64)
    end = np.arange(1, total + 1)
    start = np.maximum(0, end - window)
    return cs[end] - cs[start]


def window_sum(values: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """逐列对 valid 为真的元素求滑动和。"""
    return rolling_window(cumulative_sum(np.where(valid, values, 0.0)), window)


def window_count(valid: np.ndarray, window: int) -> np.ndarray:
    """逐列求滑动窗口内的有效观测数。"""
    return rolling_window(cumulative_sum(valid.astype(np.float64)), window)


def turnover_log_sum(turnover: np.ndarray, ok: np.ndarray,
                     window: int) -> np.ndarray:
    """窗口换手和取对数；有效观测不足 ``MIN_COVERAGE`` 或无成交返回 NaN。"""
    total = window_sum(turnover, ok, window)
    count = window_count(ok, window)
    valid = (count >= window * MIN_COVERAGE) & (total > 0)
    safe = np.where(total > 0, total, 1.0)
    return np.where(valid, np.log(safe), np.nan)


def ewma_cov(factor: np.ndarray, end: int, halflife: int, lag: int = 2) -> np.ndarray:
    """因子收益的 EWMA 协方差，附 Newey-West 自相关修正；end 为最后一个可用日。"""
    window = factor[: end + 1]
    window = window[np.isfinite(window).all(axis=1)]
    if window.shape[0] < 20:
        return np.full((factor.shape[1],) * 2, np.nan)
    n = window.shape[0]
    weights = 0.5 ** ((n - 1 - np.arange(n)) / halflife)
    weights /= weights.sum()
    centered = window - weights @ window
    cov = (centered * weights[:, None]).T @ centered
    for l in range(1, lag + 1):
        # 滞后项对 (t, t-l) 使用对称的 EWMA 权重，避免只给较早观测加权
        pair = 0.5 * (weights[l:] + weights[: n - l])
        overlap = (centered[l:] * pair[:, None]).T @ centered[: n - l]
        cov += (1.0 - l / (lag + 1)) * (overlap + overlap.T)
    return cov


def newey_west_t(series: np.ndarray, lag: int = 2) -> float:
    """Newey-West 修正的均值 t 值，滞后权重为 Bartlett。"""
    values = np.asarray(series, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = values.size
    if n < 3:
        return float("nan")
    centered = values - values.mean()
    gamma0 = float(centered @ centered) / n
    long_run = gamma0
    for l in range(1, min(lag, n - 1) + 1):
        gamma = float(centered[l:] @ centered[:-l]) / n
        long_run += 2.0 * (1.0 - l / (lag + 1.0)) * gamma
    # 有限样本下 NW 方差可能为负，保底使用一半的 gamma0
    long_run = max(long_run, 0.5 * gamma0)
    variance = max(long_run / n, 1e-30)
    return float(values.mean() / np.sqrt(variance))


def ewma_var(values: np.ndarray, end: int, halflife: int) -> np.ndarray:
    """逐列的特异方差 EWMA，缺失日沿用上一期估计。"""
    lam = 0.5 ** (1.0 / halflife)
    state = np.full(values.shape[1], np.nan)
    for t in range(end + 1):
        v = values[t].astype(np.float64)
        ok = np.isfinite(v)
        blended = np.where(np.isfinite(state), lam * state + (1 - lam) * v, v)
        state = np.where(ok, blended, state)
    return state

def ewma_var_at(values: np.ndarray, ends: list[int], halflife: int) -> np.ndarray:
    """在升序的多个 end 上返回特异方差 EWMA，单次前向扫描。"""
    lam = 0.5 ** (1.0 / halflife)
    state = np.full(values.shape[1], np.nan)
    out = np.full((len(ends), values.shape[1]), np.nan)
    k = 0
    for t in range(int(ends[-1]) + 1):
        v = values[t].astype(np.float64)
        ok = np.isfinite(v)
        blended = np.where(np.isfinite(state), lam * state + (1 - lam) * v, v)
        state = np.where(ok, blended, state)
        while k < len(ends) and ends[k] == t:
            out[k] = state
            k += 1
    return out


def psd_project(matrix: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """特征值截断，把协方差矩阵投影到半正定。"""
    value, vector = np.linalg.eigh((matrix + matrix.T) / 2.0)
    return (vector * np.maximum(value, floor)) @ vector.T

def eigen_adjust(cov: np.ndarray, shrink: float = EIGEN_SHRINK) -> np.ndarray:
    """低于均值的特征值向均值收缩，缩放后保持协方差矩阵的迹。"""
    value, vector = np.linalg.eigh((cov + cov.T) / 2.0)
    mean = value.mean()
    adjusted = np.where(value < mean, value + shrink * (mean - value), value)
    adjusted *= value.sum() / adjusted.sum()
    return (vector * np.maximum(adjusted, 1e-12)) @ vector.T


def volatility_adjust(cov: np.ndarray, factor: np.ndarray, end: int,
                      window: int = TRADING_DAYS,
                      floor: float = VOL_FLOOR,
                      ceiling: float = VOL_CEILING) -> np.ndarray:
    """近 252 日因子收益的 Mahalanobis 尺度校准（CNE5 VRA 的稳健近似）。

    用 ``stat`` 的 99% Winsorized mean 除以因子数估计尺度，允许上调或下调，
    并限制在 ``[floor, ceiling]``；完整 CNE5 VRA 的模拟/Eigenfactor 步骤
    未实现，见模块 docstring。
    """
    recent = factor[max(0, end - window + 1): end + 1]
    recent = recent[np.isfinite(recent).all(axis=1)]
    if recent.shape[0] < 60:
        return cov
    stat = np.einsum("ij,jk,ik->i", recent, np.linalg.pinv(cov), recent)
    stat = stat[np.isfinite(stat)]
    if stat.size < 20:
        return cov
    k = cov.shape[0]
    # Winsorized mean：保留尾部信息，但不让单个极端统计量主导尺度
    upper = max(float(np.percentile(stat, 99.0)), 1.0)
    winsor = np.clip(stat, 0.0, upper)
    scale = np.sqrt(max(float(np.mean(winsor)) / k, 1e-12))
    return cov * float(np.clip(scale, floor, ceiling)) ** 2