# 격자의 표면 압력과 첫 벽 셀 속도로 항력·양력을 다시 적분하고 법선·정체점·박리를 검사하는 모듈
import numpy as np

NU = 1.56e-5  # 자료를 만든 해석의 동점성계수. 코드 길이는 1 m


def rotate(alpha):
    """x, y 성분을 항력, 양력 성분으로 바꾸는 행렬. alpha 는 도."""
    a = np.radians(alpha)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def loop(points, lines):
    """뒷전에서 시작해 윗면, 앞전, 아랫면을 돌아오는 점 번호. 마지막 점은 첫 점과 같다."""
    near = [[] for _ in points]
    for a, b in lines:
        near[a].append(b)
        near[b].append(a)
    assert all(len(n) == 2 for n in near), "표면이 한 바퀴로 이어지지 않는다"
    order = [int(np.argmax(points[:, 0]))]
    order.append(max(near[order[0]], key=lambda i: points[i, 1]))
    while order[-1] != order[0]:
        a, b = near[order[-1]]
        order.append(b if a == order[-2] else a)
    assert len(order) == len(points) + 1
    return np.array(order)


def wall_cells(quads, edges):
    """표면 선분(점 번호 쌍)마다 그 변을 가진 사각형 셀의 번호."""
    n = quads.max() + 1
    sides = np.sort(np.stack([quads, np.roll(quads, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    keys = sides[:, 0] * n + sides[:, 1]
    want = np.sort(edges, axis=1)
    want = want[:, 0] * n + want[:, 1]
    order = np.argsort(keys)
    at = order[np.searchsorted(keys, want, sorter=order)]
    assert (keys[at] == want).all(), "벽 셀을 찾지 못한 선분이 있다"
    return at // 4


def integrate(xy, pc, uc, center, u, alpha):
    """닫힌 표면을 적분한다.

    xy      표면 점 (n+1, 2). 뒷전에서 시작해 반시계 방향으로 돌고 첫 점으로 끝난다
    pc      선분마다 압력 / 밀도
    uc      선분마다 첫 벽 셀의 속도 (n, 2)
    center  첫 벽 셀의 중심 (n, 2)
    """
    d = np.diff(xy, axis=0)
    length = np.hypot(*d.T)
    mid = (xy[1:] + xy[:-1]) / 2
    normal = np.stack([d[:, 1], -d[:, 0]], 1) / length[:, None]
    normal *= np.sign(((center - mid) * normal).sum(1))[:, None]  # 유체 쪽
    h = ((center - mid) * normal).sum(1)
    ut = uc - (uc * normal).sum(1)[:, None] * normal
    q, r = 0.5 * u * u, rotate(alpha)
    cdp, clp = r @ (-(pc * length)[:, None] * normal).sum(0) / q
    cdv, clv = r @ (NU * ut * (length / h)[:, None]).sum(0) / q
    return {
        "cl_int": clp + clv, "cd_int": cdp + cdv, "cdp_int": cdp, "cdv_int": cdv,
        "closure": np.abs((normal * length[:, None]).sum(0)).max(),
        "cp_min": pc.min() / q, "cp_max": pc.max() / q,
    }


def stagnation(xy, pc, uc):
    """정체점 바로 뒤 선분의 번호와, 선분마다 잰 벽 방향 속도(뒷전, 윗면, 앞전, 아랫면 순서)."""
    x = (xy[1:, 0] + xy[:-1, 0]) / 2
    along = (uc * np.diff(xy, axis=0)).sum(1)
    front = np.flatnonzero((x[:-1] < 0.5) & (along[:-1] < 0) & (along[1:] >= 0))
    peak = np.argmax(np.where(x < 0.5, pc, -np.inf))
    return front[np.argmin(np.abs(front - peak))] + 1, along  # 압력 최대점에 가장 가까운 갈림길


def separation(xy, pc, uc):
    """정체점에서 뒷전까지 벽 흐름이 처음 거꾸로 가는 x/c. 없으면 빈 값.

    윗면과 아랫면은 정체점에서 나눈다. 뒷전 끝 0.5% 는 재순환이 늘 있을 수 있어 보지 않는다.
    """
    x = (xy[1:, 0] + xy[:-1, 0]) / 2
    stop, along = stagnation(xy, pc, uc)
    out = {}
    for name, side, forward in (("sep_upper", slice(None, stop), -1), ("sep_lower", slice(stop, None), 1)):
        back = (along[side] * forward < 0) & (x[side] < 0.995)
        out[name] = x[side][back].min() if back.any() else np.nan
    return out


def outer_balance(points, quads, vel, p, nut, grad, on_wall, u, alpha):
    """바깥 테두리의 운동량 수지로 구한 (CD, CL). 표면 적분과 무관한 확인용."""
    sides = np.stack([quads, np.roll(quads, -1, axis=1)], axis=2).reshape(-1, 2)
    key = np.sort(sides, axis=1) @ [len(points), 1]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    e = sides[first[count == 1]]
    e = e[~on_wall[e].all(1)]
    d = points[e[:, 1]] - points[e[:, 0]]
    normal = np.stack([d[:, 1], -d[:, 0]], 1)
    x, y = points[quads].transpose(2, 0, 1)
    if (x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum() < 0:  # 셀이 시계 방향이면 뒤집는다
        normal = -normal
    ve, flux = vel[e].mean(1), (vel[e].mean(1) * normal).sum(1)
    shear = (NU + nut[e].mean(1))[:, None, None] * (grad + grad.transpose(0, 2, 1))[e].mean(1)
    free = u * np.array([np.cos(np.radians(alpha)), np.sin(np.radians(alpha))])
    force = (np.einsum("eij,ej->i", shear, normal) - (p[e].mean(1)[:, None] * normal).sum(0)
             - ((ve - free) * flux[:, None]).sum(0))  # 유량 오차가 힘으로 새지 않게 자유류를 뺀다
    return rotate(alpha) @ force / (0.5 * u * u)


def read_case(archive, name, folder):
    """zip 에서 한 건의 (internal, aerofoil) 을 읽는다. folder 는 잠깐 쓰는 폴더."""
    import pyvista as pv
    meshes = []
    for part in ("internal.vtu", "aerofoil.vtp"):
        path = folder / f"{name}_{part}"
        path.write_bytes(archive.read(f"Dataset/{name}/{name}_{part}"))
        meshes.append(pv.read(path))
        path.unlink()
    return meshes


def wall_data(grid, foil):
    """격자에서 integrate 에 넣을 (xy, pc, uc, center) 와 벽 점 번호를 꺼낸다."""
    points = np.asarray(grid.points, float)[:, :2]
    quads = np.asarray(grid.cells).reshape(-1, 5)
    assert (quads[:, 0] == 4).all()
    quads = quads[:, 1:]
    surf = np.asarray(foil.points, float)[:, :2]
    lines = np.asarray(foil.lines).reshape(-1, 3)[:, 1:]
    order = loop(surf, lines)
    segment = {frozenset(s): k for k, s in enumerate(lines.tolist())}
    segment = [segment[frozenset(s)] for s in zip(order[:-1].tolist(), order[1:].tolist())]
    at = {tuple(p): i for i, p in enumerate(points.tolist())}
    node = np.array([at[tuple(p)] for p in surf[order].tolist()])  # 두 파일의 좌표는 비트까지 같다
    cell = wall_cells(quads, np.stack([node[:-1], node[1:]], 1))
    return (surf[order], np.asarray(foil.cell_data["p"], float)[segment],
            np.asarray(grid.cell_data["U"], float)[cell, :2], points[quads[cell]].mean(1), node)
