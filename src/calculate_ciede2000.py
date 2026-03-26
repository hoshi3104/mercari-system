from typing import Dict, List, Tuple, Optional, Any
import math

def delta_e_ciede2000(
    lab1: Tuple[float, float, float],
    lab2: Tuple[float, float, float],
) -> float:
    """CIEDE2000 色差。kL=kC=kH=1 前提。"""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2

    avg_L = (L1 + L2) / 2.0
    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    avg_C = (C1 + C2) / 2.0

    if avg_C == 0:
        G = 0.0
    else:
        avg_C7 = avg_C ** 7
        G = 0.5 * (1 - math.sqrt(avg_C7 / (avg_C7 + 25.0 ** 7)))

    a1p = (1 + G) * a1
    a2p = (1 + G) * a2
    C1p = math.hypot(a1p, b1)
    C2p = math.hypot(a2p, b2)

    def _hp(ap: float, b: float) -> float:
        if ap == 0 and b == 0:
            return 0.0
        h = math.degrees(math.atan2(b, ap))
        return h + 360.0 if h < 0 else h

    h1p = _hp(a1p, b1)
    h2p = _hp(a2p, b2)

    dLp = L2 - L1
    dCp = C2p - C1p

    if C1p * C2p == 0:
        dhp = 0.0
    else:
        dhp = h2p - h1p
        if dhp > 180.0:
            dhp -= 360.0
        elif dhp < -180.0:
            dhp += 360.0
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2.0))

    avg_Lp = (L1 + L2) / 2.0
    if C1p * C2p == 0:
        avg_Hp = h1p + h2p
    else:
        if abs(h1p - h2p) > 180.0:
            avg_Hp = (h1p + h2p + 360.0) / 2.0
        else:
            avg_Hp = (h1p + h2p) / 2.0

    T = (
        1
        - 0.17 * math.cos(math.radians(avg_Hp - 30))
        + 0.24 * math.cos(math.radians(2 * avg_Hp))
        + 0.32 * math.cos(math.radians(3 * avg_Hp + 6))
        - 0.20 * math.cos(math.radians(4 * avg_Hp - 63))
    )

    dtheta = 30.0 * math.exp(-((avg_Hp - 275.0) / 25.0) ** 2)
    avg_Cp = (C1p + C2p) / 2.0
    Rc = 2.0 * math.sqrt((avg_Cp ** 7) / (avg_Cp ** 7 + 25.0 ** 7))

    Sl = 1 + (0.015 * ((avg_Lp - 50.0) ** 2)) / math.sqrt(
        20.0 + (avg_Lp - 50.0) ** 2
    )
    Sc = 1 + 0.045 * avg_Cp
    Sh = 1 + 0.015 * avg_Cp * T

    Rt = -math.sin(math.radians(2.0 * dtheta)) * Rc

    dE = math.sqrt(
        (dLp / Sl) ** 2
        + (dCp / Sc) ** 2
        + (dHp / Sh) ** 2
        + Rt * (dCp / Sc) * (dHp / Sh)
    )
    return dE