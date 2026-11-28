"""
Değişken genişlikli kanalda 1D Sığ Su Denklemleri — sonlu hacimler + HLL.

Yönetici denklemler (dikdörtgen kesit, genişlik B(x), taban z_b(x)):

    ∂(B h)/∂t + ∂(B q)/∂x = 0
    ∂(B q)/∂t + ∂(B (q u + g h²/2))/∂x =  g h²/2 · dB/dx
                                          − g B h · dz_b/dx
                                          − B · g n² |u| u / h^{1/3}
                                          + B · τ_w / ρ_w

Sayısal yöntem
--------------
* Hücre ortalamalı birinci derece sonlu hacimler, arayüzlerde HLL akısı.
* Taban eğimi için Audusse ve ark. (2004) hidrostatik yeniden yapılandırma
  ("well-balanced": durgun göl çözümü makine hassasiyetinde korunur).
* Genişlik değişimi kaynak terimi, yüz genişlikleriyle ayrıklaştırılır;
  böylece durgun su dengesi değişken B(x) ile de korunur.
* Zaman integrasyonu: SSP-RK2 (Heun), dinamik CFL (varsayılan 0.45).
* Manning sürtünmesi yarı-örtük (semi-implicit) uygulanır → katı sistemde kararlı.

Konvansiyon: x=0 Karadeniz (kuzey) ucu, x=L Marmara (güney) ucu.
u > 0 güneye (Marmara'ya doğru) akış demektir.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Union

import numpy as np

from .geometry import ChannelGeometry
from .hll import G_DEFAULT, hll_flux

Value = Union[float, Callable[[float], float]]

RHO_WATER = 1015.0  # Boğaz yüzey suyu için tipik yoğunluk [kg/m³]


@dataclass
class BoundaryCondition:
    """Parametrik sınır koşulu.

    kind:
      * ``"level"``        – sabit/zamana bağlı su seviyesi η [m] (value)
      * ``"discharge"``    – toplam debi Q [m³/s], +x yönü (güneye) pozitif
      * ``"transmissive"`` – sıfır gradyan (serbest çıkış)
      * ``"wall"``         – katı duvar (yansıtıcı)
    """

    kind: str = "transmissive"
    value: Optional[Value] = None

    def __post_init__(self) -> None:
        allowed = {"level", "discharge", "transmissive", "wall"}
        if self.kind not in allowed:
            raise ValueError(f"Bilinmeyen sınır tipi {self.kind!r}; {allowed}")
        if self.kind in {"level", "discharge"} and self.value is None:
            raise ValueError(f"{self.kind!r} sınır koşulu bir 'value' gerektirir.")

    def at(self, t: float) -> float:
        v = self.value
        return float(v(t)) if callable(v) else float(v)  # type: ignore[arg-type]


@dataclass
class SolverConfig:
    cfl: float = 0.45
    g: float = G_DEFAULT
    manning_n: float = 0.025          # Manning pürüzlülüğü [s/m^(1/3)]
    wind_stress: Value = 0.0          # eksen boyu rüzgâr gerilmesi [Pa], + güneye
    h_dry: float = 1e-6
    max_steps: int = 5_000_000

    def __post_init__(self) -> None:
        if not (0.0 < self.cfl <= 1.0):
            raise ValueError("CFL (0, 1] aralığında olmalı.")


@dataclass
class SimulationResult:
    geometry: ChannelGeometry
    times: np.ndarray
    h: np.ndarray        # (nt, N) derinlik [m]
    u: np.ndarray        # (nt, N) kesit ortalamalı hız [m/s]
    eta: np.ndarray      # (nt, N) serbest yüzey kotu [m]
    discharge: np.ndarray  # (nt, N) Q = B h u [m³/s]
    n_steps: int
    dt_min: float
    dt_max: float

    @property
    def x(self) -> np.ndarray:
        return self.geometry.x_centers

    def final(self) -> dict:
        return {"x": self.x, "h": self.h[-1], "u": self.u[-1],
                "eta": self.eta[-1], "Q": self.discharge[-1]}


class ShallowWater1D:
    """Değişken genişlikli kanal için 1D HLL sığ su çözücüsü."""

    def __init__(self, geometry: ChannelGeometry,
                 north_bc: BoundaryCondition,
                 south_bc: BoundaryCondition,
                 config: Optional[SolverConfig] = None) -> None:
        self.geo = geometry
        self.cfg = config or SolverConfig()
        self.bc_left = north_bc
        self.bc_right = south_bc
        n = geometry.n_cells
        self.dx = geometry.dx
        self.Bf = geometry.width_faces
        self.Bc = geometry.width_cells
        # ghost hücreli (N+2) yardımcı diziler
        self.zg = np.concatenate([[geometry.bed_cells[0]], geometry.bed_cells,
                                  [geometry.bed_cells[-1]]])
        self.h = np.zeros(n)
        self.q = np.zeros(n)
        self.t = 0.0

    # ------------------------------------------------------------------ IC
    def set_initial(self, eta: Union[float, np.ndarray] = 0.0,
                    u: Union[float, np.ndarray] = 0.0) -> None:
        """Başlangıç koşulu: serbest yüzey η(x) ve hız u(x)."""
        eta = np.broadcast_to(np.asarray(eta, float), self.geo.bed_cells.shape)
        self.h = np.maximum(eta - self.geo.bed_cells, 0.0)
        self.q = self.h * np.broadcast_to(np.asarray(u, float), self.h.shape)
        self.t = 0.0

    def set_initial_depth(self, h: np.ndarray, u: Union[float, np.ndarray] = 0.0) -> None:
        self.h = np.maximum(np.asarray(h, float).copy(), 0.0)
        self.q = self.h * np.broadcast_to(np.asarray(u, float), self.h.shape)
        self.t = 0.0

    # ------------------------------------------------------------ helpers
    def velocity(self, h: Optional[np.ndarray] = None,
                 q: Optional[np.ndarray] = None) -> np.ndarray:
        h = self.h if h is None else h
        q = self.q if q is None else q
        return np.where(h > self.cfg.h_dry, q / np.maximum(h, self.cfg.h_dry), 0.0)

    def _ghost(self, bc: BoundaryCondition, h_in: float, q_in: float,
               z_g: float, B_g: float, t: float, side: str):
        if bc.kind == "transmissive":
            return h_in, q_in
        if bc.kind == "wall":
            return h_in, -q_in
        if bc.kind == "level":
            return max(bc.at(t) - z_g, 0.0), q_in
        # discharge
        return h_in, bc.at(t) / B_g

    def _with_ghosts(self, h: np.ndarray, q: np.ndarray, t: float):
        hl, ql = self._ghost(self.bc_left, h[0], q[0], self.zg[0], self.Bf[0], t, "N")
        hr, qr = self._ghost(self.bc_right, h[-1], q[-1], self.zg[-1], self.Bf[-1], t, "S")
        return (np.concatenate([[hl], h, [hr]]), np.concatenate([[ql], q, [qr]]))

    def _wind(self, t: float) -> float:
        w = self.cfg.wind_stress
        return float(w(t)) if callable(w) else float(w)

    def compute_dt(self, h: Optional[np.ndarray] = None,
                   q: Optional[np.ndarray] = None) -> float:
        """Dinamik CFL zaman adımı: dt = CFL · min(dx / (|u| + √(g h)))."""
        h = self.h if h is None else h
        u = self.velocity(h, self.q if q is None else q)
        s = np.abs(u) + np.sqrt(self.cfg.g * h)
        smax = np.where(s > 1e-12, s, 1e-12)
        return float(self.cfg.cfl * np.min(self.dx / smax))

    # ----------------------------------------------------------- spatial
    def _rhs(self, h: np.ndarray, q: np.ndarray, t: float):
        """Korunum değişkenleri (A=Bh, Qb=Bq) için zaman türevleri."""
        g, hd = self.cfg.g, self.cfg.h_dry
        hg, qg = self._with_ghosts(h, q, t)
        ug = np.where(hg > hd, qg / np.maximum(hg, hd), 0.0)
        eta = hg + self.zg

        # Hidrostatik yeniden yapılandırma (Audusse 2004)
        zf = np.maximum(self.zg[:-1], self.zg[1:])
        hLs = np.maximum(0.0, eta[:-1] - zf)
        hRs = np.maximum(0.0, eta[1:] - zf)
        uL, uR = ug[:-1], ug[1:]
        Fh, Fq, _ = hll_flux(hLs, uL, hRs, uR, g, hd)

        hi = h
        # sol/sağ yüz için momentum akısı düzeltmeleri
        Fq_right_face = Fq[1:] + 0.5 * g * (hi ** 2 - hLs[1:] ** 2)
        Fq_left_face = Fq[:-1] + 0.5 * g * (hi ** 2 - hRs[:-1] ** 2)

        Bl, Br = self.Bf[:-1], self.Bf[1:]
        dA = -(Br * Fh[1:] - Bl * Fh[:-1]) / self.dx
        dQ = (-(Br * Fq_right_face - Bl * Fq_left_face) / self.dx
              + 0.5 * g * hi ** 2 * (Br - Bl) / self.dx
              + self.Bc * self._wind(t) / RHO_WATER * (hi > hd))
        return dA, dQ

    def _friction(self, h: np.ndarray, q: np.ndarray, dt: float) -> np.ndarray:
        n = self.cfg.manning_n
        if n <= 0:
            return q
        hs = np.maximum(h, self.cfg.h_dry)
        fac = 1.0 + dt * self.cfg.g * n * n * np.abs(q) / hs ** (7.0 / 3.0)
        return np.where(h > self.cfg.h_dry, q / fac, 0.0)

    def _euler(self, h, q, t, dt):
        dA, dQ = self._rhs(h, q, t)
        A = self.Bc * h + dt * dA
        Qb = self.Bc * q + dt * dQ
        hn = np.maximum(A / self.Bc, 0.0)
        qn = np.where(hn > self.cfg.h_dry, Qb / self.Bc, 0.0)
        return hn, self._friction(hn, qn, dt)

    def step(self, dt: Optional[float] = None) -> float:
        """Tek SSP-RK2 adımı. Kullanılan dt'yi döndürür."""
        dt = self.compute_dt() if dt is None else dt
        h1, q1 = self._euler(self.h, self.q, self.t, dt)
        h2, q2 = self._euler(h1, q1, self.t + dt, dt)
        self.h = 0.5 * (self.h + h2)
        self.q = 0.5 * (self.q + q2)
        self.h = np.maximum(self.h, 0.0)
        self.t += dt
        if not np.all(np.isfinite(self.h)) or not np.all(np.isfinite(self.q)):
            raise FloatingPointError(f"Çözüm t={self.t:.1f}s anında ıraksadı.")
        return dt

    # ---------------------------------------------------------------- run
    def run(self, t_end: float, n_snapshots: int = 10,
            callback: Optional[Callable[["ShallowWater1D"], None]] = None
            ) -> SimulationResult:
        """t_end saniyeye kadar ilerlet, eşit aralıklı anlık görüntüler kaydet."""
        out_times = np.linspace(self.t, t_end, n_snapshots + 1)
        H: List[np.ndarray] = [self.h.copy()]
        U: List[np.ndarray] = [self.velocity()]
        dts: List[float] = []
        k = 1
        steps = 0
        while k < out_times.size:
            dt = min(self.compute_dt(), out_times[k] - self.t)
            if dt <= 0:
                k += 1
                continue
            self.step(dt)
            dts.append(dt)
            steps += 1
            if callback:
                callback(self)
            if self.t >= out_times[k] - 1e-9:
                H.append(self.h.copy())
                U.append(self.velocity())
                k += 1
            if steps > self.cfg.max_steps:
                raise RuntimeError("max_steps aşıldı.")
        H_arr, U_arr = np.array(H), np.array(U)
        return SimulationResult(
            geometry=self.geo, times=out_times, h=H_arr, u=U_arr,
            eta=H_arr + self.geo.bed_cells, discharge=H_arr * U_arr * self.Bc,
            n_steps=steps, dt_min=min(dts) if dts else 0.0,
            dt_max=max(dts) if dts else 0.0)

    def total_volume(self) -> float:
        return float(np.sum(self.h * self.Bc * self.dx))


# ---------------------------------------------------------------- facade
def run_bosphorus(eta_north: float = 0.35, eta_south: float = 0.0,
                  n_cells: int = 200, t_end: float = 12 * 3600.0,
                  n_snapshots: int = 12, manning_n: float = 0.025,
                  wind_stress: float = 0.0, cfl: float = 0.45,
                  north_discharge: Optional[float] = None,
                  geometry: Optional[ChannelGeometry] = None) -> SimulationResult:
    """Boğaz senaryosunu tek çağrıyla çalıştır.

    Parametreler
    ------------
    eta_north, eta_south : Karadeniz ve Marmara su seviyeleri [m].
        Gerçekte Karadeniz ortalama ~0.3–0.5 m daha yüksektir.
    north_discharge : verilirse kuzey sınırı 'discharge' tipine geçer [m³/s].
    wind_stress : eksen boyunca yüzey rüzgâr gerilmesi [Pa], + güneye.
    """
    from .geometry import bosphorus_geometry

    geo = geometry or bosphorus_geometry(n_cells)
    north = (BoundaryCondition("discharge", north_discharge)
             if north_discharge is not None else BoundaryCondition("level", eta_north))
    south = BoundaryCondition("level", eta_south)
    solver = ShallowWater1D(geo, north, south,
                            SolverConfig(cfl=cfl, manning_n=manning_n,
                                         wind_stress=wind_stress))
    eta0 = np.interp(geo.x_centers, [0, geo.length],
                     [eta_north if north_discharge is None else eta_south, eta_south])
    solver.set_initial(eta=eta0, u=0.0)
    return solver.run(t_end, n_snapshots)
