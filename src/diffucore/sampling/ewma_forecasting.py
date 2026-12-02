"""EWMA forecast of the x0 estimate (galpt/infinity-diffusion, sampler/milstein-ewma, MIT).

On a planned share of the low-noise steps the model is skipped and an exponentially
weighted moving average of the x0 estimates it produced earlier stands in for it. The
plan is fixed per run. Of the steps 1..n-2 whose noise level is below ``sigma_limit``,
``int(ratio * n)`` are picked, spread evenly, so the first and last step always call the
model.

``sigma_limit`` is a flow-equivalent noise level in (0, 1], so one setting means the same
point of the trajectory for every family. :class:`FlowForecaster` reads a rectified-flow σ
as is, and :class:`UNetForecaster` maps an SD/SDXL (VE) σ to σ/(1+σ), the flow σ of the
same signal-to-noise ratio. A limit of 0.75 is VE σ 3.0.
"""

from __future__ import annotations

import abc
from typing import Callable

import torch

Denoise = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class EwmaForecaster(abc.ABC):
    """One run's forecast plan and EWMA state.

    ``plan(sigmas)`` fixes the forecast steps and clears the state. A closed-form loop asks
    ``skips(i)`` each step and, on a forecast step, integrates with ``velocity(x, σ)``
    toward :attr:`level`; otherwise it calls the model and passes the x0 estimate to
    ``observe``. A registry sampler gets ``wrap(denoise)``, which matches the first model
    call at a planned step's σ instead. A step is only forecast once a level exists.

    With ``ratio`` 0 the forecaster is off. ``wrap`` then returns the denoiser unchanged,
    ``observe`` keeps nothing and ``skips`` is always False, so the run is the same as
    without it.
    """

    def __init__(self, ratio: float = 0.0, sigma_limit: float = 0.75, beta: float = 0.8):
        self.ratio = ratio
        self.sigma_limit = sigma_limit
        self.beta = beta
        self._steps: frozenset[int] = frozenset()
        self._pending: dict[int, float] = {}
        self._total = 0
        self._level: torch.Tensor | None = None
        self._used = 0

    @classmethod
    def for_architecture(cls, architecture: str, ratio: float, sigma_limit: float) -> "EwmaForecaster":
        """The forecaster for a model family (``model.spec.architecture``)."""
        try:
            forecaster = _BY_ARCHITECTURE[architecture]
        except KeyError:
            raise ValueError(f"no EWMA forecaster for architecture {architecture!r}") from None
        return forecaster(ratio, sigma_limit)

    @property
    def ratio(self) -> float:
        """Share of the steps to forecast, in [0, 1); 0 is off."""
        return self._ratio

    @ratio.setter
    def ratio(self, value: float) -> None:
        value = float(value or 0.0)
        if not 0.0 <= value < 1.0:
            raise ValueError(f"forecast_ratio must be in [0, 1); got {value}")
        self._ratio = value

    @property
    def sigma_limit(self) -> float:
        """Flow-equivalent noise level in (0, 1] below which a step may be forecast."""
        return self._sigma_limit

    @sigma_limit.setter
    def sigma_limit(self, value: float) -> None:
        value = float(value)
        if not 0.0 < value <= 1.0:
            raise ValueError(f"forecast_sigma must be in (0, 1]; got {value}")
        self._sigma_limit = value

    @property
    def beta(self) -> float:
        """Weight of the newest x0 estimate in the average, in (0, 1]."""
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        value = float(value)
        if not 0.0 < value <= 1.0:
            raise ValueError(f"beta must be in (0, 1]; got {value}")
        self._beta = value

    @property
    def enabled(self) -> bool:
        """Whether any step may be forecast (``ratio`` > 0)."""
        return self._ratio > 0.0

    @property
    def steps(self) -> frozenset[int]:
        """Indices of the planned forecast steps."""
        return self._steps

    @property
    def level(self) -> torch.Tensor | None:
        """The current average of the observed x0 estimates (fp32), None before the
        first. ``observe`` replaces it rather than updating it in place, so callers may
        hold on to it but must not modify it."""
        return self._level

    @property
    def used(self) -> int:
        """Steps forecast so far this run."""
        return self._used

    @abc.abstractmethod
    def _noise_level(self, sigma: float) -> float:
        """The family's σ as a flow-equivalent noise level in [0, 1]."""

    def plan(self, sigmas) -> None:
        """Fix the forecast steps for the descending ``sigmas`` ([steps + 1]) and clear the
        average. Off, the plan is empty and ``sigmas`` is not read."""
        self._level, self._used = None, 0
        self._steps, self._pending = frozenset(), {}
        if not self.enabled:
            return
        sig = [float(s) for s in sigmas]
        self._total = len(sig) - 1
        cand = [i for i in range(1, self._total - 1) if self._noise_level(sig[i]) < self._sigma_limit]
        n = len(cand)
        budget = min(int(self._ratio * self._total), n)
        # Bresenham spread. Candidate j is taken when the running share (j+1)·budget/n
        # crosses an integer.
        self._steps = frozenset(c for j, c in enumerate(cand) if (j + 1) * budget // n > j * budget // n)
        self._pending = {i: sig[i] for i in self._steps}

    def snapshot(self) -> tuple:
        """The run state (average, unclaimed steps, count) for :meth:`restore`, so the
        reward samplers can give each particle its own. The average is shared, not
        copied: ``observe`` replaces it rather than updating it in place."""
        return self._level, dict(self._pending), self._used

    def restore(self, state: tuple) -> None:
        """Return to a :meth:`snapshot`."""
        self._level, pending, self._used = state
        self._pending = dict(pending)

    def skips(self, i: int) -> bool:
        """Whether step ``i`` of a closed-form loop is forecast. Counts it when it is."""
        hit = i in self._steps and self._level is not None
        self._used += hit
        return hit

    def velocity(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """The step derivative ``(x − level)/σ`` toward the average, in ``x``'s dtype.
        For a flow model it is the CONST velocity, so the Euler step is exact for a
        constant x0; for SD/SDXL it is the usual k-diffusion derivative."""
        return ((x.float() - self._level) / sigma).to(x.dtype)

    def observe(self, x0: torch.Tensor) -> None:
        """Fold the model's x0 estimate into the average."""
        if not self.enabled:
            return
        x0 = x0.float()
        self._level = x0.clone() if self._level is None else self._beta * x0 + (1.0 - self._beta) * self._level

    def wrap(self, denoise: Denoise) -> Denoise:
        """``denoise(x, σ) -> x0`` for a registry sampler. The first call at a planned
        step's σ (relative tolerance 1e-5) returns a copy of the average in ``x``'s dtype,
        and every other call runs ``denoise`` and observes its result. Off, this is
        ``denoise`` itself."""
        if not self.enabled:
            return denoise

        def forecast_or_denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            if self._take(sigma):
                return self._level.to(x.dtype, copy=True)
            x0 = denoise(x, sigma)
            self.observe(x0)
            return x0

        return forecast_or_denoise

    def _take(self, sigma: torch.Tensor) -> bool:
        """Is this the first model call at a planned step's σ? Claims the step when it is."""
        if self._level is None or not self._pending:
            return False
        s = float(sigma.max())
        for i, p in self._pending.items():
            if abs(p - s) <= 1e-5 * p:
                del self._pending[i]
                self._used += 1
                return True
        return False

    def report(self) -> None:
        """Print how many steps the run forecast (nothing when off)."""
        if self.enabled:
            print(f"[forecast] {self._used}/{self._total} steps forecast", flush=True)


class FlowForecaster(EwmaForecaster):
    """The rectified-flow families (Anima, FLUX, Krea 2, MOSS-Image, Z-Image), whose σ in
    [0, 1] already is the noise level."""

    def _noise_level(self, sigma: float) -> float:
        return sigma


class UNetForecaster(EwmaForecaster):
    """SD1.5/SDXL. Their VE state ``x = x0 + σ·ε`` scaled by 1/(1+σ) is a flow state
    with noise level σ/(1+σ)."""

    def _noise_level(self, sigma: float) -> float:
        return sigma / (1.0 + sigma)


_BY_ARCHITECTURE: dict[str, type[EwmaForecaster]] = {
    "sd15": UNetForecaster,
    "sdxl": UNetForecaster,
    "anima": FlowForecaster,
    "flux1": FlowForecaster,
    "flux2": FlowForecaster,
    "krea2": FlowForecaster,
    "moss_image": FlowForecaster,
    "z_image": FlowForecaster,
}
