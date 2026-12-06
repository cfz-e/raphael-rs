// Added by cfz-e (low-memory branch): see CFZ-E-CHANGES.md
//! Admissible (optimistic) relaxation of Pareto fronts, used to shrink precomputed bound tables,
//! and the memory options of the solver.

use super::ParetoValue;

/// Relaxation parameters of stored Pareto fronts.
#[derive(Debug, Clone, Copy)]
pub struct RelaxParams {
    /// Points of a stored QualityUb front are merged while their Quality is within this
    /// absolute amount of the group's best Quality. 0 disables relaxation.
    pub qub_eps_quality: u16,
    /// Same, but in permille of max Quality (the larger of the two tolerances is used).
    pub qub_eps_quality_permille: u16,
    /// Points are also merged while their Progress is within this amount of the group's first point.
    pub qub_eps_progress: u16,
    /// Exact (unrelaxed) fronts of the most recent `qub_exact_window` CP are kept during precompute,
    /// so that parents are computed from exact children and the error does not accumulate.
    pub qub_exact_window: u16,
    /// Quality / Progress tolerances for StepLb fronts (an exact window of the last
    /// `StepExactWindow::DEPTH` step budgets is always kept).
    pub step_eps_quality: u16,
    pub step_eps_progress: u16,
    /// While compression is active (see [`MemoryOptions`]), stored (relaxed) QualityUb / StepLb fronts
    /// are additionally rounded up to multiples of `2^bits` in Progress / Quality, which the packed
    /// encoding stores with fewer bits.
    pub qub_quant: Quantization,
    pub step_quant: Quantization,
}

impl RelaxParams {
    /// Tuned on Cosmic Exploration recipes (level 100, max Quality 14000-23000): identical final
    /// Quality and steps. Set everything to 0 for the original (exact) behavior.
    /// (Quantization to multiples of 16 cuts the packed size of stored fronts by about a third.)
    pub const DEFAULT: Self = Self {
        qub_eps_quality: 150,
        qub_eps_quality_permille: 0,
        qub_eps_progress: 100,
        qub_exact_window: 100,
        step_eps_quality: 50,
        step_eps_progress: 0,
        qub_quant: Quantization {
            progress_bits: 4,
            quality_bits: 4,
        },
        step_quant: Quantization {
            progress_bits: 4,
            quality_bits: 4,
        },
    };

    pub const EXACT: Self = Self {
        qub_eps_quality: 0,
        qub_eps_quality_permille: 0,
        qub_eps_progress: 0,
        qub_exact_window: 0,
        step_eps_quality: 0,
        step_eps_progress: 0,
        qub_quant: Quantization::NONE,
        step_quant: Quantization::NONE,
    };

    pub fn qub_eps_quality(&self, max_quality: u16) -> u16 {
        let permille =
            (u32::from(max_quality) * u32::from(self.qub_eps_quality_permille) / 1000) as u16;
        std::cmp::max(self.qub_eps_quality, permille)
    }
}

/// Memory/speed trade-offs of the solver. All of them keep the solver exact (same Quality and
/// steps); they change how much memory and time it takes.
///
/// "Compression" (quantization of stored fronts, transient QualityUb fronts) saves memory but costs
/// time, so it is only switched on once the memory in use reaches `compress_threshold`; it then
/// applies to everything stored from that point on.
#[derive(Debug, Clone, Copy)]
pub struct MemoryOptions {
    pub relax: RelaxParams,
    /// Partial expansion of search nodes (fewer queued nodes).
    pub partial_expansion: bool,
    /// Drop QualityUb fronts of transient states after precompute while compression is active.
    pub transient_fronts: bool,
    /// Compression is active once the memory gauge reaches this many bytes
    /// (`0` = from the start, `usize::MAX` = never).
    pub compress_threshold: usize,
    /// Memory in use (bytes), e.g. from a counting global allocator.
    /// `None`: the bytes reserved by the Pareto-front arena.
    pub memory_gauge: Option<fn() -> usize>,
}

impl Default for MemoryOptions {
    fn default() -> Self {
        Self {
            relax: RelaxParams::DEFAULT,
            partial_expansion: true,
            transient_fronts: true,
            compress_threshold: usize::MAX,
            memory_gauge: None,
        }
    }
}

impl MemoryOptions {
    /// Applies (native only) overrides from environment variables, meant for experiments:
    /// `RLX_EPS_Q`, `RLX_EPS_PERMILLE`, `RLX_EPS_P`, `RLX_WIN`, `RLX_STEP_EPS_Q`, `RLX_STEP_EPS_P`,
    /// `RLX_QUANT_P`, `RLX_QUANT_Q`, `RLX_STEP_QUANT_P`, `RLX_STEP_QUANT_Q`, `RAPHAEL_PEA` (0/1),
    /// `RAPHAEL_TRANSIENT` (0/1), `RAPHAEL_COMPRESS_MB`.
    pub fn with_env_overrides(mut self) -> Self {
        let p = &mut self.relax;
        env_param("RLX_EPS_Q", &mut p.qub_eps_quality);
        env_param("RLX_EPS_PERMILLE", &mut p.qub_eps_quality_permille);
        env_param("RLX_EPS_P", &mut p.qub_eps_progress);
        env_param("RLX_WIN", &mut p.qub_exact_window);
        env_param("RLX_STEP_EPS_Q", &mut p.step_eps_quality);
        env_param("RLX_STEP_EPS_P", &mut p.step_eps_progress);
        env_param("RLX_QUANT_P", &mut p.qub_quant.progress_bits);
        env_param("RLX_QUANT_Q", &mut p.qub_quant.quality_bits);
        env_param("RLX_STEP_QUANT_P", &mut p.step_quant.progress_bits);
        env_param("RLX_STEP_QUANT_Q", &mut p.step_quant.quality_bits);
        let mut flag = u8::from(self.partial_expansion);
        env_param("RAPHAEL_PEA", &mut flag);
        self.partial_expansion = flag != 0;
        let mut flag = u8::from(self.transient_fronts);
        env_param("RAPHAEL_TRANSIENT", &mut flag);
        self.transient_fronts = flag != 0;
        let mut mb = usize::MAX;
        env_param("RAPHAEL_COMPRESS_MB", &mut mb);
        if mb != usize::MAX {
            self.compress_threshold = mb << 20;
        }
        self
    }
}

/// Rounding of stored fronts (see `relax_front`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quantization {
    pub progress_bits: u8,
    pub quality_bits: u8,
}

impl Quantization {
    pub const NONE: Self = Self {
        progress_bits: 0,
        quality_bits: 0,
    };
}

fn env_param<T: std::str::FromStr>(_name: &str, _target: &mut T) {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(v) = std::env::var(_name).ok().and_then(|v| v.parse().ok()) {
        *_target = v;
    }
}

/// Writes into `out` a front that dominates `front` (sorted by Progress ascending, Quality descending):
/// consecutive points are merged into (max Progress, max Quality) while the group's Quality stays within
/// `eps_q` of the group's first point or its Progress within `eps_p` of the first point.
/// Every point of `front` is dominated by a point of `out`, so bounds read from `out` stay optimistic,
/// and for any Progress query the returned Quality exceeds the exact answer by at most `eps_q`
/// (or the answer comes from a point at most `eps_p` Progress further).
/// `out` is again strictly increasing in Progress and strictly decreasing in Quality.
/// Returns `false` (and leaves `out` unspecified) if nothing was merged.
///
/// With quantization, the points of `out` are additionally rounded up to multiples of `2^bits`
/// (and dominated points removed), so that `out` is still optimistic.
pub fn relax_front(
    front: &[ParetoValue],
    eps_q: u16,
    eps_p: u16,
    quant: Quantization,
    out: &mut Vec<ParetoValue>,
) -> bool {
    out.clear();
    if eps_q == 0 && eps_p == 0 && quant == Quantization::NONE {
        return false;
    }
    let mut i = 0;
    while i < front.len() {
        let head = front[i];
        let mut j = i;
        while let Some(next) = front.get(j + 1)
            && (head.quality - next.quality <= eps_q || next.progress - head.progress <= eps_p)
        {
            j += 1;
        }
        out.push(ParetoValue::new(front[j].progress, head.quality));
        i = j + 1;
    }
    if quant != Quantization::NONE {
        quantize(out, quant);
        return out.as_slice() != front;
    }
    out.len() != front.len()
}

/// Rounds all points up to multiples of `2^bits` and removes the points that become dominated.
fn quantize(front: &mut Vec<ParetoValue>, quant: Quantization) {
    let round_up = |value: u16, bits: u8| -> u16 {
        let mask = (1u32 << bits) - 1;
        std::cmp::min((u32::from(value) + mask) & !mask, u32::from(u16::MAX)) as u16
    };
    let mut len = 0;
    for i in 0..front.len() {
        let value = ParetoValue::new(
            round_up(front[i].progress, quant.progress_bits),
            round_up(front[i].quality, quant.quality_bits),
        );
        if len != 0 {
            let last = &mut front[len - 1];
            if value.progress <= last.progress {
                // Same Progress, lower or equal Quality: dominated by `last`.
                continue;
            }
            if value.quality >= last.quality {
                // Same Quality, more Progress: `last` is dominated.
                *last = value;
                continue;
            }
        }
        front[len] = value;
        len += 1;
    }
    front.truncate(len);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answer(f: &[ParetoValue], p: u16) -> Option<u16> {
        f.get(f.partition_point(|v| v.progress < p))
            .map(|v| v.quality)
    }

    #[test]
    fn relaxed_front_is_optimistic_and_bounded() {
        let front: Vec<_> = [(10, 100), (20, 95), (30, 60), (40, 58), (50, 10), (60, 0)]
            .into_iter()
            .map(|(p, q)| ParetoValue::new(p, q))
            .collect();
        let mut out = Vec::new();
        assert!(relax_front(&front, 5, 0, Quantization::NONE, &mut out));
        assert_eq!(out.len(), 4);
        for p in 0..=61 {
            let exact = answer(&front, p);
            let relaxed = answer(&out, p);
            match (exact, relaxed) {
                (Some(e), Some(r)) => assert!(r >= e && r - e <= 5),
                (None, None) => {}
                _ => panic!(),
            }
        }
        assert!(!relax_front(&front, 0, 0, Quantization::NONE, &mut out));
        let quant = Quantization {
            progress_bits: 0,
            quality_bits: 4,
        };
        assert!(relax_front(&front, 0, 0, quant, &mut out));
        for w in out.windows(2) {
            assert!(w[0].progress < w[1].progress && w[0].quality > w[1].quality);
        }
        for p in 0..=60 {
            let exact = answer(&front, p).unwrap();
            let quantized = answer(&out, p).unwrap();
            assert!(quantized >= exact && quantized - exact < 16);
        }
    }
}
