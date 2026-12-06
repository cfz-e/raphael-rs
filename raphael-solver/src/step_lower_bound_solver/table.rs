// Added by cfz-e (low-memory branch): see CFZ-E-CHANGES.md
//! Memoization table of the main StepLbSolver.

use std::num::NonZeroU32;

use raphael_sim::Effects;
use rustc_hash::FxHashMap;

use super::state::ReducedState;
use crate::utils::FrontRef;

/// Number of bits of [`Effects`] that are in use. The durability is stored above them.
const EFFECTS_BITS: u32 = 43;

/// Map from [`ReducedState`] to the handle of its solved Pareto front.
pub trait StateTable {
    fn get(&self, state: &ReducedState) -> Option<FrontRef>;
    fn insert(&mut self, state: ReducedState, front: FrontRef);
    fn contains(&self, state: &ReducedState) -> bool {
        self.get(state).is_some()
    }
}

impl StateTable for FxHashMap<ReducedState, FrontRef> {
    fn get(&self, state: &ReducedState) -> Option<FrontRef> {
        FxHashMap::get(self, state).copied()
    }

    fn insert(&mut self, state: ReducedState, front: FrontRef) {
        FxHashMap::insert(self, state, front);
    }

    fn contains(&self, state: &ReducedState) -> bool {
        self.contains_key(state)
    }
}

/// States are grouped by template (all fields except the steps budget). The steps budgets of the
/// solved states of a template are contiguous in practice (each template is solved for about 5 budgets
/// on average), so a template stores one 4-byte handle per budget instead of one hash map entry
/// (16-17 bytes plus up to 2x load-factor slack) per state.
#[derive(Default)]
pub struct StepLbTable {
    /// `slots[0]` is the first budget, `slots[1 + budget - first]` the raw handle (0 = not solved).
    templates: FxHashMap<u64, Box<[u32]>>,
    len: usize,
}

impl StepLbTable {
    fn key(state: &ReducedState) -> u64 {
        let effects = Effects::into_bits({ state.effects });
        assert!(effects >> EFFECTS_BITS == 0, "Effects uses more bits than expected");
        effects | (u64::from({ state.durability }) << EFFECTS_BITS)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn values(&self) -> impl Iterator<Item = FrontRef> + '_ {
        self.templates.values().flat_map(|slots| {
            slots[1..]
                .iter()
                .filter_map(|raw| NonZeroU32::new(*raw).map(FrontRef::from_raw))
        })
    }

    /// Makes room for the given states, so that each template is resized at most once.
    pub fn reserve<'a>(&mut self, states: impl Iterator<Item = &'a ReducedState>) {
        let mut ranges: FxHashMap<u64, (u8, u8)> = FxHashMap::default();
        for state in states {
            let budget = state.steps_budget.get();
            let range = ranges
                .entry(Self::key(state))
                .or_insert((budget, budget));
            range.0 = range.0.min(budget);
            range.1 = range.1.max(budget);
        }
        self.templates.reserve(ranges.len());
        for (key, (min_budget, max_budget)) in ranges {
            let slots = self.templates.entry(key).or_default();
            Self::cover(slots, min_budget, max_budget);
        }
    }

    /// Resizes `slots` (exactly) so that it covers the budgets `min_budget..=max_budget`.
    fn cover(slots: &mut Box<[u32]>, min_budget: u8, max_budget: u8) {
        let (first, last) = if slots.is_empty() {
            (min_budget, max_budget)
        } else {
            let first = slots[0] as u8;
            let last = first + (slots.len() - 2) as u8;
            if first <= min_budget && max_budget <= last {
                return;
            }
            (first.min(min_budget), last.max(max_budget))
        };
        let mut new_slots = vec![0u32; 2 + usize::from(last - first)];
        new_slots[0] = u32::from(first);
        if !slots.is_empty() {
            let offset = 1 + usize::from(slots[0] as u8 - first);
            new_slots[offset..offset + slots.len() - 1].copy_from_slice(&slots[1..]);
        }
        *slots = new_slots.into_boxed_slice();
    }

    #[cfg(test)]
    fn num_templates(&self) -> usize {
        self.templates.len()
    }
}

impl StateTable for StepLbTable {
    fn get(&self, state: &ReducedState) -> Option<FrontRef> {
        let slots = self.templates.get(&Self::key(state))?;
        let index = usize::from(state.steps_budget.get()).checked_sub(slots[0] as usize)? + 1;
        NonZeroU32::new(*slots.get(index)?).map(FrontRef::from_raw)
    }

    fn insert(&mut self, state: ReducedState, front: FrontRef) {
        let budget = state.steps_budget.get();
        let slots = self.templates.entry(Self::key(&state)).or_default();
        Self::cover(slots, budget, budget);
        let slot = &mut slots[1 + usize::from(budget - slots[0] as u8)];
        if *slot == 0 {
            self.len += 1;
        }
        *slot = front.to_raw().get();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use raphael_sim::*;
    use std::num::NonZeroU8;

    fn state(budget: u8, durability: u16) -> ReducedState {
        ReducedState {
            steps_budget: NonZeroU8::new(budget).unwrap(),
            durability,
            effects: Effects::new().with_inner_quiet(3),
        }
    }

    fn front(raw: u32) -> FrontRef {
        FrontRef::from_raw(NonZeroU32::new(raw).unwrap())
    }

    #[test]
    fn insert_and_get() {
        let mut table = StepLbTable::default();
        table.insert(state(5, 10), front(1));
        table.insert(state(3, 10), front(2));
        table.insert(state(9, 10), front(3));
        table.insert(state(9, 20), front(4));
        table.insert(state(9, 20), front(5));
        assert_eq!(table.len(), 4);
        assert_eq!(table.num_templates(), 2);
        assert_eq!(table.get(&state(5, 10)), Some(front(1)));
        assert_eq!(table.get(&state(3, 10)), Some(front(2)));
        assert_eq!(table.get(&state(9, 10)), Some(front(3)));
        assert_eq!(table.get(&state(9, 20)), Some(front(5)));
        assert_eq!(table.get(&state(4, 10)), None);
        assert_eq!(table.get(&state(2, 10)), None);
        assert_eq!(table.get(&state(10, 10)), None);
        assert_eq!(table.get(&state(5, 30)), None);
        table.reserve([state(1, 10), state(12, 10)].iter());
        assert_eq!(table.get(&state(5, 10)), Some(front(1)));
        assert_eq!(table.values().count(), 4);
    }
}
