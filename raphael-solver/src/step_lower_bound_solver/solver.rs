// Modified by cfz-e (low-memory branch): see CFZ-E-CHANGES.md
use std::num::{NonZero, NonZeroU8, NonZeroU32};

use crate::{
    SolverException, SolverSettings,
    actions::{FULL_SEARCH_ACTIONS, use_action_combo},
    macros::internal_error,
    utils::{
        self, FrontArena, FrontArenaWriter, FrontRef, PackedBuffer, PackedFront,
        ParetoFrontBuilder, ParetoValue, compute_iq_quality_lut,
        relax::{Quantization, RelaxParams, relax_front},
    },
};

use raphael_sim::*;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use super::state::ReducedState;
use super::table::{StateTable, StepLbTable};

pub type SolvedStates = FxHashMap<ReducedState, FrontRef>;

#[derive(Default, Debug, Clone, Copy)]
pub struct StepLbSolverStats {
    pub states_on_main: usize,
    pub states_on_shards: usize,
    pub values: usize,
}

#[derive(Clone)]
struct StepLbSolverContext<'alloc> {
    allocator: &'alloc FrontArena,
    settings: SolverSettings,
    interrupt_signal: utils::AtomicFlag,
    iq_quality_lut: [u16; 11],
    largest_progress_increase: u16,
    relax: RelaxParams,
}

impl StepLbSolverContext<'_> {
    /// Quantization of stored fronts (only while compression is active, see `MemoryOptions`).
    fn step_quant(&self) -> Quantization {
        if self.allocator.compressing() {
            self.relax.step_quant
        } else {
            Quantization::NONE
        }
    }
}

pub struct StepLbSolver<'alloc> {
    context: StepLbSolverContext<'alloc>,
    solved_states: StepLbTable,
    num_states_solved_on_shards: usize,
}

pub struct StepLbSolverShard<'main, 'alloc> {
    context: &'main StepLbSolverContext<'alloc>,
    shared_states: &'main StepLbTable,
    local_states: SolvedStates,
    pf_builder: ParetoFrontBuilder,
}

impl<'alloc> StepLbSolver<'alloc> {
    pub fn new(
        mut settings: SolverSettings,
        interrupt_signal: utils::AtomicFlag,
        allocator: &'alloc FrontArena,
    ) -> Self {
        let iq_quality_lut = compute_iq_quality_lut(&settings);
        settings.simulator_settings.adversarial = false;
        ReducedState::optimize_action_mask(&mut settings.simulator_settings);
        Self {
            context: StepLbSolverContext {
                allocator,
                settings,
                interrupt_signal,
                iq_quality_lut,
                largest_progress_increase: utils::maximum_muscle_memory_utilization(
                    &settings.simulator_settings,
                ),
                relax: allocator.options().relax,
            },
            solved_states: StepLbTable::default(),
            num_states_solved_on_shards: 0,
        }
    }

    pub fn create_shard<'main>(&'main self) -> StepLbSolverShard<'main, 'alloc> {
        StepLbSolverShard {
            context: &self.context,
            shared_states: &self.solved_states,
            local_states: SolvedStates::default(),
            pf_builder: ParetoFrontBuilder::new(),
        }
    }

    pub fn extend_solved_states(&mut self, new_solved_states: SolvedStates) {
        let len_before = self.solved_states.len();
        for (state, front) in new_solved_states {
            self.solved_states.insert(state, front);
        }
        let len_after = self.solved_states.len();
        self.num_states_solved_on_shards += len_after - len_before;
    }

    pub fn precompute(&mut self) -> Result<(), SolverException> {
        let initial_state = SimulationState::new(&self.context.settings.simulator_settings);
        self.step_lower_bound(initial_state, 0)?;
        log::debug!(
            "StepLbSolver::precompute: {:?}, arena: {} MiB",
            self.runtime_stats(),
            self.context.allocator.capacity_bytes() >> 20
        );
        Ok(())
    }

    pub fn step_lower_bound(
        &mut self,
        state: SimulationState,
        hint: u8,
    ) -> Result<u8, SolverException> {
        if self.context.interrupt_signal.is_set() {
            return Err(SolverException::Interrupted);
        }
        if !state.effects.quality_actions_allowed()
            && state.quality < self.context.settings.max_quality()
        {
            return Ok(u8::MAX);
        }
        let mut hint = NonZeroU8::try_from(std::cmp::max(hint, 1)).unwrap();
        while self
            .quality_upper_bound(state, hint)?
            .is_none_or(|quality_ub| quality_ub < self.context.settings.max_quality())
        {
            match hint.checked_add(1) {
                Some(new_hint) => hint = new_hint,
                None => return Ok(u8::MAX),
            }
        }
        Ok(hint.get())
    }

    fn quality_upper_bound(
        &mut self,
        mut state: SimulationState,
        step_budget: NonZeroU8,
    ) -> Result<Option<u16>, SolverException> {
        let mut required_progress = self.context.settings.max_progress() - state.progress;
        if state.effects.muscle_memory() != 0 {
            // Assume MuscleMemory can be used to its max potential and remove the effect
            // to reduce the number of states that need to be solved.
            required_progress =
                required_progress.saturating_sub(self.context.largest_progress_increase);
            state.effects.set_muscle_memory(0);
        }
        let reduced_state = ReducedState::from_state(state, step_budget);
        let pareto_front = if let Some(solution) = self.solved_states.get(&reduced_state) {
            solution
        } else {
            solve_state_parallel(reduced_state, &self.context, &mut self.solved_states)?
        };
        let quality_ub = self
            .context
            .allocator
            .find_progress(pareto_front, required_progress)
            .map(|v| state.quality + v.quality);
        Ok(quality_ub)
    }

    pub fn runtime_stats(&self) -> StepLbSolverStats {
        StepLbSolverStats {
            states_on_main: self.solved_states.len() - self.num_states_solved_on_shards,
            states_on_shards: self.num_states_solved_on_shards,
            values: self
                .solved_states
                .values()
                .map(|value| self.context.allocator.len(value))
                .sum(),
        }
    }
}

impl<'main, 'alloc> StepLbSolverShard<'main, 'alloc> {
    pub fn solved_states(self) -> SolvedStates {
        self.local_states
    }

    pub fn step_lower_bound(
        &mut self,
        state: SimulationState,
        hint: u8,
    ) -> Result<u8, SolverException> {
        if self.context.interrupt_signal.is_set() {
            return Err(SolverException::Interrupted);
        }
        if !state.effects.quality_actions_allowed()
            && state.quality < self.context.settings.max_quality()
        {
            return Ok(u8::MAX);
        }
        let mut hint = NonZeroU8::try_from(std::cmp::max(hint, 1)).unwrap();
        while self
            .quality_upper_bound(state, hint)?
            .is_none_or(|quality_ub| quality_ub < self.context.settings.max_quality())
        {
            match hint.checked_add(1) {
                Some(new_hint) => hint = new_hint,
                None => return Ok(u8::MAX),
            }
        }
        Ok(hint.get())
    }

    fn quality_upper_bound(
        &mut self,
        mut state: SimulationState,
        step_budget: NonZeroU8,
    ) -> Result<Option<u16>, SolverException> {
        let mut required_progress = self.context.settings.max_progress() - state.progress;
        if state.effects.muscle_memory() != 0 {
            // Assume MuscleMemory can be used to its max potential and remove the effect
            // to reduce the number of states that need to be solved.
            required_progress =
                required_progress.saturating_sub(self.context.largest_progress_increase);
            state.effects.set_muscle_memory(0);
        }
        let reduced_state = ReducedState::from_state(state, step_budget);
        let pareto_front = if let Some(solution) = self.shared_states.get(&reduced_state) {
            solution
        } else if let Some(solution) = self.local_states.get(&reduced_state).copied() {
            solution
        } else {
            solve_state_sequential(
                reduced_state,
                self.context,
                self.shared_states,
                &mut self.local_states,
                &mut self.pf_builder,
            )?
        };
        let quality_ub = self
            .context
            .allocator
            .find_progress(pareto_front, required_progress)
            .map(|value| state.quality.saturating_add(value.quality));
        Ok(quality_ub)
    }
}

fn discover_unsolved_states(
    seed_state: ReducedState,
    settings: &SolverSettings,
    has_solution: impl Fn(ReducedState) -> bool,
) -> Vec<ReducedState> {
    let mut unsolved_states = vec![seed_state];
    let mut unique_check = FxHashSet::default();
    let mut idx = 0;
    while idx < unsolved_states.len() {
        let parent = unsolved_states[idx];
        let full_parent = parent.to_state();
        for action in FULL_SEARCH_ACTIONS {
            if let Ok(step_budget) =
                NonZero::try_from(parent.steps_budget.get().saturating_sub(action.steps()))
                && let Ok(full_child) = use_action_combo(settings, full_parent, action)
                && !full_child.is_final(&settings.simulator_settings)
            {
                let child = ReducedState::from_state(full_child, step_budget);
                if !unique_check.contains(&child) && !has_solution(child) {
                    unsolved_states.push(child);
                    unique_check.insert(child);
                }
            }
        }
        idx += 1;
    }
    unsolved_states
}

/// Sharded hash set for parallel deduplication of discovered states.
struct ShardedStateSet {
    shards: Vec<std::sync::Mutex<FxHashSet<ReducedState>>>,
}

impl ShardedStateSet {
    /// Must be a power of two.
    const NUM_SHARDS: usize = 256;

    fn new() -> Self {
        Self {
            shards: (0..Self::NUM_SHARDS)
                .map(|_| std::sync::Mutex::new(FxHashSet::default()))
                .collect(),
        }
    }

    /// Returns `true` if the state was not yet in the set.
    fn insert(&self, state: ReducedState) -> bool {
        use std::hash::{BuildHasher, Hasher};
        let mut hasher = rustc_hash::FxBuildHasher.build_hasher();
        std::hash::Hash::hash(&state, &mut hasher);
        // Need to remix the hash to avoid bucket collisions in the inner hash sets.
        let remixed = hasher.finish().wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let shard = (remixed >> (64 - Self::NUM_SHARDS.trailing_zeros())) as usize;
        self.shards[shard].lock().unwrap().insert(state)
    }
}

/// Returns the unsolved states grouped by steps budget, in ascending steps-budget order.
fn discover_unsolved_states_parallel(
    seed_state: ReducedState,
    settings: &SolverSettings,
    has_solution: impl Fn(ReducedState) -> bool + Sync,
) -> Vec<Vec<ReducedState>> {
    let max_budget = usize::from(seed_state.steps_budget.get());
    let mut pending: Vec<Vec<ReducedState>> = vec![Vec::new(); max_budget + 1];
    let mut layers: Vec<Vec<ReducedState>> = Vec::new();
    let discovered = ShardedStateSet::new();
    if has_solution(seed_state) {
        return Vec::new();
    }
    pending[max_budget].push(seed_state);
    for budget in (1..=max_budget).rev() {
        let mut layer = std::mem::take(&mut pending[budget]);
        if layer.is_empty() {
            continue;
        }
        // Make the order of states within a layer independent of thread scheduling.
        layer.par_sort_unstable_by_key(|state| (state.durability, state.effects));
        let has_solution = &has_solution;
        let discovered = &discovered;
        let children: Vec<ReducedState> = layer
            .par_iter()
            .with_min_len(64)
            .flat_map_iter(|parent| {
                let full_parent = parent.to_state();
                let parent_budget = parent.steps_budget;
                FULL_SEARCH_ACTIONS.into_iter().filter_map(move |action| {
                    let step_budget =
                        NonZero::try_from(parent_budget.get().saturating_sub(action.steps()))
                            .ok()?;
                    let full_child = use_action_combo(settings, full_parent, action).ok()?;
                    if full_child.is_final(&settings.simulator_settings) {
                        return None;
                    }
                    let child = ReducedState::from_state(full_child, step_budget);
                    (!has_solution(child) && discovered.insert(child)).then_some(child)
                })
            })
            .collect();
        for child in children {
            pending[usize::from(child.steps_budget.get())].push(child);
        }
        layer.shrink_to_fit();
        layers.push(layer);
    }
    layers.reverse();
    layers
}

/// Exact fronts of the most recently solved step budgets, kept while a solve call is running so that
/// relaxation errors of stored fronts do not accumulate from child to parent.
///
/// While a front is in the window, its memoization table entry holds a tagged handle
/// (bit 31 set, see `tag`) that points into the window instead of the arena.
/// When a budget leaves the window, its fronts are relaxed, stored in the arena and the entries updated.
/// All budgets are flushed before a solve call returns, so tagged handles are never visible outside.
#[derive(Default)]
struct StepExactWindow {
    /// At most `DEPTH + 1` consecutive budgets, oldest first.
    levels: std::collections::VecDeque<StepExactLevel>,
}

struct StepExactLevel {
    budget: u8,
    fronts: PackedBuffer,
    states: Vec<ReducedState>,
}

const TAG_BIT: u32 = 1 << 31;
const TAG_SLOT_SHIFT: u32 = 29;
const TAG_OFFSET_MASK: u32 = (1 << TAG_SLOT_SHIFT) - 1;

impl StepExactWindow {
    /// Child states have a step budget at most this much lower than their parent.
    const DEPTH: u8 = 3;

    fn tag(budget: u8, offset: u32) -> FrontRef {
        assert!(offset <= TAG_OFFSET_MASK, "StepExactWindow level too large");
        let slot = u32::from(budget % (Self::DEPTH + 1));
        FrontRef::from_raw(NonZeroU32::new(TAG_BIT | (slot << TAG_SLOT_SHIFT) | offset).unwrap())
    }

    /// Resolves a handle from the memoization table.
    fn resolve<'a>(&'a self, arena: &'a FrontArena, front: FrontRef) -> PackedFront<'a> {
        let raw = front.to_raw().get();
        if raw & TAG_BIT == 0 {
            return arena.get(front);
        }
        let slot = ((raw & !TAG_BIT) >> TAG_SLOT_SHIFT) as u8;
        let level = self
            .levels
            .iter()
            .find(|level| level.budget % (Self::DEPTH + 1) == slot)
            .expect("tagged handle without window level");
        level.fronts.get(raw & TAG_OFFSET_MASK)
    }

    /// Starts the given budget (budgets must be non-decreasing).
    /// Levels that are no longer needed are relaxed and written to `allocator` / `solved_states`.
    fn begin_budget(
        &mut self,
        budget: u8,
        context: &StepLbSolverContext,
        allocator: &mut FrontArenaWriter,
        solved_states: &mut impl StateTable,
    ) -> Result<(), SolverException> {
        // `budget - oldest.budget` instead of `oldest.budget + DEPTH`: budgets go up to u8::MAX
        // (`step_lower_bound` raises the hint to 255 when max Quality is unreachable), and the sum
        // would overflow there.
        while let Some(oldest) = self.levels.front()
            && budget.saturating_sub(oldest.budget) > Self::DEPTH
        {
            let level = self.levels.pop_front().unwrap();
            Self::flush_level(level, context, allocator, solved_states)?;
        }
        if self.levels.back().is_none_or(|level| level.budget != budget) {
            self.levels.push_back(StepExactLevel {
                budget,
                fronts: PackedBuffer::default(),
                states: Vec::new(),
            });
        }
        Ok(())
    }

    fn flush(
        &mut self,
        context: &StepLbSolverContext,
        allocator: &mut FrontArenaWriter,
        solved_states: &mut impl StateTable,
    ) -> Result<(), SolverException> {
        while let Some(level) = self.levels.pop_front() {
            Self::flush_level(level, context, allocator, solved_states)?;
        }
        Ok(())
    }

    fn flush_level(
        level: StepExactLevel,
        context: &StepLbSolverContext,
        allocator: &mut FrontArenaWriter,
        solved_states: &mut impl StateTable,
    ) -> Result<(), SolverException> {
        let mut exact = Vec::new();
        let mut relaxed = Vec::new();
        for state in level.states {
            let entry = solved_states.get(&state).unwrap();
            exact.clear();
            level
                .fronts
                .get(entry.to_raw().get() & TAG_OFFSET_MASK)
                .extend_with_offset(ParetoValue::default(), &mut exact);
            relax_front(
                &exact,
                context.relax.step_eps_quality,
                context.relax.step_eps_progress,
                context.step_quant(),
                &mut relaxed,
            );
            solved_states.insert(state, store_front(&relaxed, context, allocator, state)?);
        }
        Ok(())
    }
}

fn store_front(
    values: &[ParetoValue],
    context: &StepLbSolverContext,
    allocator: &mut FrontArenaWriter,
    state: ReducedState,
) -> Result<FrontRef, SolverException> {
    allocator.alloc(values).ok_or_else(|| {
        internal_error!(
            "Solver produced empty Pareto front.",
            context.settings,
            state
        )
    })
}

/// Result of solving one state: either stored in the arena, or (if relaxing it changes it) an exact
/// front that must be kept in the window, given as an offset into a `PackedBuffer`.
enum NewSolution {
    Stored(FrontRef),
    Exact(u32),
}

/// Solves `state` (whose children must already be solved). The front is stored directly if relaxing
/// it doesn't change anything, otherwise the exact front is appended to `exact_fronts`.
fn solve_and_store<'a>(
    state: ReducedState,
    context: &StepLbSolverContext<'a>,
    pf_builder: &mut ParetoFrontBuilder,
    get_solution: impl Fn(ReducedState) -> Option<PackedFront<'a>>,
    allocator: &mut FrontArenaWriter,
    relax_buffer: &mut Vec<ParetoValue>,
    exact_fronts: &mut PackedBuffer,
) -> Result<NewSolution, SolverException> {
    let exact = construct_solution(state, context, pf_builder, get_solution)?;
    if exact.is_empty() {
        return Err(internal_error!(
            "Solver produced empty Pareto front.",
            context.settings,
            state
        ));
    }
    if relax_front(
        exact,
        context.relax.step_eps_quality,
        context.relax.step_eps_progress,
        context.step_quant(),
        relax_buffer,
    ) {
        Ok(NewSolution::Exact(exact_fronts.push(exact)))
    } else {
        Ok(NewSolution::Stored(store_front(exact, context, allocator, state)?))
    }
}

fn construct_solution<'a, 'b>(
    state: ReducedState,
    context: &StepLbSolverContext<'a>,
    pf_builder: &'b mut ParetoFrontBuilder,
    get_solution: impl Fn(ReducedState) -> Option<PackedFront<'a>>,
) -> Result<&'b [ParetoValue], SolverException> {
    let min_quality = context.iq_quality_lut[usize::from({ state.effects }.inner_quiet())];
    let cutoff = ParetoValue::new(
        context.settings.max_progress(),
        context.settings.max_quality().saturating_sub(min_quality),
    );
    pf_builder.initialize_with_cutoff(cutoff);
    for action in FULL_SEARCH_ACTIONS {
        if state.steps_budget.get() < action.steps() {
            continue;
        }
        let new_step_budget = state.steps_budget.get() - action.steps();
        if let Ok(child_state) = use_action_combo(&context.settings, state.to_state(), action) {
            let action_value = ParetoValue::new(child_state.progress, child_state.quality);
            if let Ok(new_step_budget) = NonZeroU8::try_from(new_step_budget)
                && !child_state.is_final(&context.settings.simulator_settings)
            {
                let child_state = ReducedState::from_state(child_state, new_step_budget);
                if let Some(pareto_front) = get_solution(child_state) {
                    pf_builder.push_packed(pareto_front, action_value);
                } else {
                    return Err(internal_error!(
                        "Required child state does not exist.",
                        context.settings,
                        action,
                        state,
                        child_state
                    ));
                }
            } else if action_value.progress != 0 {
                pf_builder.push(action_value);
            }
        }
    }
    Ok(pf_builder.result_as_slice())
}

fn solve_state_sequential<'alloc>(
    seed_state: ReducedState,
    context: &StepLbSolverContext<'alloc>,
    shared_states: &StepLbTable,
    local_states: &mut SolvedStates,
    pf_builder: &mut ParetoFrontBuilder,
) -> Result<FrontRef, SolverException> {
    let mut unsolved_states = {
        let has_solution =
            |state| shared_states.contains(&state) || local_states.contains_key(&state);
        discover_unsolved_states(seed_state, &context.settings, has_solution)
    };
    unsolved_states.sort_unstable_by_key(|state| state.steps_budget);
    let mut allocator = context.allocator.writer();
    let mut window = StepExactWindow::default();
    let mut relax_buffer = Vec::new();
    for state in unsolved_states {
        window.begin_budget(
            state.steps_budget.get(),
            context,
            &mut allocator,
            local_states,
        )?;
        let mut exact_fronts = PackedBuffer::default();
        let solution = {
            let window = &window;
            let local_states = &*local_states;
            let get_solution = |state| {
                // Shared states are never tagged.
                shared_states
                    .get(&state)
                    .map(|front| context.allocator.get(front))
                    .or_else(|| {
                        local_states
                            .get(&state)
                            .map(|front| window.resolve(context.allocator, *front))
                    })
            };
            solve_and_store(
                state,
                context,
                pf_builder,
                get_solution,
                &mut allocator,
                &mut relax_buffer,
                &mut exact_fronts,
            )?
        };
        let solution = match solution {
            NewSolution::Stored(front) => front,
            NewSolution::Exact(offset) => {
                let level = window.levels.back_mut().unwrap();
                let offset = offset + level.fronts.append(exact_fronts);
                level.states.push(state);
                StepExactWindow::tag(level.budget, offset)
            }
        };
        local_states.insert(state, solution);
    }
    window.flush(context, &mut allocator, local_states)?;
    local_states.get(&seed_state).copied().ok_or_else(|| {
        internal_error!(
            "State not found in memoization table after solving.",
            context.settings,
            seed_state
        )
    })
}

/// Expected memory per solved state without compression (front + table entry), used to switch on
/// compression before the StepLb tables are built (measured: 60-70 bytes on Cosmic Exploration recipes).
const EXPECTED_BYTES_PER_STATE: usize = 64;

/// Per-thread results of solving one layer in parallel.
struct LayerChunk<'alloc> {
    pf_builder: ParetoFrontBuilder,
    allocator: FrontArenaWriter<'alloc>,
    relax_buffer: Vec<ParetoValue>,
    exact_fronts: PackedBuffer,
    solutions: Vec<(ReducedState, NewSolution)>,
}

fn solve_state_parallel<'alloc>(
    seed_state: ReducedState,
    context: &StepLbSolverContext<'alloc>,
    solved_states: &mut StepLbTable,
) -> Result<FrontRef, SolverException> {
    let unsolved_states = {
        let has_solution = |state| solved_states.contains(&state);
        discover_unsolved_states_parallel(seed_state, &context.settings, has_solution)
    };
    solved_states.reserve(unsolved_states.iter().flatten());
    let mut allocator = context.allocator.writer();
    let mut window = StepExactWindow::default();
    let mut remaining_states: usize = unsolved_states.iter().map(Vec::len).sum();
    log::debug!(
        "StepLbSolver: solving {} states for budget {}, memory {} MiB",
        remaining_states,
        { seed_state.steps_budget },
        context.allocator.memory_usage() >> 20
    );
    // Each layer contains all unsolved states of one steps budget.
    // Layers are dropped as soon as they are solved to reduce peak memory usage.
    for current_batch in unsolved_states {
        // Switch on compression early if the remaining states would exceed the memory budget.
        context
            .allocator
            .check_memory_with(remaining_states * EXPECTED_BYTES_PER_STATE);
        remaining_states -= current_batch.len();
        let Some(first) = current_batch.first() else {
            continue;
        };
        let budget = first.steps_budget.get();
        window.begin_budget(budget, context, &mut allocator, solved_states)?;
        let chunks = {
            let window = &window;
            let solved_states = &*solved_states;
            let get_solution = |state| {
                solved_states
                    .get(&state)
                    .map(|front| window.resolve(context.allocator, front))
            };
            current_batch
                .par_iter()
                .try_fold(
                    || LayerChunk {
                        pf_builder: ParetoFrontBuilder::new(),
                        allocator: context.allocator.writer(),
                        relax_buffer: Vec::new(),
                        exact_fronts: PackedBuffer::default(),
                        solutions: Vec::new(),
                    },
                    |mut chunk, state| -> Result<_, SolverException> {
                        let solution = solve_and_store(
                            *state,
                            context,
                            &mut chunk.pf_builder,
                            get_solution,
                            &mut chunk.allocator,
                            &mut chunk.relax_buffer,
                            &mut chunk.exact_fronts,
                        )?;
                        chunk.solutions.push((*state, solution));
                        Ok(chunk)
                    },
                )
                .collect::<Result<Vec<_>, SolverException>>()?
        };
        drop(current_batch);
        let level = window.levels.back_mut().unwrap();
        for chunk in chunks {
            let base = level.fronts.append(chunk.exact_fronts);
            for (state, solution) in chunk.solutions {
                let front = match solution {
                    NewSolution::Stored(front) => front,
                    NewSolution::Exact(offset) => {
                        level.states.push(state);
                        StepExactWindow::tag(budget, base + offset)
                    }
                };
                solved_states.insert(state, front);
            }
        }
    }
    window.flush(context, &mut allocator, solved_states)?;
    solved_states.get(&seed_state).ok_or_else(|| {
        internal_error!(
            "State not found in memoization table after solving.",
            context.settings,
            seed_state
        )
    })
}

#[cfg(test)]
mod window_tests {
    use super::*;

    /// Budgets go up to u8::MAX; the window must not overflow when checking which levels to flush.
    #[test]
    fn begin_budget_near_u8_max() {
        let simulator_settings = Settings {
            max_progress: 21,
            max_quality: 130,
            max_durability: 60,
            max_cp: 180,
            base_progress: 9,
            base_quality: 38,
            job_level: 5,
            allowed_actions: ActionMask::regular(),
            adversarial: false,
            backload_progress: false,
            stellar_steady_hand_charges: 0,
        };
        let settings = SolverSettings {
            simulator_settings,
            allow_non_max_quality_solutions: false,
        };
        let allocator = FrontArena::new();
        let solver = StepLbSolver::new(settings, utils::AtomicFlag::default(), &allocator);
        let mut writer = allocator.writer();
        let mut table = StepLbTable::default();
        let mut window = StepExactWindow::default();
        // A solve call whose lowest unsolved budget is 253: `253 + DEPTH` would overflow.
        for budget in 253..=u8::MAX {
            window
                .begin_budget(budget, &solver.context, &mut writer, &mut table)
                .unwrap();
        }
        let budgets: Vec<u8> = window.levels.iter().map(|level| level.budget).collect();
        assert_eq!(budgets, [253, 254, 255]);
    }
}
