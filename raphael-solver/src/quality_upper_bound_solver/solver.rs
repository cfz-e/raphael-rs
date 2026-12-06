// Modified by cfz-e (low-memory branch): see CFZ-E-CHANGES.md
use crate::{
    SolverException, SolverSettings,
    actions::FULL_SEARCH_ACTIONS,
    macros::internal_error,
    utils::{
        self, FrontArena, FrontArenaWriter, FrontRef, PackedFront,
        ParetoFrontBuilder, ParetoValue,
        relax::{Quantization, RelaxParams, relax_front},
    },
};

use raphael_sim::*;
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};
use rustc_hash::FxHashMap;

use super::state::ReducedState;

pub type SolvedStates = FxHashMap<ReducedState, FrontRef>;

#[derive(Default, Debug, Clone, Copy)]
pub struct QualityUbSolverStats {
    pub states_on_main: usize,
    pub states_on_shards: usize,
    pub values: usize,
}

#[derive(Clone)]
struct QualityUbSolverContext<'alloc> {
    allocator: &'alloc FrontArena,
    settings: SolverSettings,
    interrupt_signal: utils::AtomicFlag,
    iq_quality_lut: [u16; 11],
    durability_cost: u16,
    largest_progress_increase: u16,
    relax: RelaxParams,
}

#[derive(Debug, Clone, Default)]
struct TemplateRecord {
    /// Dense index of the template, used by the precompute exact-front window.
    id: u32,
    /// Indexed by `(cp - min_solved_cp) / 2`
    slots: Vec<Option<FrontRef>>,
    /// Minimum CP at which the template reaches max Progress and max Quality,
    /// or `None` if it never does.
    required_cp_for_max: Option<u16>,
}

pub struct QualityUbSolver<'alloc> {
    context: QualityUbSolverContext<'alloc>,
    templates: FxHashMap<TemplateData, TemplateRecord>,
    stats: QualityUbSolverStats,
}

pub struct QualityUbSolverShard<'main, 'alloc> {
    context: &'main QualityUbSolverContext<'alloc>,
    templates: &'main FxHashMap<TemplateData, TemplateRecord>,
    local_states: SolvedStates,
}

impl<'alloc> QualityUbSolver<'alloc> {
    pub fn new(
        mut settings: SolverSettings,
        interrupt_signal: utils::AtomicFlag,
        allocator: &'alloc FrontArena,
    ) -> Self {
        let durability_cost = durability_cost(&settings.simulator_settings);
        settings.simulator_settings.max_cp = {
            let initial_state = SimulationState::new(&settings.simulator_settings);
            ReducedState::from_state(initial_state, &settings, durability_cost).cp
        };
        Self {
            context: QualityUbSolverContext {
                allocator,
                settings,
                interrupt_signal,
                iq_quality_lut: utils::compute_iq_quality_lut(&settings),
                durability_cost,
                largest_progress_increase: utils::maximum_muscle_memory_utilization(
                    &settings.simulator_settings,
                ),
                relax: allocator.options().relax,
            },
            templates: FxHashMap::default(),
            stats: QualityUbSolverStats::default(),
        }
    }

    /// Re-stores all stored fronts with quantization (see `MemoryOptions`), one arena chunk at a
    /// time, so that the memory needs at most a few extra chunks while compacting.
    /// `chunks` must be the chunks that contain only fronts of this solver (see `FrontArena::seal`).
    pub fn compact_stored_fronts(&mut self, chunks: &[u32]) {
        let arena = self.context.allocator;
        let quant = self.context.relax.qub_quant;
        if quant == Quantization::NONE {
            return;
        }
        let mut writer = arena.exclusive_writer();
        let mut values = Vec::new();
        let mut quantized = Vec::new();
        for &chunk in chunks {
            for record in self.templates.values_mut() {
                for slot in record.slots.iter_mut() {
                    let Some(front) = *slot else {
                        continue;
                    };
                    if front.chunk() != chunk {
                        continue;
                    }
                    values.clear();
                    arena
                        .get(front)
                        .extend_with_offset(ParetoValue::default(), &mut values);
                    let stored = if relax_front(&values, 0, 0, quant, &mut quantized) {
                        &quantized
                    } else {
                        &values
                    };
                    *slot = writer.alloc(stored);
                }
            }
            // All fronts of the chunk were moved, its memory is reused by the next chunks.
            arena.recycle_chunk(chunk);
        }
        log::debug!(
            "QualityUbSolver::compact_stored_fronts: {} chunks, arena: {} MiB",
            chunks.len(),
            arena.capacity_bytes() >> 20
        );
    }

    pub fn extend_solved_states(&mut self, new_solved_states: SolvedStates) {
        let min_solved_cp = self.min_solved_cp();
        for (state, pareto_front) in new_solved_states {
            let key = TemplateData::new(state.effects, state.compressed_unreliable_quality);
            let slots = &mut self.templates.entry(key).or_default().slots;
            let index = usize::from((state.cp - min_solved_cp) / 2);
            if slots.len() <= index {
                // Exact growth: slot vectors are long-lived, doubling would waste up to half of them.
                slots.reserve_exact(index + 1 - slots.len());
                slots.resize_with(index + 1, Default::default);
            }
            if slots[index].is_none() {
                slots[index] = Some(pareto_front);
                self.stats.states_on_shards += 1;
                self.stats.values += self.context.allocator.len(pareto_front);
            }
        }
    }

    pub fn create_shard<'main>(&'main self) -> QualityUbSolverShard<'main, 'alloc> {
        QualityUbSolverShard {
            context: &self.context,
            templates: &self.templates,
            local_states: SolvedStates::default(),
        }
    }

    fn generate_precompute_templates(&self) -> Box<[Template]> {
        let mut templates = rustc_hash::FxHashMap::<TemplateData, u16>::default();
        let mut heap = std::collections::BinaryHeap::<Template>::default();

        let seed_template = {
            let seed_effects = Effects::initial(&self.context.settings.simulator_settings)
                .with_special_quality_state(SpecialQualityState::Normal)
                .with_trained_perfection_available(false)
                .with_combo(Combo::None);
            Template::new(
                self.context.settings.max_cp(),
                TemplateData::new(seed_effects, 0),
            )
        };
        heap.push(seed_template);

        while let Some(template) = heap.pop() {
            let entry = templates.entry(template.data).or_default();
            if template.max_instantiated_cp > *entry {
                *entry = template.max_instantiated_cp;
                let state = template.instantiate(template.max_instantiated_cp).unwrap();
                for action in FULL_SEARCH_ACTIONS {
                    if let Some((new_state, _, _)) = state.use_action(
                        action,
                        &self.context.settings,
                        self.context.durability_cost,
                        self.context.largest_progress_increase,
                    ) {
                        let new_template_data = TemplateData {
                            effects: new_state.effects,
                            compressed_unreliable_quality: new_state.compressed_unreliable_quality,
                        };
                        let new_template = Template::new(
                            new_state.cp,
                            TemplateData::new(
                                new_state.effects,
                                new_state.compressed_unreliable_quality,
                            ),
                        );
                        let new_entry = templates.entry(new_template_data).or_default();
                        if new_template.max_instantiated_cp > *new_entry {
                            heap.push(new_template);
                        }
                    }
                }
            }
        }

        templates
            .into_iter()
            .map(|(template_data, max_cp)| Template::new(max_cp, template_data))
            .collect()
    }

    fn min_solved_cp(&self) -> u16 {
        2 * self.context.durability_cost
    }

    pub fn precompute(&mut self) -> Result<(), SolverException> {
        let min_solved_cp = self.min_solved_cp();
        let all_templates = self.generate_precompute_templates();

        self.templates = all_templates
            .iter()
            .enumerate()
            .map(|(id, template)| {
                let num_slots = 1 + template
                    .max_instantiated_cp
                    .saturating_sub(min_solved_cp)
                    .div_ceil(2);
                let record = TemplateRecord {
                    id: id as u32,
                    slots: vec![None; usize::from(num_slots)],
                    required_cp_for_max: None,
                };
                (template.data, record)
            })
            .collect();

        let mut allocator = self.context.allocator.writer();
        let eps_q = self
            .context
            .relax
            .qub_eps_quality(self.context.settings.max_quality());
        let eps_p = self.context.relax.qub_eps_progress;
        // Quantization is only applied while compression is active (see `MemoryOptions`).
        let compression_possible = self.context.allocator.options().compress_threshold != usize::MAX;
        let relax_on = eps_q != 0
            || eps_p != 0
            || (compression_possible && self.context.relax.qub_quant != Quantization::NONE);
        let mut relax_buffer = Vec::new();

        // Fronts of "transient" templates (see `is_transient`) are only kept while they can still be
        // needed as child states by the precompute, i.e. while their CP is within the transient window
        // of the CP currently being computed. Afterwards their slots are cleared and their memory is
        // reused. The search computes cleared states on demand (`QualityUbSolverShard::solve_state`).
        let mut transient = TransientFronts::new(
            self.transient_window(&all_templates),
            self.context.allocator.exclusive_writer(),
        );
        // With relaxation, the exact (unpacked) fronts of the most recent CP levels are kept in a
        // window: parents are computed from them, so relaxation errors of stored fronts do not
        // accumulate (and reading them is faster than decoding stored fronts). The window covers the
        // transient window, so that relaxed transient fronts never need to be stored.
        let mut window = ExactWindow::new(
            all_templates.len(),
            if relax_on {
                std::cmp::max(
                    self.context.relax.qub_exact_window,
                    transient.window.unwrap_or(0),
                )
            } else {
                0
            },
        );
        // States are computed in order of less CP to more CP.
        // States currently being computed assume that child states have already been computed.
        // This is the reason why states with HeartAndSoul and QuickInnovation available must be computed separately.
        // HeartAndSoul enables the use of TricksOfTrade, which restores CP.
        // QuickInnovation requires no CP (and no durability, so durability cost in terms of CP is 0).
        for (heart_and_soul, quick_innovation) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            for stellar_steady_hand in 0..3 {
                let mut templates: Vec<_> = all_templates
                    .iter()
                    .filter(|template| {
                        template.data.effects.heart_and_soul_available() == heart_and_soul
                            && template.data.effects.quick_innovation_available()
                                == quick_innovation
                            && template.data.effects.stellar_steady_hand_charges()
                                == stellar_steady_hand
                    })
                    .copied()
                    .collect();
                // 2 * durability_cost is the minimum CP a state must have to not be considered "final".
                // See `ReducedState::is_final` for details.
                for cp in (min_solved_cp..=self.context.settings.max_cp()).step_by(2) {
                    if self.context.interrupt_signal.is_set() {
                        return Err(SolverException::Interrupted);
                    }
                    let compressing = self.context.allocator.check_memory();
                    let quant = if compressing {
                        self.context.relax.qub_quant
                    } else {
                        Quantization::NONE
                    };
                    transient.active = compressing;
                    transient.begin_level(self, cp);
                    let solved_states = templates
                        .par_iter_mut()
                        .filter_map(|template| {
                            template.instantiate(cp).map(|state| (template, state))
                        })
                        .map_init(
                            ParetoFrontBuilder::new,
                            |pf_builder, (template, state)| -> Result<_, SolverException> {
                                let pareto_front =
                                    self.solve_precompute_state(pf_builder, state, &window)?;
                                let template_is_maximal = {
                                    // A template is "maximal" if there is no benefit of solving it with higher CP
                                    let required_progress = self.context.settings.max_progress();
                                    let required_quality =
                                        self.context.settings.max_quality().saturating_sub(
                                            self.context.iq_quality_lut
                                                [usize::from({ state.effects }.inner_quiet())],
                                        );
                                    pareto_front[0].progress >= required_progress
                                        && pareto_front[0].quality >= required_quality
                                };
                                if template_is_maximal {
                                    template.required_cp_for_max_progress_and_quality = Some(cp);
                                }
                                Ok((template.data, pareto_front, template_is_maximal))
                            },
                        )
                        .collect::<Result<Vec<_>, SolverException>>()?;
                    self.stats.states_on_main += solved_states.len();
                    if window.is_enabled() {
                        let num_values = solved_states.iter().map(|(_, front, _)| front.len()).sum();
                        if let Some(evicted) = window.begin_level(cp, num_values, solved_states.len())
                        {
                            self.store_window_level(
                                &evicted,
                                Some(cp),
                                &mut transient,
                                &mut allocator,
                                &mut relax_buffer,
                            )?;
                        }
                    }
                    // If relaxing changes a front, the relaxed front is stored when the level leaves
                    // the window (parents in the window use the exact front). Other fronts are stored
                    // right away.
                    for (template_data, front, is_maximal) in &solved_states {
                        let relaxed =
                            relax_on && relax_front(front, eps_q, eps_p, quant, &mut relax_buffer);
                        let deferred = relaxed && window.is_enabled();
                        if !deferred {
                            let stored = if relaxed { &relax_buffer } else { front };
                            transient.store(
                                self,
                                *template_data,
                                cp,
                                stored,
                                *is_maximal,
                                &mut allocator,
                            )?;
                        }
                        if window.is_enabled() {
                            let id = self.templates[template_data].id;
                            window.insert(id, *template_data, front, *is_maximal, deferred);
                        }
                    }
                }
                while let Some(level) = window.pop_oldest() {
                    // Transient fronts are not needed anymore if this is the only pass.
                    self.store_window_level(
                        &level,
                        None,
                        &mut transient,
                        &mut allocator,
                        &mut relax_buffer,
                    )?;
                }
                for template in templates {
                    if let Some(required_cp) = template.required_cp_for_max_progress_and_quality {
                        self.templates
                            .get_mut(&template.data)
                            .unwrap()
                            .required_cp_for_max = Some(required_cp);
                    }
                }
            }
        }
        let transient_window = transient.window;
        // The remaining transient fronts are dropped as well. Their memory is reused by the
        // fronts that the search computes on demand.
        transient.finish(self);
        log::debug!(
            "QualityUbSolver::precompute: {:?}, arena: {} MiB, transient window: {:?}",
            self.stats,
            self.context.allocator.capacity_bytes() >> 20,
            transient_window
        );
        Ok(())
    }

    /// Relaxes and stores the exact fronts of a level that left the window. `current_cp` is the CP
    /// level being computed, or `None` if no more precompute levels need the fronts.
    fn store_window_level(
        &mut self,
        level: &ExactLevel,
        current_cp: Option<u16>,
        transient: &mut TransientFronts<'alloc>,
        allocator: &mut FrontArenaWriter<'alloc>,
        relax_buffer: &mut Vec<ParetoValue>,
    ) -> Result<(), SolverException> {
        let eps_q = self
            .context
            .relax
            .qub_eps_quality(self.context.settings.max_quality());
        let quant = if self.context.allocator.compressing() {
            self.context.relax.qub_quant
        } else {
            Quantization::NONE
        };
        for entry in &level.entries {
            if !entry.deferred {
                continue;
            }
            let (template_data, is_maximal) = (entry.template_data, entry.is_maximal);
            relax_front(
                level.front(entry),
                eps_q,
                self.context.relax.qub_eps_progress,
                quant,
                relax_buffer,
            );
            if transient.is_transient(template_data, relax_buffer.len(), is_maximal)
                && current_cp.is_none_or(|cp| transient.is_expired(level.cp, cp))
            {
                // Would be dropped right away.
                continue;
            }
            transient.store(
                self,
                template_data,
                level.cp,
                relax_buffer,
                is_maximal,
                allocator,
            )?;
        }
        Ok(())
    }

    fn store_front(
        &mut self,
        template_data: TemplateData,
        cp: u16,
        values: &[ParetoValue],
        allocator: &mut FrontArenaWriter<'alloc>,
    ) -> Result<FrontRef, SolverException> {
        let front = allocator.alloc(values).ok_or_else(|| {
            internal_error!(
                "QualityUbSolver::precompute produced empty Pareto front.",
                self.context.settings
            )
        })?;
        let index = usize::from((cp - self.min_solved_cp()) / 2);
        let slots = &mut self.templates.get_mut(&template_data).unwrap().slots;
        slots[index] = Some(front);
        self.stats.values += values.len();
        Ok(front)
    }

    /// Returns the largest CP difference between a precompute state and the child states it
    /// looks up (plus a margin), or `None` if transient fronts must not be dropped.
    fn transient_window(&self, all_templates: &[Template]) -> Option<u16> {
        let options = self.context.allocator.options();
        if !options.transient_fronts || options.compress_threshold == usize::MAX {
            return None;
        }
        // Templates of different groups (HeartAndSoul, QuickInnovation, StellarSteadyHand) are
        // computed in separate passes over the whole CP range, so a later pass can need any state
        // of an earlier pass. Only drop fronts if there is a single group.
        let mut groups = all_templates.iter().map(|template| {
            let effects = template.data.effects;
            (
                effects.heart_and_soul_available(),
                effects.quick_innovation_available(),
                effects.stellar_steady_hand_charges(),
            )
        });
        let first_group = groups.next()?;
        if groups.any(|group| group != first_group) {
            return None;
        }
        let mut max_cp_drop = 0;
        for template in all_templates {
            let cp = template.max_instantiated_cp;
            let state = template.instantiate(cp)?;
            for action in FULL_SEARCH_ACTIONS {
                if let Some((child, _, _)) = state.use_action(
                    action,
                    &self.context.settings,
                    self.context.durability_cost,
                    self.context.largest_progress_increase,
                ) {
                    max_cp_drop = std::cmp::max(max_cp_drop, cp.saturating_sub(child.cp));
                }
            }
        }
        Some(max_cp_drop + 4)
    }

    /// Exact front of a child state during precompute: from the window if it is still there,
    /// otherwise the stored (possibly relaxed) front.
    fn lookup_precompute<'a>(
        &'a self,
        state: &ReducedState,
        window: &'a ExactWindow,
    ) -> Option<ChildFront<'a>> {
        let data = TemplateData::new(state.effects, state.compressed_unreliable_quality);
        let record = self.templates.get(&data)?;
        if let Some(front) = window.get(record.id, state.cp) {
            return Some(ChildFront::Exact(front));
        }
        let index = usize::from(state.cp.checked_sub(self.min_solved_cp())? / 2);
        let front = (*record.slots.get(index)?)?;
        Some(ChildFront::Stored(self.context.allocator.get(front)))
    }

    fn solve_precompute_state(
        &self,
        pf_builder: &mut ParetoFrontBuilder,
        state: ReducedState,
        window: &ExactWindow,
    ) -> Result<Vec<ParetoValue>, SolverException> {
        let cutoff = ParetoValue::new(
            self.context.settings.max_progress(),
            self.context.settings.max_quality().saturating_sub(
                self.context.iq_quality_lut[usize::from({ state.effects }.inner_quiet())],
            ),
        );
        pf_builder.initialize_with_cutoff(cutoff);
        for action in FULL_SEARCH_ACTIONS {
            if let Some((new_state, progress, quality)) = state.use_action(
                action,
                &self.context.settings,
                self.context.durability_cost,
                self.context.largest_progress_increase,
            ) {
                let action_value = ParetoValue::new(progress, quality);
                if !new_state.is_final(self.context.durability_cost) {
                    if let Some(pareto_front) = self.lookup_precompute(&new_state, window) {
                        match pareto_front {
                            ChildFront::Exact(values) => pf_builder.push_slice(
                                values.iter().map(|value| value.saturating_add(action_value)),
                            ),
                            ChildFront::Stored(front) => pf_builder.push_packed(front, action_value),
                        }
                    } else {
                        return Err(internal_error!(
                            "Required precompute state does not exist.",
                            self.context.settings,
                            action,
                            state,
                            new_state
                        ));
                    }
                } else if progress != 0 {
                    pf_builder.push(action_value);
                }
                if pf_builder.is_maximal(cutoff) {
                    break;
                }
            }
        }
        let pareto_front = pf_builder.result_as_slice();
        if pareto_front.is_empty() {
            return Err(internal_error!(
                "Empty precompute Pareto front.",
                self.context.settings,
                state
            ));
        }
        Ok(pareto_front.to_vec())
    }

    pub fn runtime_stats(&self) -> QualityUbSolverStats {
        self.stats
    }
}

impl<'main, 'alloc> QualityUbSolverShard<'main, 'alloc> {
    pub fn solved_states(self) -> SolvedStates {
        self.local_states
    }

    fn lookup_shared(&self, state: &ReducedState) -> Option<FrontRef> {
        lookup_slot(self.templates, 2 * self.context.durability_cost, state)
    }

    pub fn quality_upper_bound(
        &mut self,
        mut state: SimulationState,
    ) -> Result<u16, SolverException> {
        let mut required_progress = self.context.settings.max_progress() - state.progress;
        if state.effects.muscle_memory() != 0 {
            // Assume MuscleMemory can be used to its max potential and remove the effect to reduce the number of states that need to be solved.
            required_progress =
                required_progress.saturating_sub(self.context.largest_progress_increase);
            state.effects.set_muscle_memory(0);
        }

        let reduced_state =
            ReducedState::from_state(state, &self.context.settings, self.context.durability_cost);

        let template_data = TemplateData::new(
            reduced_state.effects,
            reduced_state.compressed_unreliable_quality,
        );
        if let Some(record) = self.templates.get(&template_data)
            && let Some(required_cp_for_max) = record.required_cp_for_max
            && reduced_state.cp >= required_cp_for_max
        {
            let reduced_state = ReducedState {
                cp: required_cp_for_max,
                ..reduced_state
            };
            if let Some(pareto_front) = self.lookup_shared(&reduced_state)
                && self.context.allocator.first(pareto_front).progress >= required_progress
                && self
                    .context
                    .allocator
                    .first(pareto_front)
                    .quality
                    .saturating_add(state.quality)
                    >= self.context.settings.max_quality()
            {
                return Ok(self.context.settings.max_quality());
            } else {
                return Err(internal_error!(
                    "Maximal template list is inconsistent with actual solved states.",
                    self.context.settings,
                    reduced_state
                ));
            }
        }

        let pareto_front = if let Some(pareto_front) = self.lookup_shared(&reduced_state) {
            pareto_front
        } else if let Some(pareto_front) = self.local_states.get(&reduced_state).copied() {
            pareto_front
        } else {
            let mut allocator = self.context.allocator.writer();
            self.solve_state(reduced_state, &mut allocator)?;
            if let Some(pareto_front) = self.local_states.get(&reduced_state).copied() {
                pareto_front
            } else {
                return Err(internal_error!(
                    "State not found in memoization table after solve.",
                    self.context.settings,
                    reduced_state
                ));
            }
        };
        let quality = self
            .context
            .allocator
            .find_progress(pareto_front, required_progress)
            .map_or(0, |value| state.quality.saturating_add(value.quality));
        Ok(std::cmp::min(self.context.settings.max_quality(), quality))
    }

    fn solve_state(
        &mut self,
        state: ReducedState,
        allocator: &mut FrontArenaWriter<'alloc>,
    ) -> Result<(), SolverException> {
        if self.context.interrupt_signal.is_set() {
            return Err(SolverException::Interrupted);
        }

        let cutoff = ParetoValue::new(
            self.context.settings.max_progress(),
            self.context.settings.max_quality().saturating_sub(
                self.context.iq_quality_lut[usize::from({ state.effects }.inner_quiet())],
            ),
        );
        let mut pareto_front_builder = ParetoFrontBuilder::new();
        pareto_front_builder.initialize_with_cutoff(cutoff);

        for action in FULL_SEARCH_ACTIONS {
            if let Some((child_state, progress, quality)) = state.use_action(
                action,
                &self.context.settings,
                self.context.durability_cost,
                self.context.largest_progress_increase,
            ) {
                let action_value = ParetoValue::new(progress, quality);
                if !child_state.is_final(self.context.durability_cost) {
                    let child_pareto_front =
                        if let Some(child_pareto_front) = self.lookup_shared(&child_state) {
                            child_pareto_front
                        } else if let Some(child_pareto_front) =
                            self.local_states.get(&child_state).copied()
                        {
                            child_pareto_front
                        } else {
                            self.solve_state(child_state, allocator)?;
                            self.local_states
                                .get(&child_state)
                                .copied()
                                .ok_or_else(|| {
                                    internal_error!(
                                        "State not found in memoization table after solving.",
                                        self.context.settings,
                                        child_state
                                    )
                                })?
                        };
                    pareto_front_builder.push_front(
                        self.context.allocator,
                        child_pareto_front,
                        action_value,
                    );
                    if pareto_front_builder.is_maximal(cutoff) {
                        break;
                    }
                } else if action_value.progress != 0 {
                    pareto_front_builder.push(action_value);
                }
            }
        }
        let pareto_front = allocator
            .alloc(pareto_front_builder.result_as_slice())
            .ok_or_else(|| {
            internal_error!(
                "Solver produced empty Pareto front.",
                self.context.settings,
                state
            )
        })?;
        self.local_states.insert(state, pareto_front);
        Ok(())
    }
}

enum ChildFront<'a> {
    Exact(&'a [ParetoValue]),
    Stored(PackedFront<'a>),
}

/// Exact fronts of the most recently solved CP levels (per template id), kept during precompute.
struct ExactWindow {
    num_templates: usize,
    /// Number of CP levels (in steps of 2 CP) to keep.
    capacity: usize,
    first_cp: u16,
    levels: std::collections::VecDeque<ExactLevel>,
}

struct ExactLevel {
    cp: u16,
    /// Index into `entries`, indexed by template id. `u32::MAX` means not stored.
    index: Vec<u32>,
    entries: Vec<ExactEntry>,
    values: Vec<ParetoValue>,
}

struct ExactEntry {
    template_data: TemplateData,
    begin: u32,
    end: u32,
    is_maximal: bool,
    /// The (relaxed) front is not stored yet.
    deferred: bool,
}

impl ExactLevel {
    fn front(&self, entry: &ExactEntry) -> &[ParetoValue] {
        &self.values[entry.begin as usize..entry.end as usize]
    }
}

impl ExactWindow {
    fn new(num_templates: usize, window_cp: u16) -> Self {
        Self {
            num_templates,
            capacity: usize::from(window_cp.div_ceil(2)),
            first_cp: 0,
            levels: Default::default(),
        }
    }

    fn is_enabled(&self) -> bool {
        self.capacity != 0
    }

    /// Removes and returns the oldest level (to be stored).
    fn pop_oldest(&mut self) -> Option<ExactLevel> {
        let level = self.levels.pop_front()?;
        self.first_cp += 2;
        Some(level)
    }

    /// Starts a new level; returns the evicted oldest level (to be stored) if the window is full.
    fn begin_level(&mut self, cp: u16, values: usize, entries: usize) -> Option<ExactLevel> {
        let mut evicted = if self.levels.len() == self.capacity {
            self.levels.pop_front()
        } else {
            None
        };
        // Reuse the index of the evicted level (the other buffers are sized exactly per level).
        let mut index = evicted
            .as_mut()
            .map(|level| std::mem::take(&mut level.index))
            .unwrap_or_default();
        index.clear();
        index.resize(self.num_templates, u32::MAX);
        self.levels.push_back(ExactLevel {
            cp,
            index,
            entries: Vec::with_capacity(entries),
            values: Vec::with_capacity(values),
        });
        self.first_cp = cp - 2 * (self.levels.len() as u16 - 1);
        evicted
    }

    fn insert(
        &mut self,
        id: u32,
        template_data: TemplateData,
        front: &[ParetoValue],
        is_maximal: bool,
        deferred: bool,
    ) {
        let level = self.levels.back_mut().unwrap();
        level.index[id as usize] = level.entries.len() as u32;
        let begin = level.values.len() as u32;
        level.values.extend_from_slice(front);
        level.entries.push(ExactEntry {
            template_data,
            begin,
            end: level.values.len() as u32,
            is_maximal,
            deferred,
        });
    }

    fn get(&self, id: u32, cp: u16) -> Option<&[ParetoValue]> {
        let level = self
            .levels
            .get(usize::from(cp.checked_sub(self.first_cp)? / 2))?;
        let entry = level.entries.get(level.index[id as usize] as usize)?;
        Some(level.front(entry))
    }
}

fn lookup_slot(
    templates: &FxHashMap<TemplateData, TemplateRecord>,
    min_solved_cp: u16,
    state: &ReducedState,
) -> Option<FrontRef> {
    let data = TemplateData::new(state.effects, state.compressed_unreliable_quality);
    let record = templates.get(&data)?;
    // A template that reaches max Progress and max Quality at `required_cp_for_max` CP has the
    // same (single-value) Pareto front at any higher CP, so the front at that CP can be reused.
    let cp = match record.required_cp_for_max {
        Some(max_cp) if state.cp > max_cp => max_cp,
        _ => state.cp,
    };
    let index = usize::from(cp.checked_sub(min_solved_cp)? / 2);
    *record.slots.get(index)?
}

/// Calculates the CP cost to "magically" restore 5 durability
fn durability_cost(settings: &Settings) -> u16 {
    let mut cost = 100;
    if settings.is_action_allowed::<MasterMend>() {
        let cost_per_five = MasterMend::CP_COST / std::cmp::min(6, settings.max_durability / 5 - 1);
        cost = std::cmp::min(cost, cost_per_five);
    }
    if settings.is_action_allowed::<Manipulation>() {
        let cost_per_five = Manipulation::CP_COST / 8;
        cost = std::cmp::min(cost, cost_per_five);
    }
    if settings.is_action_allowed::<ImmaculateMend>() {
        let cost_per_five = ImmaculateMend::CP_COST / (settings.max_durability / 5 - 1);
        cost = std::cmp::min(cost, cost_per_five);
    }
    cost
}

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Ord, Eq, Hash)]
struct TemplateData {
    effects: Effects,
    compressed_unreliable_quality: u8,
}

impl TemplateData {
    pub fn new(effects: Effects, compressed_unreliable_quality: u8) -> Self {
        Self {
            effects,
            compressed_unreliable_quality,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Template {
    /// The maximum amount of CP the template can be instantiated with.
    ///
    /// The purpose of this limit is to avoid instantiating unreachable states.
    /// For example, if the solve configuration has a max CP of 500, then instantiating a template with Waste Not II at 450 CP is not useful as the instantiated state cannot be reached from the initial state using any action sequence.
    max_instantiated_cp: u16,

    /// Minimum amount of CP required for the instantiated state to reach max Progress and max Quality.
    ///
    /// This also takes into account the minimum existing Quality of the state (e.g. a template with 10 Inner Quiet must already have some Quality, so it's not necessary for the template to reach max Quality on its own).
    required_cp_for_max_progress_and_quality: Option<u16>,

    data: TemplateData,
}

impl Template {
    pub fn new(max_cp: u16, data: TemplateData) -> Self {
        Self {
            max_instantiated_cp: max_cp,
            required_cp_for_max_progress_and_quality: None,
            data,
        }
    }

    pub fn instantiate(&self, cp: u16) -> Option<ReducedState> {
        if cp > self.max_instantiated_cp {
            return None;
        }
        if let Some(max_cp) = self.required_cp_for_max_progress_and_quality
            && cp > max_cp
        {
            return None;
        }
        Some(ReducedState {
            cp,
            compressed_unreliable_quality: self.data.compressed_unreliable_quality,
            effects: self.data.effects,
        })
    }
}

/// Bookkeeping of transient fronts during precompute (see `is_transient`).
struct TransientFronts<'alloc> {
    /// Largest CP difference between a precompute state and its children (+ margin),
    /// `None` if transient fronts are disabled.
    window: Option<u16>,
    /// New fronts are only made transient while compression is active.
    active: bool,
    writer: FrontArenaWriter<'alloc>,
    /// (cp, templates with a transient front stored at that cp)
    levels: std::collections::VecDeque<(u16, Vec<TemplateData>)>,
    /// (chunk, highest cp of a front stored in the chunk)
    chunks: std::collections::VecDeque<(u32, u16)>,
}

impl<'alloc> TransientFronts<'alloc> {
    fn new(window: Option<u16>, writer: FrontArenaWriter<'alloc>) -> Self {
        Self {
            active: false,
            window,
            writer,
            levels: Default::default(),
            chunks: Default::default(),
        }
    }

    fn is_transient(&self, template_data: TemplateData, len: usize, is_maximal: bool) -> bool {
        // Maximal fronts are needed by `quality_upper_bound` and are always kept.
        // Short fronts are kept as well: they take less memory than the hash map
        // entry that an on-demand computation would create.
        self.active
            && self.window.is_some()
            && !is_maximal
            && len >= MIN_TRANSIENT_FRONT_LEN
            && is_transient(template_data.effects)
    }

    /// Fronts at `level_cp` are no longer needed once the precompute is at `cp`.
    fn is_expired(&self, level_cp: u16, cp: u16) -> bool {
        self.window
            .is_some_and(|window| level_cp < cp.saturating_sub(window))
    }

    fn store(
        &mut self,
        solver: &mut QualityUbSolver<'alloc>,
        template_data: TemplateData,
        cp: u16,
        values: &[ParetoValue],
        is_maximal: bool,
        allocator: &mut FrontArenaWriter<'alloc>,
    ) -> Result<(), SolverException> {
        if !self.is_transient(template_data, values.len(), is_maximal) {
            solver.store_front(template_data, cp, values, allocator)?;
            return Ok(());
        }
        let front = solver.store_front(template_data, cp, values, &mut self.writer)?;
        let chunk = front.chunk();
        match self.chunks.back_mut() {
            Some((last, max_cp)) if *last == chunk => *max_cp = std::cmp::max(*max_cp, cp),
            _ => self.chunks.push_back((chunk, cp)),
        }
        match self.levels.back_mut() {
            Some((level_cp, level)) if *level_cp == cp => level.push(template_data),
            _ => self.levels.push_back((cp, vec![template_data])),
        }
        Ok(())
    }

    /// Drops the transient fronts that are no longer needed when computing CP level `cp`.
    fn begin_level(&mut self, solver: &mut QualityUbSolver<'alloc>, cp: u16) {
        let Some(window) = self.window else {
            return;
        };
        let keep_from = cp.saturating_sub(window);
        let min_solved_cp = solver.min_solved_cp();
        // Levels are mostly, but not necessarily, in CP order (fronts that leave the exact window
        // are stored later), so all levels are checked. All of them must be cleared before
        // their chunks are recycled.
        self.levels.retain(|(level_cp, level_templates)| {
            if *level_cp >= keep_from {
                return true;
            }
            let index = usize::from((level_cp - min_solved_cp) / 2);
            for template_data in level_templates {
                solver.templates.get_mut(template_data).unwrap().slots[index] = None;
            }
            false
        });
        while let Some(&(chunk, max_cp)) = self.chunks.front()
            && max_cp < keep_from
            && chunk != self.writer.current_chunk()
        {
            self.chunks.pop_front();
            solver.context.allocator.recycle_chunk(chunk);
        }
    }

    /// Drops all remaining transient fronts.
    fn finish(self, solver: &mut QualityUbSolver<'alloc>) {
        let min_solved_cp = solver.min_solved_cp();
        for (level_cp, level_templates) in self.levels {
            let index = usize::from((level_cp - min_solved_cp) / 2);
            for template_data in level_templates {
                solver.templates.get_mut(&template_data).unwrap().slots[index] = None;
            }
        }
        drop(self.writer);
        for (chunk, _) in self.chunks {
            solver.context.allocator.recycle_chunk(chunk);
        }
    }
}

/// States whose fronts are not kept once the precompute no longer needs them.
///
/// These are the states with an odd number of remaining Innovation turns. Every action ticks
/// Innovation down by one (or sets it to 4), so most child states of a transient state are not
/// transient (only combos that tick twice lead from odd to odd). This keeps the number of states
/// that the search has to compute on demand small. Dropping states with odd Veneration or Waste
/// Not turns as well creates chains of transient states and many more on-demand computations.
const MIN_TRANSIENT_FRONT_LEN: usize = 8;

fn is_transient(effects: Effects) -> bool {
    effects.innovation() % 2 == 1
}
